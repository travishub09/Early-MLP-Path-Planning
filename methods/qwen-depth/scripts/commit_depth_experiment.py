"""Run one pinned commit-depth arm in its own output directory."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from pathpred.budget_calibration import calibrate_threshold
from pathpred.planner_route import planner_route
from scripts import planner_experiment as pe
from historical_task import choice, reasoning
from scripts.sparsity_depth_inputs import load_samples


class HybridPolicy(choice.Policy):
    @torch.no_grad()
    def step(self, ids, valid):
        prev=self.previous if self.planner.config.previous_path else None
        present=torch.ones_like(ids,dtype=torch.bool) if prev is not None else None
        with planner_route(self.model,self.ctrl,self.planner,self.q,previous=prev,
                           previous_valid=present,offsets=self.offsets,checkpoint_layers=False) as tr:
            out=self.model(ids,attention_mask=valid,past_key_values=self.cache,use_cache=True,
                           position_ids=(valid.sum(-1)-1)[:,None])
        self.cache=out.past_key_values
        self.previous=torch.stack([tr['bits'][i] for i in range(len(self.model.model.layers))],2) if self.planner.config.previous_path else None
        self.last_gates=tr['gates']
        return out.logits[:,0].float()


def observations(pol, tok, rows, dest, *, only_retention=False):
    dest.mkdir(parents=True,exist_ok=True)
    items=sorted(rows,key=lambda r:(len(r['prompt_ids']),r['id']))
    result=[]
    for i in range(0,len(items),4):
        group=items[i:i+4]
        f=dest/f'batch-{i:05d}.json'
        if not f.exists():
            with torch.autocast('cuda',dtype=torch.bfloat16):
                records=reasoning.generate(pol,group,tok,512)
            pe.atomic_json(f,records)
        records=json.loads(f.read_text())
        assert [r['document'] for r in records]==[g['document_sha256'] for g in group]
        result.extend(records)
    return result


def retention(rows):
    return sum(r['kept_sum'] for r in rows)/sum(r['scored_executions'] for r in rows)


def math_test(p, model,controller,q,offsets,root,inputs):
    tok=AutoTokenizer.from_pretrained('checkpoints/qwen3-1.7b-base-clustered-v1',local_files_only=True)
    samples=load_samples(inputs,tok)
    pol=HybridPolicy(model,controller,'planner',planner=p,q=q,keep=.5,offsets=offsets)
    base=p.prefix_cutoffs.clone()
    def apply(s):
        p.prefix_cutoffs.copy_(base*math.exp(s))
        pol.offsets=offsets+s
    def measure(s):
        apply(s)
        return retention(observations(pol,tok,samples['fit'],root/'fit'/float(s).hex()))
    lock=root/'gsm8k-threshold.json'
    if not lock.exists():
        fit=calibrate_threshold(measure,.5,max_evaluations=16,tolerance=.005,strict=False)
        apply(fit['shift'])
        fit.update(offsets=pol.offsets.tolist(),observed_cutoffs=p.prefix_cutoffs.tolist())
        pe.atomic_json(lock,fit)
    apply(json.loads(lock.read_text())['shift'])
    confirmed=retention(observations(pol,tok,samples['confirm'],root/'confirmation'))
    pe.atomic_json(root/'confirmation.json',{'retention':confirmed,'questions':64})
    if not .45<=confirmed<=.55:
        raise RuntimeError(f'Frozen confirmation retention {confirmed} outside 45–55%')
    rows=observations(pol,tok,samples['test'],root/'scores')
    dense={r['document']:r for r in map(json.loads,(inputs/'dense.jsonl').read_text().splitlines())}
    rows.sort(key=lambda r:r['id'])
    assert len(rows)==len(dense)==1319 and all(r['gold']==dense[r['document']]['gold'] for r in rows)
    correct=np.array([r['accuracy'] for r in rows]);diff=correct-np.array([dense[r['document']]['accuracy'] for r in rows])
    draws=np.random.default_rng(20261202).integers(0,len(rows),(2000,len(rows)))
    ci=lambda v:np.quantile(v[draws].mean(1),[.025,.975]).tolist()
    pe.atomic_json(root/'gsm8k-summary.json',dict(questions=len(rows),retention=retention(rows),accuracy=float(correct.mean()),
             ci95=ci(correct),difference_vs_dense=float(diff.mean()),paired_ci95=ci(diff),
             planner_only=int((diff>0).sum()),dense_only=int((diff<0).sum())))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('config',type=Path);parser.add_argument('root',type=Path)
    parser.add_argument('inputs',type=Path)
    args=parser.parse_args();c=json.loads(args.config.read_text());root=args.root.resolve()
    pe.ROOT=root/'training';pe.ROOT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    if c['commit_depth']<28:
        for stage in ('copy','scheduled','e2e'):
            pe.train(c,args.config,'autoregressive',stage,50)
    model,ctrl=pe.backbone();q=load_file(str(pe.CAL),device='cuda')['q75']
    if c['commit_depth']==28:
        p=SimpleNamespace(config=SimpleNamespace(commit_depth=28,dense_prefix=28,previous_path=False),prefix_cutoffs=q.new_zeros(26))
        corpus,_,test=pe.selections()
        _,meta=pe.data('data/stage3-corpus-v1')
        valid=pe.select_documents(meta,'validation',8,{'seed':20261111,'minimum_sequence_length':128})
        offsets=pe.calibrate(model,ctrl,p,q,q.new_empty(0),corpus,valid,.5,root/'threshold.json',c)
        pe.evaluate(model,ctrl,p,q,offsets,corpus,test,.5,root/'evaluation.json',c)
        return
    p=pe.planner('autoregressive',c);folder=pe.ROOT/'autoregressive/budget-50'
    pe.load_stage_weights(p,folder,c['e2e_tokens_per_budget']);p.eval()
    frozen=json.loads((folder/'threshold.json').read_text())
    p.prefix_cutoffs.copy_(q.new_tensor(frozen['observed_cutoffs']))
    math_test(p,model,ctrl,q,q.new_tensor(frozen['offsets']),root,args.inputs)

if __name__=='__main__':
    main()
