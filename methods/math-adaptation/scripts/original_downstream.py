"""Run benchmark examples with the pinned paper planner and historical task scorers."""
import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer
from scripts import planner_experiment as pe
from historical_task import choice, reasoning

def read(p):return json.loads(p.read_text())
def put(p,value):
    t=p.with_suffix('.writing');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def models(root,model,cfg):
    if model == 'smollm3':
        from scripts.smollm3_planner import MODEL, ROOT, make_planner, GateController, SmolLM3ForCausalLM
        ref=read(MODEL)
        assert cfg['tokenizer']==ref
        settings=cfg['source_config']
        opts=dict(revision=ref['revision'],local_files_only=True)
        tok=AutoTokenizer.from_pretrained(ref['model_id'],**opts)
        net=SmolLM3ForCausalLM.from_pretrained(ref['model_id'],dtype=torch.bfloat16,attn_implementation='eager',device_map={'':'cuda'},**opts).eval()
        ctrl=GateController(net,group_size=1)
        qpath=ROOT/'calibration.safetensors'
        assert digest(qpath)==cfg['q75_sha256']
        q=load_file(str(qpath),device='cuda')['q75']
        record=cfg['budgets']['50']
        assert digest(Path(record['path']))==record['sha256']
        p=make_planner(net.config,settings,'cuda')
        p.load_state_dict(load_file(record['path'],device='cuda'));p.eval()
        pol=choice.Policy(net,ctrl,'planner',planner=p,q=q,keep=.5,offsets=torch.tensor(record['offsets'],device='cuda'))
        return {'dense':choice.Policy(net,ctrl,'dense'),'nt50':pol},tok
    src=cfg['source_config'];assert Path(pe.__file__).resolve().parents[1]==Path('original').resolve()
    for path,expected in cfg['fingerprints'].items():
        path=path.split('/scripts/')[-1] if '/scripts/' in path else path
        if '/' not in path:path='scripts/'+path
        if path.startswith(('scripts/','configs/','pathpred/')):
            assert digest(Path('original')/path)==expected,path
    if model=='qwen':
        net,ctrl=pe.backbone();qpath=pe.CAL
        tok=AutoTokenizer.from_pretrained('checkpoints/qwen3-1.7b-base-clustered-v1',local_files_only=True)
        # Qwen's earlier native entry point has its fixed two-layer prefix in the
        # planner config; the subsequent task driver passes this same value explicitly.
        original=choice.planner_route
        def route(*args,execution_prefix,**kwargs):
            assert execution_prefix==args[2].config.dense_prefix==2
            return original(*args,**kwargs)
        choice.planner_route=route
    else:
        from scripts import mistral_planner as mp
        net,ctrl=mp.load_model(src);qpath=Path('artifacts/mistral-pilot-v1/thresholds.safetensors')
        tok=AutoTokenizer.from_pretrained(src['model_path'],local_files_only=True)
    assert digest(qpath)==cfg['fingerprints'][str(qpath)]
    q=load_file(str(qpath),device='cuda')['q75']
    pols={'dense':choice.Policy(net,ctrl,'dense')}
    for budget,record in cfg['budgets'].items():
        p=pe.planner('autoregressive',src) if model=='qwen' else mp.make_planner(src)
        path=Path(record['path']);assert digest(path)==record['sha256']
        p.load_state_dict(load_file(str(path),device='cuda'));p.eval()
        pols['nt'+budget]=choice.Policy(net,ctrl,'planner',planner=p,q=q,keep=int(budget)/100,offsets=torch.tensor(record['offsets'],device='cuda'))
    return pols,tok

def reasoning_operating_points(root, model, cfg, policies):
    """Fit one scalar on general-text validation with the original NT-50 weights."""
    trained = policies['nt50']
    src = cfg['source_config']
    points = {'dense': policies['dense']}
    if model == 'qwen':
        corpus, _, _ = pe.selections()
        validation = cfg['general_text_validation']
        assert len({r['document_sha256'] for r in validation}) == 24
    if model == 'smollm3':
        from scripts.smollm3_planner import HELDOUT
        tensors, rows = pe.data(HELDOUT)
        corpus=tensors['input_ids']; validation=[r for r in rows if r['split']=='validation']
        assert len(validation)==24 and validation==cfg['general_text_validation']
    for target in cfg['reasoning_targets']:
        folder = root / 'calibration' / f'keep-{target}'
        folder.mkdir(parents=True, exist_ok=True)
        keep = target / 100
        if model in ('qwen','smollm3'):
            offsets = pe.calibrate(trained.model, trained.ctrl, trained.planner, trained.q,
                    trained.offsets, corpus, validation, keep, folder/'threshold.json', src)
            fit = read(folder/'threshold.json')
        elif model == 'mistral':
            from scripts import mistral_full as mf
            fit = mf.validate(trained.model, trained.ctrl, trained.planner, trained.q,
                              trained.offsets, keep, src, folder)['calibration']
            offsets = torch.tensor(fit['offsets'], device=trained.offsets.device)
        else:
            raise ValueError(f'Unknown original model adapter: {model}')
        if abs(fit['validation_retention'] - keep) > src['calibration_tolerance']:
            raise RuntimeError(f'General-text calibration missed the {target}% target')
        put(folder/'frozen.json', dict(target=keep, realized_validation=fit['validation_retention'],
            checkpoint_sha256=cfg['budgets']['50']['sha256'], offsets=offsets.tolist(),
            base_offsets=trained.offsets.tolist(), shift=fit['shift']))
        points[f'nt{target}'] = choice.Policy(trained.model, trained.ctrl, 'planner', planner=trained.planner,
                                               q=trained.q, keep=keep, offsets=offsets)
    return points


def batches(seq,n):
    for i in range(0,len(seq),n):yield seq[i:i+n]

def process(task,pol,tok,rows,seen,batch):
    if task in ('mmlu','boolq','gsm8k'):
        todo=sorted((r for r in rows if (r['id'],None) not in seen),key=lambda r:(len(r['prompt_ids']),r['id']))
        for group in batches(todo,batch):
            if task=='gsm8k':
                yield reasoning.generate(pol,group,tok,512);continue
            z,_,kept=reasoning.first_prediction(pol,group)
            lp=z.float().log_softmax(-1);out=[]
            for j,r in enumerate(group):
                vals=lp[j,r['choice_token_ids']].tolist()
                out.append(dict(id=r['id'],document=r['document_sha256'],subject=r['domain'],gold=r['gold'],
                     scores=vals,accuracy=int(vals.index(max(vals))==r['gold']),kept_sum=float(kept[j]),scored_executions=1))
            yield out
        return
    work=sorted([(r,i,c) for r in rows for i,c in enumerate(r['choices']) if (r['id'],i) not in seen],
                key=lambda x:(len(x[2]['ids'])-x[2]['prompt'],x[2]['prompt'],x[0]['id']))
    for group in batches(work,batch):
        scores=choice.score_batch(pol,[c['ids'] for r,i,c in group],[c['prompt'] for r,i,c in group],teacher=True)
        out=[]
        for j,(r,i,c) in enumerate(group):
            ref,nll,kl,agree,tokens=scores['sums'][j].tolist()
            out.append(dict(id=r['id'],option=i,gold=r['gold'],document=r['document'],chars=c['chars'],dense_nll=ref,nll=nll,kl=kl,agreement=agree,tokens=int(tokens),sparse_executions=int(scores['executions'][j]),kept_sum=float(scores['kept_sum'][j])))
        yield out

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('model');ap.add_argument('--collection',type=Path);args=ap.parse_args()
    root=args.collection or Path('results')/(args.model+'--original-downstream-v1');cfg=read(root/'config.json')
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(4)
    pols,tok=models(root,args.model,cfg)
    if cfg.get("reasoning_targets"):
        pols=reasoning_operating_points(root,args.model,cfg,pols)
    (root/'scores').mkdir(exist_ok=True)
    for task in cfg['tasks']:
        path=root/'inputs'/(task+'.jsonl.gz')
        assert digest(path)==cfg['inputs'][task]['tokenized_sha256']
        rows=list(map(json.loads,gzip.decompress(path.read_bytes()).splitlines()))
        assert len(rows)==len({r['id'] for r in rows})==cfg['inputs'][task]['examples']
        for name,pol in pols.items():
            if name=='dense' and task not in ('mmlu','boolq','gsm8k'):continue
            f=root/'scores'/f'{task}-{name}.jsonl'
            seen=set()
            if f.exists():
                with f.open('rb+') as s:
                    while True:
                        start=s.tell();l=s.readline()
                        if not l:break
                        if not l.endswith(b'\n'):s.truncate(start);break
                        r=json.loads(l);key=(r['id'],r.get('option'));assert key not in seen;seen.add(key)
            batch=cfg['batch'][task]
            with torch.autocast('cuda',dtype=torch.bfloat16),f.open('a',buffering=1) as stream:
                for out in process(task,pol,tok,rows,seen,batch):
                    stream.write(''.join(json.dumps(r)+'\n' for r in out))
            print('finished',task,name,flush=True)
        put(root/(task+'-done.json'),dict(task=task,examples=len(rows),time=time.time()))
    put(root/'compute.json',dict(peak_gpu_bytes=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(),training_tokens=0))
if __name__=='__main__':main()
