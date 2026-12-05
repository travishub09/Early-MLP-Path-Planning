"""Replay a previously published physical batch for each endpoint, token for token."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
from transformers import AutoTokenizer
from safetensors.torch import load_file
from scripts.commit_depth_experiment import HybridPolicy, observations
from scripts.sparsity_depth_inputs import load_samples
from scripts import planner_experiment as pe

@torch.inference_mode()
def main(config,root,inputs):
    model,ctrl=pe.backbone()
    tok=AutoTokenizer.from_pretrained('checkpoints/qwen3-1.7b-base-clustered-v1',local_files_only=True)
    q=load_file(str(pe.CAL),device='cuda')['q75']
    rows=sorted(load_samples(inputs,tok)['test'],key=lambda r:(len(r['prompt_ids']),r['id']))[:4]
    checked={}
    for method in ['planner','magnitude']:
        frozen=json.loads((inputs/('planner-frozen.json' if method=='planner' else 'frozen.json')).read_text())
        if method=='planner':
            cfg=json.loads(config.read_text());cfg.update(commit_depth=2,previous_path=True)
            p=pe.planner('autoregressive',cfg)
            record=json.loads((inputs/'parent-config.json').read_text())['budgets']['50']
            f=Path('/workspace/nt-original-downstream')/record['path']
            assert pe.file_sha256(f)==record['sha256']==frozen['checkpoint_sha256']
            p.load_state_dict(load_file(str(f),device='cuda'));p.eval()
            offsets=q.new_tensor(frozen['offsets'])
        else:
            p=SimpleNamespace(config=SimpleNamespace(commit_depth=28,dense_prefix=28,previous_path=False),prefix_cutoffs=q.new_tensor(frozen['cutoffs']))
            offsets=None
        policy=HybridPolicy(model,ctrl,'planner',planner=p,q=q,keep=.5,offsets=offsets)
        actual=observations(policy,tok,rows,root/method)
        ref=json.loads((inputs/(method+'-parity.json')).read_text())
        checked[method]=[dict(document=a['document'],tokens_equal=a['tokens']==b['tokens'],
              executions_equal=a['scored_executions']==b['scored_executions'],
              retained_sum_abs_error=abs(a['kept_sum']-b['kept_sum'])) for a,b in zip(actual,ref,strict=True)]
        assert [r['document'] for r in actual]==[r['document'] for r in ref]
    pe.atomic_json(root/'parity.json',checked)
    assert all(v['tokens_equal'] and v['executions_equal'] and v['retained_sum_abs_error']<.0001 for arm in checked.values() for v in arm),checked
    pe.atomic_json(root/'passed.json',{'status':'passed','scope':'four full greedy trajectories on each archived endpoint'})

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
