"""Continue an original upfront planner on worked math or a token-matched control."""
import gc
import json
import math
import random
import time
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file, load_file
from pathpred import planner_training as training
from pathpred.end_to_end import DualBudget
from scripts import planner_experiment as pe
from original_downstream import choice, digest, models, put, read, reasoning
from nt50_task_calibration import evaluate, interval, rows, totals
from teal_gsm8k import bind_inputs

BUNDLE = Path(__file__).resolve().parents[1]
ROOT = BUNDLE/'results/planner--math-adaptation-v1'
PRIOR = BUNDLE/'results/analysis--teal-gsm8k-v1/runs'


def general_inputs(source, c, lengths, seed, out):
    tensors, records = pe.data(c['quality_corpus'])
    _, held = pe.data(c.get('heldout_corpus','data/stage3-corpus-v1'))
    excluded = {r['document_sha256'] for r in held if r['split']!='train'}
    pool = [r for r in records if r['split']=='train' and r['length']>=512 and r['document_sha256'] not in excluded]
    import hashlib
    def original_key(r):
        text=f"{c.get('data_seed',c['seed'])}:{r['document_sha256']}:{r['document_token_offset']}"
        return hashlib.sha256(text.encode()).hexdigest()
    pool.sort(key=original_key)
    reserve={r['document_sha256'] for r in pool[:8]}
    # Prefer windows outside the parent's original two-million-token NT-50 stage.
    previous={r['sequence_id'] for r in pool[8:][:math.ceil(c['e2e_tokens_per_budget']/512)]}
    pool=[r for r in pool[8:] if r['document_sha256'] not in reserve]
    rng=random.Random(seed);rng.shuffle(pool);pool.sort(key=lambda r:r['sequence_id'] in previous)
    entries=[];spans=[];idx=0;offset=0
    for item,n in zip(source,lengths,strict=True):
        if offset+n>512:
            idx+=1;offset=0
        if idx>=len(pool):raise RuntimeError('Insufficient distinct general train spans')
        row=pool[idx]
        seq=tensors['input_ids'][row['sequence_id'],offset:offset+n].long().tolist()
        entries.append(dict(ids=seq,first=item['first'],doc=row['document_sha256']))
        spans.append(dict(document=row['document_sha256'],sequence_id=row['sequence_id'],start=row['document_token_offset']+offset,length=n,
                          domain=row['domain'],parent_window_overlap=row['sequence_id'] in previous))
        offset+=n
    put(out/'general-spans.json',spans)
    counts=Counter()
    for s in spans:counts[s['domain']]+=s['length']
    put(out/'general-source.json',dict(manifest=read(Path(c['quality_corpus'])/'manifest.json'),
        native_tokens_by_domain=dict(counts),parent_overlap_tokens=sum(s['length'] for s in spans if s['parent_window_overlap']),
        heldout_overlap=False,reserved_documents=sorted(reserve)))
    return entries


def grouped(rows,seed):
    # Small length buckets keep padding moderate. The control has identical lengths.
    order=sorted(range(len(rows)),key=lambda i:len(rows[i]['ids']))
    groups=[];g=[]
    for i in order:
        size=len(rows[i]['ids'])
        if g and (len(g)==4 or (len(g)+1)*size>640):
            groups.append(g);g=[]
        g.append(i)
    if g:groups.append(g)
    random.Random(seed).shuffle(groups)
    return groups


def answer_loss(original,mask):
    def calculate(model,student,pre,teacher,teacher_pre,trace,**kwargs):
        selected={key:{layer:g[mask] for layer,g in trace[key].items()} for key in ('gates','soft')}
        return original(model,student[mask],pre[mask],teacher[mask],teacher_pre[mask],selected,**kwargs)
    return calculate


def train(out,pol,rows,spec,weights):
    c=spec['architecture_config'];p=pol.planner;counts=spec['counts']
    groups=grouped(rows,spec['seed'])
    torch.manual_seed(spec['seed'])
    opt=torch.optim.AdamW(p.parameters(),lr=c['quality_learning_rate'],weight_decay=c['weight_decay'])
    dual=DualBudget(.5,c['alpha_initial'],c['dual_learning_rate'],c['maximum_alpha'])
    token_count=loss_count=0; total=counts['input_tokens']; start=time.monotonic()
    resume=weights.parent/'resume.pt'
    first=0
    if resume.exists():
        state=torch.load(resume,weights_only=False,map_location='cpu')
        p.load_state_dict(state['p']);opt.load_state_dict(state['opt']);dual.alpha=state['alpha']
        first=state['next'];token_count=state['tokens'];loss_count=state['positions']
        torch.set_rng_state(state['rng']);torch.cuda.set_rng_state(state['cuda'])
        del state
        history=out/'history.jsonl'
        lines=[s for s in history.read_text().splitlines() if json.loads(s)['step']<=first]
        history.write_text('\n'.join(lines)+'\n')
    original=training.quality_loss
    for index in range(first,len(groups)):
        batch=[rows[i] for i in groups[index]]
        lens=[len(r['ids']) for r in batch]
        ids=torch.zeros(len(batch),max(lens),dtype=torch.long,device='cuda')
        mask=torch.zeros_like(ids,dtype=torch.bool)
        supervised=0
        for j,(r,n) in enumerate(zip(batch,lens)):
            ids[j,:n]=torch.as_tensor(r['ids'],device='cuda');mask[j,r['first']:n-1]=True
            supervised+=n-1-r['first']
        nt=sum(lens);f=token_count/total
        rate=c['quality_learning_rate']*min(1,(token_count+nt)/c['warmup_tokens'])*(.1+.45*(1+math.cos(math.pi*f)))
        for group in opt.param_groups:group['lr']=rate
        mode='hard' if f>=1-c['hard_fraction'] else 'gumbel'
        t0,t1=c['temperatures']; temp=t0*(t1/t0)**min(1,f/(1-c['hard_fraction']))
        with patch.object(training,'quality_loss',answer_loss(original,mask)):
            metrics=training.end_to_end_batch(pol.model,pol.ctrl,p,opt,pol.q,ids,pol.offsets,dual,mode=mode,temperature=temp,
                beta=c['beta'],epsilon=c['epsilon'],chunk_size=c['teacher_head_chunk_size'])
        token_count+=nt;loss_count+=supervised
        record=dict(step=index+1,tokens=token_count,positions=loss_count,lr=rate,temperature=temp,mode=mode,metrics=metrics)
        with (out/'history.jsonl').open('a') as fstream:fstream.write(json.dumps(record)+'\n')
        if index%25==0:put(out/'progress.json',record)
        if (index+1)%300==0 and index+1<len(groups):
            temp_path=resume.with_suffix('.writing')
            torch.save(dict(p=p.state_dict(),opt=opt.state_dict(),alpha=dual.alpha,next=index+1,tokens=token_count,
                positions=loss_count,rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),temp_path)
            temp_path.replace(resume)
    assert token_count==total and loss_count==counts['supervised_positions']
    tmp=weights.with_suffix('.writing')
    save_file({k:v.detach().cpu().contiguous() for k,v in p.state_dict().items()},str(tmp));tmp.replace(weights)
    put(out/'training.json',dict(tokens=token_count,supervised_positions=loss_count,updates=len(groups),
        examples=len(rows),checkpoint=str(weights),sha256=digest(weights),seconds_in_final_session=time.monotonic()-start,
        backbone_frozen=all(not v.requires_grad and v.grad is None for v in pol.model.parameters()),peak_allocated_bytes=torch.cuda.max_memory_allocated()))
    if resume.exists():resume.unlink()


@torch.inference_mode()
def evaluate_text(out,pol,spec):
    c=spec['architecture_config']
    if spec['model']=='smollm3':
        tensors,rows_=pe.data(c['heldout_corpus']);corpus=tensors['input_ids']
        valid=[v for v in rows_ if v['split']=='validation'];test=[v for v in rows_ if v['split']=='test']
    else:
        corpus,_,test=pe.selections()
        _,rec=pe.data('data/stage3-corpus-v1')
        valid=pe.select_documents(rec,'validation',c['validation_documents_per_domain'],{'seed':20261111,'minimum_sequence_length':128})
    assert len(valid)==24 and len(test)==63
    prior=read(ROOT/(spec['model']+'-ppl-baseline.json'))
    assert {r['document'] for r in prior}=={v['document_sha256'] for v in test}
    offsets=pe.calibrate(pol.model,pol.ctrl,pol.planner,pol.q,pol.offsets,corpus,valid,.5,out/'text-threshold.json',c)
    pe.evaluate(pol.model,pol.ctrl,pol.planner,pol.q,offsets,corpus,test,.5,out/'text-evaluation.json',c)


def compare(scores, controls):
    by_id={r['id']:r for r in scores}; ref={r['id']:r for r in controls}
    assert len(by_id)==len(ref)==len(scores)==len(controls)==1319 and by_id.keys()==ref.keys()
    assert all((by_id[i]['document'],by_id[i]['gold'])==(ref[i]['document'],ref[i]['gold']) for i in by_id)
    d=np.array([by_id[i]['accuracy']-ref[i]['accuracy'] for i in sorted(by_id)])
    return dict(delta=float(d.mean()),ci95=interval(d,np.ones(len(d))),adapted_only=int((d==1).sum()),
                comparator_only=int((d==-1).sum()),reference_retention=sum(r['kept_sum'] for r in controls)/sum(r['scored_executions'] for r in controls))


@torch.inference_mode()
def evaluate_task(out,pol,tok,spec):
    model=spec['model'];src=PRIOR/model
    samples=bind_inputs(src,tok,model);base=pol.offsets.clone()
    target=spec['task_retention']; frozen=out/'task-frozen.json'
    if not frozen.exists():
        trials=[];shift=0.;lo=hi=None
        for i in range(12):
            pol.offsets=base+shift
            stats=totals(evaluate(pol,tok,samples['fit'],out/'fit'/f'trial-{i:02}','gsm8k'),'gsm8k')
            trials.append(dict(shift=shift,**stats));put(out/'trials.json',trials)
            if abs(stats['retention']-target)<=.005:break
            if stats['retention']>target:lo=shift
            else:hi=shift
            if lo is not None and hi is not None:shift=(lo+hi)/2
            elif lo is not None:shift=.5 if i==0 else shift+.5*2**min(i,4)
            else:shift=-.5 if i==0 else shift-.5*2**min(i,4)
        shift=min(trials,key=lambda row:abs(row['retention']-target))['shift']
        put(frozen,dict(shift=shift,target=target,offsets=(base+shift).tolist(),fit_only=True))
    lock=digest(frozen)
    pol.offsets=base.new_tensor(read(frozen)['offsets'])
    result=totals(evaluate(pol,tok,samples['confirm'],out/'confirm','gsm8k'),'gsm8k')
    put(out/'confirmation.json',dict(**result,frozen_sha256=lock))
    if not .45<=result['retention']<=.55:
        put(out/'decision.json',dict(reason='Confirmation outside 45–55%; test withheld',**result));return
    test=evaluate(pol,tok,samples['test'],out/'scores','gsm8k')
    assert digest(frozen)==lock
    accuracy=np.array([row['accuracy'] for row in test])
    stats=dict(**totals(test,'gsm8k'),accuracy=float(accuracy.mean()),ci95=interval(accuracy,np.ones(len(test))),
          correct=int(accuracy.sum()),length_stops=sum(r['stop_reason']=='length' for r in test),paired={},frozen_sha256=lock)
    for arm in ['dense','calibrated','teal']:
        controls=[json.loads(l) for l in (src/(arm+'.jsonl')).read_text().splitlines()]
        stats['paired'][arm]=compare(test,controls)
    put(out/'gsm8k-summary.json',stats)


def main(out):
    spec=read(out/'config.json');model=spec['model'];parent=PRIOR/model/'parent-config.json'
    assert digest(parent)==spec['parent_config_sha256'] and digest(ROOT/'split.json')==spec['split_sha256']
    cfg=read(parent)
    assert digest(Path(choice.__file__))==cfg['historical_task']['choice_sha256'] and digest(Path(reasoning.__file__))==cfg['historical_task']['extracted_module_sha256']
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    policies,tok=models(out,model,cfg);pol=policies['nt50']
    path=ROOT/(model+'-math.jsonl.gz');assert digest(path)==spec['inputs_sha256']
    data=rows(path); assert [r['doc'] for r in data]==read(ROOT/'split.json')['train']
    assert all(not v.requires_grad for v in pol.model.parameters())
    if spec['arm']=='general':data=general_inputs(data,spec['architecture_config'],[len(r['ids']) for r in data],spec['seed'],out)
    weights=Path('/tmp/nt-math-weights')/out.name/'planner.safetensors';weights.parent.mkdir(parents=True,exist_ok=True)
    if not (out/'training.json').exists():train(out,pol,data,spec,weights)
    else:
        assert digest(weights)==read(out/'training.json')['sha256']
        pol.planner.load_state_dict(load_file(str(weights),device='cuda'))
    pol.planner.eval();gc.collect();torch.cuda.empty_cache()
    evaluate_text(out,pol,spec)
    evaluate_task(out,pol,tok,spec)

if __name__=='__main__':main(Path(sys.argv[1]).resolve())
