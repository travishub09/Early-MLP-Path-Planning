"""One authorized GSM8K-only scalar calibration of the shipped Qwen NT-50."""
import gzip
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from original_downstream import digest, models, process, put, read
from historical_task import choice, reasoning

COLLECTION = "qwen--nt50-gsm8k-math-calibration-v1"
SHARED = Path("/workspace/planner-curves-20261201")
PARENT = SHARED / "qwen--nt50-reasoning-v1"


def utc():
    return datetime.now(timezone.utc).isoformat()


def rows(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def generated(policy, tokenizer, inputs, dest):
    # Process the original length-sorted four-question batches, also on resume.
    dest.mkdir(exist_ok=True, parents=True)
    result = []
    ordered = sorted(inputs, key=lambda x: (len(x["prompt_ids"]), x["id"]))
    for i in range(0, len(ordered), 4):
        group = ordered[i:i+4]
        path = dest / f"batch-{i:04}.json"
        if not path.exists():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                batch, = process("gsm8k",policy,tokenizer,group,set(),4)
            put(path,batch)
        batch = read(path)
        assert [v["document"] for v in batch] == [v["document_sha256"] for v in group]
        result.extend(batch)
    return result


def retention(result):
    assert all(r["scored_executions"] == len(r["tokens"]) for r in result)
    used=sum(r["kept_sum"] for r in result)
    executions=sum(r["scored_executions"] for r in result)
    assert executions>0
    return dict(questions=len(result),executions=executions,kept_sum=used,retention=used/executions)


def fit(root, policy, tokenizer, questions, offsets, cfg):
    trials=[]
    direction=None
    lo=hi=None
    shift=0.
    for i in range(cfg["math_protocol"]["max_trials"]):
        policy.offsets=offsets+shift
        stats=retention(generated(policy,tokenizer,questions,root/"fit"/f"trial-{i:02}"))
        trials.append(dict(shift=shift,**stats))
        put(root/"trials.json",trials)
        print("fit",i,shift,stats["retention"],flush=True)
        if abs(stats["retention"]-.5)<=cfg["math_protocol"]["fit_tolerance"]:
            frozen=dict(shift=shift,offsets=policy.offsets.tolist(),base_offsets=offsets.tolist(),
                        checkpoint_sha256=cfg["budgets"]["50"]["sha256"],target=.5,
                        fit=stats,fit_source_sha256=cfg["fit_sha256"],frozen_utc=utc())
            put(root/"frozen.json",frozen)
            return frozen
        if stats["retention"]>.5:lo=shift
        else:hi=shift
        if lo is not None and hi is not None:
            assert lo<hi
            shift=(lo+hi)/2
        else:
            if direction is None:direction=1 if lo is not None else -1
            shift=direction*.5 if i==0 else 2*shift
    raise RuntimeError("Fit tolerance missed; test withheld.")


@torch.inference_mode()
def study(root):
    cfg=read(root/"config.json")
    basecfg=read(PARENT/"config.json")
    for k in ("budgets","source_config","historical_task","inputs","fingerprints","batch"):
        assert cfg[k]==basecfg[k]
    assert digest(Path(choice.__file__))==cfg["historical_task"]["choice_sha256"]
    assert digest(Path(reasoning.__file__))==cfg["historical_task"]["extracted_module_sha256"]
    assert digest(Path(__file__).with_name("original_downstream.py"))==read(root/"driver-digest.json")["sha256"]
    paths={s:root/(s+".jsonl.gz") for s in ("fit","confirm")}
    test_path=PARENT/"inputs/gsm8k.jsonl.gz"
    assert digest(test_path)==cfg["inputs"]["gsm8k"]["tokenized_sha256"]
    assert all(digest(p)==cfg[s+"_sha256"] for s,p in paths.items())
    controls={s:PARENT/f"scores/gsm8k-{s}.jsonl" for s in ("dense","nt50")}
    assert all(digest(p)==cfg["controls"][s] for s,p in controls.items())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    policies,tok=models(root,"qwen",cfg)
    policy=policies["nt50"]
    offsets=policy.offsets.clone()
    test=rows(test_path)
    assert len(test)==1319
    ids={r["document_sha256"] for r in test}
    assert len(ids)==len(test)
    prompts={}
    seen=ids|{h for r in test for h in r["fewshot_sha256"]}
    for split,path in paths.items():
        prompts[split]=rows(path)
        hashes={r["document_sha256"] for r in prompts[split]}
        assert len(hashes)==len(prompts[split])==64 and not seen.intersection(hashes)
        seen.update(hashes)
        for row in prompts[split]:
            assert row["gold"]==""
            row["prompt_ids"]=tok.encode(row["prompt"],add_special_tokens=False)
        put(root/(split+"-native-token-counts.json"),[len(r["prompt_ids"]) for r in prompts[split]])
    assert tok.encode(test[0]["prompt"],add_special_tokens=False)==test[0]["prompt_ids"]
    put(root/"environment.json",dict(python=platform.python_version(),torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),seed=cfg["source_config"]["seed"]))
    frozen=read(root/"frozen.json") if (root/"frozen.json").exists() else fit(root,policy,tok,prompts["fit"],offsets,cfg)
    assert frozen["checkpoint_sha256"]==cfg["budgets"]["50"]["sha256"] and frozen["base_offsets"]==offsets.tolist()
    policy.offsets=torch.tensor(frozen["offsets"],device=offsets.device,dtype=offsets.dtype)
    frozen_hash=digest(root/"frozen.json")
    confirmation_rows = generated(policy,tok,prompts["confirm"],root/"confirm")
    confirm = retention(confirmation_rows)
    assert confirm["questions"] == 64
    draws = np.random.default_rng(20261202).integers(0, 64, (2000, 64))
    kept = np.array([r["kept_sum"] for r in confirmation_rows])
    counts = np.array([r["scored_executions"] for r in confirmation_rows])
    interval = np.quantile(kept[draws].sum(axis=1) / counts[draws].sum(axis=1), [.025, .975])
    passed = .495 <= confirm["retention"] <= .505
    put(root/"confirmation.json", dict(**confirm, ci95=interval.tolist(),
        interval_method="Question-bootstrap percentile interval for the ratio of totals, 2000 draws.",
        frozen_sha256=frozen_hash, allowed_retention=[.495,.505],
        decision="proceed" if passed else "withhold_test", decision_utc=utc()))
    if not passed:
        return
    measured=generated(policy,tok,test,root/"scores")
    assert digest(root/"frozen.json")==frozen_hash
    def keyed(rs):
        j={r["document"]:r for r in rs}
        assert set(j)==ids and len(rs)==len(j)
        return [j[k] for k in sorted(ids)]
    cases=keyed(measured)
    correct=np.array([r["accuracy"] for r in cases])
    rng=np.random.default_rng(20261202)
    draws=rng.integers(0,len(cases),(2000,len(cases)))
    def metric(vals):
        return dict(value=float(vals.mean()),ci95=np.quantile(vals[draws].mean(axis=1),[.025,.975]).tolist())
    summary=dict(test=retention(cases),strict_accuracy=metric(correct),frozen_sha256=frozen_hash,comparisons={})
    for name,path in controls.items():
        old=keyed([json.loads(l) for l in path.read_text().splitlines()])
        assert all(a['gold']==b['gold'] for a,b in zip(cases,old))
        base=np.array([r["accuracy"] for r in old])
        summary["comparisons"][name]=dict(baseline_accuracy=metric(base),paired_delta=metric(correct-base),retention=retention(old))
    put(root/"summary.json",summary)
    put(root/"compute.json",dict(peak_gpu_bytes=torch.cuda.max_memory_allocated(),training_tokens=0))


if __name__=="__main__":
    study(Path(sys.argv[1]))
