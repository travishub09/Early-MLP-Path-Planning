"""Run from the original per-family scoring environment with a prepared run folder."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from nt50_task_calibration import evaluate, interval, rows, totals
from original_downstream import choice, digest, models, put, read, reasoning
from teal_gsm8k_policy import MagnitudePolicy


def set_cutoffs(policy, values):
    device = next(policy.model.parameters()).device
    thresholds = torch.tensor(values, device=device, dtype=torch.float32)
    if not torch.isfinite(thresholds).all() or (thresholds <= 0).any():
        raise ValueError("Invalid threshold")
    policy.cutoffs = thresholds


def bind_inputs(root, tokenizer, model):
    manifest = read(root / "inputs.json")
    samples = {}
    for split in ("test", "fit", "confirm"):
        path = root / (split + ".jsonl.gz")
        assert digest(path) == manifest[split]
        items = rows(path)
        hashes = {r["document_sha256"] for r in items}
        assert len(items) == len(hashes) == (1319 if split == "test" else 64)
        if split == "test":
            excluded = {h for r in items for h in r["fewshot_sha256"]}
            assert len(excluded) == 8
        assert hashes.isdisjoint(excluded)
        excluded.update(hashes)
        for item in items:
            ids = (tokenizer.encode(item["prompt"], add_special_tokens=False) if model == "qwen"
                   else tokenizer.encode(item["prompt"]))
            if split == "test" and model != "smollm3":
                assert item["prompt_ids"] == ids
            item["prompt_ids"] = ids
        samples[split] = items
    return samples


def initialize(policy, tok, items, target):
    policy.capture = True
    try:
        ordered = sorted(items, key=lambda r: (len(r["prompt_ids"]), r["id"]))
        for i in range(0, len(ordered), 4):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                reasoning.first_prediction(policy, ordered[i:i + 4])
        base = [float(torch.quantile(torch.cat(layer).flatten(), 1-target))
                for layer in policy.samples]
    finally:
        policy.capture = False
        policy.samples = [[] for _ in policy.projections]
    return base


def fit(root, policy, tok, sample, target):
    trials = []
    base = initialize(policy, tok, sample, target)
    low = high = None
    scale = 1.0
    for i in range(12):
        values = [v*scale for v in base]
        set_cutoffs(policy, values)
        stats = totals(evaluate(policy, tok, sample, root/"fit"/f"trial-{i:02d}", "gsm8k"), "gsm8k")
        trials.append(dict(scale=scale, **stats))
        put(root/"trials.json", trials)
        if abs(stats["retention"] - target) <= .005:
            break
        if stats["retention"] > target:
            low = scale
        else:
            high = scale
        if low is not None and high is not None:
            scale = math.sqrt(low*high)
        elif low is not None:
            scale *= 1.5
        else:
            scale /= 1.5
    else:
        # Selection uses fit retention only, with a prespecified nearest-trial fallback.
        scale = min(trials, key=lambda t: abs(t["retention"]-target))["scale"]
    return dict(target=target, base=base, multiplier=scale, cutoffs=[v*scale for v in base])


def pair(summary, scores, control, arm):
    def keyed(records):
        by_key = {(r["id"], r["document"]): r for r in records}
        assert len(by_key) == len(records) == 1319
        return by_key
    out, ref = keyed(scores), keyed(control)
    assert ref.keys() == out.keys()
    keys = sorted(ref)
    assert all(out[k]["gold"] == ref[k]["gold"] for k in keys)
    diff = np.array([int(out[k]["accuracy"])-int(ref[k]["accuracy"]) for k in keys])
    gap = float(diff.mean())
    summary["paired"][arm] = dict(delta=gap, ci95=interval(diff, np.ones(len(diff))),
        teal_only_correct=int((diff == 1).sum()), control_only_correct=int((diff == -1).sum()),
        control_accuracy=float(np.mean([ref[k]["accuracy"] for k in keys])),
        control_retention=sum(v["kept_sum"] for v in ref.values())/sum(v["scored_executions"] for v in ref.values()))


@torch.inference_mode()
def main(root):
    cfg = read(root/"parent-config.json")
    spec = read(root/"inputs.json")
    assert digest(root/"parent-config.json") == spec["parent_config"]
    assert digest(Path(reasoning.__file__)) == cfg["historical_task"]["extracted_module_sha256"]
    assert digest(Path(choice.__file__)) == cfg["historical_task"]["choice_sha256"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    policies, tok = models(root, spec["model"], cfg)
    dense = policies["dense"]
    policy = MagnitudePolicy(dense)
    samples = bind_inputs(root, tok, spec["model"])
    # A zero-masking all-keep intervention must reproduce the original dense decoder.
    # Use the fixed first sorted fit batch so test outcomes cannot influence this check.
    group = sorted(samples["fit"], key=lambda r: (len(r["prompt_ids"]), r["id"]))[:4]
    device = next(policy.model.parameters()).device
    policy.cutoffs = torch.full((len(policy.projections),), -1., device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        control_rows = reasoning.generate(dense, group, tok, 8)
        observed_rows = reasoning.generate(policy, group, tok, 8)
    assert [r["tokens"] for r in control_rows] == [r["tokens"] for r in observed_rows]
    assert all(r["kept_sum"] == r["scored_executions"] for r in observed_rows)
    put(root/"dense-parity.json", dict(
        docs=[r["document"] for r in observed_rows], decoded_tokens=[r["tokens"] for r in observed_rows],
        all_kept=True, dense_tokens_equal=True, scope="first eight greedy predictions on four fit prompts"))
    controls = {}
    for arm in ("calibrated","dense"):
        path = root/(arm+".jsonl")
        assert digest(path) == spec[arm]
        controls[arm] = [json.loads(line) for line in path.read_text().splitlines()]
    assert abs(sum(r["kept_sum"] for r in controls["calibrated"])/sum(
        r["scored_executions"] for r in controls["calibrated"])-spec["target"]) < 1e-9
    frozen = root/"frozen.json"
    if not frozen.exists():
        put(frozen, fit(root, policy, tok, samples["fit"], spec["target"]))
    lock = digest(frozen)
    set_cutoffs(policy, read(frozen)["cutoffs"])
    check = totals(evaluate(policy,tok,samples["confirm"],root/"confirmation","gsm8k"), "gsm8k")
    put(root/"confirmation.json", dict(**check, frozen_sha256=lock))
    if not .45 <= check["retention"] <= .55:
        put(root/"decision.json",dict(status="withheld",reason="Confirmation outside 45–55%"))
        return
    test = evaluate(policy, tok, samples["test"], root/"scores", "gsm8k")
    assert digest(frozen) == lock
    accuracy = np.array([r["accuracy"] for r in test])
    result = dict(**totals(test,"gsm8k"), accuracy=float(accuracy.mean()),
        ci95=interval(accuracy,np.ones(len(accuracy))), paired={}, correct=int(accuracy.sum()),
        lenient_accuracy=float(np.mean([r["accuracy_flexible"] for r in test])),
        stopped_at_token_cap=sum(r["stop_reason"]=="length" for r in test), frozen_sha256=lock)
    for arm, records in controls.items():
        pair(result, test, records, arm)
    result["retention_difference_vs_nt"] = result["retention"] - spec["target"]
    result["within_one_percentage_point"] = abs(result["retention_difference_vs_nt"]) <= .01
    put(root/"summary.json",result)
    put(root/"compute.json",dict(peak_gpu_bytes=torch.cuda.max_memory_allocated(),training_tokens=0))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
