"""Benchmark the shipped NT-50 and its task-calibrated offsets with the original scorer."""
import gzip
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
from original_downstream import choice, digest, models, process, put, read, reasoning


def rows(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def encode(tokenizer, items, task):
    for item in items:
        ids = tokenizer.encode(item["prompt"])
        item["prompt_ids"] = ids
        if task == "mmlu":
            options = [tokenizer.encode(item["prompt"] + " " + c) for c in "ABCD"]
            assert all(seq[:-1] == ids for seq in options)
            item["choice_token_ids"] = [seq[-1] for seq in options]


def evaluate(policy, tok, items, folder, task):
    folder.mkdir(exist_ok=True, parents=True)
    ordered = sorted(items, key=lambda row: (len(row["prompt_ids"]), row["id"]))
    scores = []
    for i in range(0, len(ordered), 4):
        group = ordered[i:i+4]
        path = folder / f"batch-{i:05}.json"
        if not path.exists():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result, = process(task, policy, tok, group, set(), 4)
            put(path, result)
        result = read(path)
        assert [v["document"] for v in result] == [r["document_sha256"] for r in group]
        scores.extend(result)
    return scores


def totals(items, task):
    counts = [i["scored_executions"] for i in items]
    assert counts == [len(r["tokens"]) if task == "gsm8k" else 1 for r in items]
    n = sum(counts)
    kept = sum(r["kept_sum"] for r in items)
    return dict(questions=len(items), executions=n, kept_sum=kept, retention=kept/n)


def interval(numerator, denominator):
    rng = np.random.default_rng(20261202)
    a, b = np.asarray(numerator), np.asarray(denominator)
    samples = []
    for _ in range(40):
        idx = rng.integers(0, len(a), (50, len(a)))
        samples.extend(a[idx].sum(1) / b[idx].sum(1))
    return np.quantile(samples, [.025, .975]).tolist()


@torch.inference_mode()
def study(root):
    identity = read(root/"identity.json")
    revision = (Path(__file__).resolve().parents[1]/"revision").read_text().strip()
    put(root/"scorer-identity.json", dict(scorer_git_commit=revision, dispatcher_git_commit=identity["git_commit"],
        sha256=digest(Path(__file__))))
    cfg = read(root / "config.json")
    model, task = cfg["model"], cfg["task"]
    assert digest(Path(choice.__file__)) == cfg["historical_task"]["choice_sha256"]
    assert digest(Path(reasoning.__file__)) == cfg["historical_task"]["extracted_module_sha256"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    policies, tok = models(root, model, cfg)
    put(root / "environment.json", dict(python=platform.python_version(), torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(), tokenizer=str(tok.name_or_path), training_tokens=0))
    spec = cfg["study_inputs"]
    testfile = Path(spec["test_file"])
    assert digest(testfile) == spec["test_sha256"]
    test = rows(testfile)
    assert len(test) == len({r["id"] for r in test}) == spec["examples"]
    if model == "mistral":
        assert all(tok.encode(r["prompt"]) == r["prompt_ids"] for r in test)
    else:
        encode(tok, test, task)
    if "frozen_test" in cfg:
        prior = cfg["frozen_test"]
        locked = digest(root/"frozen.json")
        confirmation = read(root/"confirmation.json")
        frozen = read(root/"frozen.json")
        assert digest(root/"confirmation.json") == prior["confirmation_sha256"]
        assert locked == prior["frozen_sha256"] == confirmation["frozen_sha256"]
        lo, hi = prior["confirmation_band"]
        passed = lo <= confirmation["retention"] <= hi
        assert passed
        policy = policies["nt50"]
        original = policy.offsets.clone()
        assert original.tolist() == frozen["shipped_offsets"]
        assert frozen["checkpoint_sha256"] == cfg["budgets"]["50"]["sha256"]
        policy.offsets = original.new_tensor(frozen["offsets"])
        assert (original + frozen["shift"]).equal(policy.offsets)
    else:
        exclude = {h for r in test for h in r["fewshot_sha256"]} | {r["document_sha256"] for r in test}
        samples = {}
        for fold in ("fit", "confirm"):
            file = root / (fold + ".jsonl.gz")
            assert digest(file) == spec[fold]
            part = rows(file)
            ids = {r["document_sha256"] for r in part}
            assert len(part) == len(ids) == spec["n_fit"] and ids.isdisjoint(exclude)
            exclude.update(ids)
            encode(tok, part, task)
            samples[fold] = part
            put(root / (fold + "-token-counts.json"), [len(r["prompt_ids"]) for r in part])

        policy = policies["nt50"]
        original = policy.offsets.clone()
        shift, lo, hi = 0., None, None
        trials = []
        for i in range(16):
            policy.offsets = original + shift
            out = evaluate(policy, tok, samples["fit"], root/"fit"/f"trial-{i:02}", task)
            stats = totals(out, task)
            trials.append(dict(shift=shift, **stats))
            put(root/"trials.json", trials)
            if .495 <= stats["retention"] <= .505:
                break
            if stats["retention"] > .5:
                lo = shift
            else:
                hi = shift
            if lo is not None and hi is not None:
                assert lo < hi
                shift = (hi + lo)/2
            else:
                shift = (.5 if lo is not None else -.5) if i == 0 else 2*shift
        else:
            put(root/"decision.json", dict(status="withheld", reason="Fit missed tolerance"))
        fit_ok = .495 <= trials[-1]["retention"] <= .505
        passed, locked = False, None
        if fit_ok:
            put(root/"frozen.json", dict(shift=shift, offsets=policy.offsets.tolist(),
                shipped_offsets=original.tolist(), checkpoint_sha256=cfg["budgets"]["50"]["sha256"]))
            locked = digest(root/"frozen.json")
            confirmation = evaluate(policy, tok, samples["confirm"], root/"confirm", task)
            stats = totals(confirmation, task)
            passed = .495 <= stats["retention"] <= .505
            put(root/"confirmation.json", dict(**stats, passed=passed, frozen_sha256=locked,
                ci95=interval([r["kept_sum"] for r in confirmation], [r["scored_executions"] for r in confirmation])))
            if not passed:
                put(root/"decision.json", dict(status="withheld", reason="Independent retention outside 49.5–50.5%"))
    scores = {}
    if passed:
        scores["calibrated"] = evaluate(policy, tok, test, root/"scores"/"calibrated", task)
    policy.offsets = original
    for arm in ("nt50", "dense"):
        if arm in cfg["controls"]:
            control = cfg["controls"][arm]
            path = Path(control["path"])
            if "batches" in control:
                scores[arm] = []
                for name, checksum in control["batches"].items():
                    assert digest(path/name) == checksum
                    scores[arm].extend(read(path/name))
            else:
                assert digest(path) == control["sha256"]
                scores[arm] = [json.loads(l) for l in path.read_text().splitlines()]
        else:
            scores[arm] = evaluate(policies[arm], tok, test, root/"scores"/arm, task)
    gold = {(r["id"], r["document_sha256"]): r["gold"] for r in test}
    if task == "gsm8k":
        gold = {key: reasoning.number("#### " + value) for key, value in gold.items()}
        assert all(value is not None for value in gold.values())
    metrics, correct = {}, {}
    for arm, values in scores.items():
        by_doc = {(r["id"], r["document"]):r for r in values}
        assert len(values) == len(by_doc) == len(test) and by_doc.keys() == gold.keys()
        assert all(r["gold"] == gold[h] for h,r in by_doc.items())
        a = np.array([by_doc[h]["accuracy"] for h in sorted(gold)], dtype=float)
        correct[arm] = a
        metrics[arm] = dict(**totals(values,task), correct=int(a.sum()), accuracy=float(a.mean()),
                            ci95=interval(a, np.ones(len(a))))
    paired = {}
    for arm in ("nt50","dense") if passed else ():
        diff = correct["calibrated"] - correct[arm]
        paired[arm] = dict(delta=float(diff.mean()), ci95=interval(diff, np.ones(len(diff))))
    assert locked is None or digest(root/"frozen.json") == locked
    put(root/"summary.json", dict(arms=metrics, paired=paired, frozen_sha256=locked,
        inference="single seed, percentile paired question bootstrap, 2000 draws"))
    put(root/"compute.json", dict(peak_gpu_bytes=torch.cuda.max_memory_allocated(), training_tokens=0))


if __name__ == "__main__":
    study(Path(sys.argv[1]).resolve())
