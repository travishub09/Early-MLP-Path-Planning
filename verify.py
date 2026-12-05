"""Recompute paper results from the published observations. Run with Python 3 and NumPy."""
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from index_numbers import build

ROOT = Path(__file__).resolve().parent
SEED = 20261202


def load(path):
    return json.loads(path.read_text())


def question_rows(path):
    with gzip.open(path, 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == len({r['id'] for r in rows}) == len({r['document'] for r in rows}) == 1319
    return rows


def gsm(rows):
    return (np.mean([r['accuracy'] for r in rows]),
            sum(r['kept_sum'] for r in rows) / sum(r['scored_executions'] for r in rows))


def text_stats(rows):
    assert len(rows) == len({r['document'] for r in rows}) == 63
    n = sum(r['tokens'] for r in rows)
    dense = math.exp(sum(r['teacher_nll'] for r in rows) / n)
    sparse = math.exp(sum(r['student_nll'] for r in rows) / n)
    return dense, sparse, sparse / dense - 1, sum(r['tokens'] * r['routed_kept'] for r in rows) / n


def paired(first, second, key):
    a = {r[key]: r['accuracy'] for r in first}
    b = {r[key]: r['accuracy'] for r in second}
    assert a.keys() == b.keys()
    delta = np.array([a[k] - b[k] for k in sorted(a)])
    draws = np.random.default_rng(SEED).integers(0, len(delta), (2000, len(delta)))
    return delta.mean(), np.quantile(delta[draws].mean(axis=1), [.025, .975])


def near(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=2e-7)


def baseline():
    root = ROOT / 'baseline'
    for name, digest in load(root / 'source-sha256.json').items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
    spec = importlib.util.spec_from_file_location('numbers_archive', root / 'paper/make_numbers.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for fn in (module.setup, module.curves, module.baselines, module.reasoning, module.ablations):
        fn()
    assert module.ledger == load(root / 'ledger.json')
    print(f'Baseline measurements: {len(module.ledger)} ledger entries reproduced.')


def magnitude():
    rows_by_model = {}
    for model in ('mistral', 'qwen', 'smollm3'):
        p = ROOT / 'magnitude' / model
        rows = question_rows(p / 'questions.jsonl.gz')
        arms = {arm: [dict(id=r['id'], document=r['document'], **r[arm]) for r in rows]
                for arm in ('dense', 'calibrated', 'magnitude')}
        rows_by_model[model] = arms
        summary = load(p / 'summary.json')
        near(gsm(arms['magnitude']), [summary['accuracy'], summary['retention']])
        for control in ('dense', 'calibrated'):
            gap, ci = paired(arms['magnitude'], arms[control], 'id')
            near(gap, summary['paired'][control]['delta'])
            near(ci, summary['paired'][control]['ci95'])
    print('Table 9: all three GSM8K comparisons and paired intervals reproduced.')
    return rows_by_model


def depth(reference):
    p = ROOT / 'commit-depth'
    result = load(p / 'comparison.json')
    grouped = {}
    for a in result['arms']:
        d, h = a['commit_depth'], a['history']
        run = p / 'runs' / (f'd{d:02d}-' + ('history' if h else 'current'))
        if d == 2 and h:
            text = p / 'reference'
            rows = question_rows(text / 'd02-history.jsonl.gz')
        elif d == 28:
            text = run
            rows = reference['qwen']['magnitude']
        else:
            text = run / 'training/autoregressive/budget-50'
            rows = question_rows(run / 'questions.jsonl.gz')
        grouped[d, h] = rows
        near(text_stats(load(text / 'evaluation-documents.json')),
             [a[k] for k in ('dense_perplexity','perplexity','relative_increase','text_retention')])
        near(gsm(rows), [a['gsm8k_accuracy'], a['gsm8k_retention']])
    for a in result['paired']:
        d = a['depth']
        delta, ci = paired(grouped[d, True], grouped[d, False], 'document')
        near(delta, a['gsm8k_with_minus_without'])
        near(ci, a['gsm8k_paired_ci95'])
    print('Table 2: 11 operating points and five paired GSM8K history contrasts reproduced.')


def adaptation(reference):
    p = ROOT / 'math-adaptation'
    for model in ('qwen', 'smollm3'):
        groups, ppls = {}, {}
        contrast = load(p / f'{model}-comparison.json')
        for arm in ('math', 'general'):
            run = p / 'runs' / f'{model}-{arm}'
            rows = question_rows(run / 'questions.jsonl.gz')
            groups[arm] = rows
            near(gsm(rows), [contrast[arm+'_accuracy'], contrast[arm+'_retention']])
            summary = load(run / 'text-evaluation.json')['overall']
            stats = text_stats(load(run / 'text-evaluation-documents.json'))
            near(stats, [summary[k] for k in ('dense_perplexity','student_perplexity','relative_ppl_increase','routed_kept')])
            ppls[arm] = stats[1]
        delta, ci = paired(groups['math'], groups['general'], 'id')
        near(delta, contrast['paired_math_minus_general_accuracy'])
        near(ci, contrast['ci95'])
        near(ppls['math'] / ppls['general'] - 1, contrast['general_text']['relative_ppl_change'])
        original = gsm(reference[model]['calibrated'])[0]
        observed = gsm(reference[model]['magnitude'])[0]
        recovered = 100 * (gsm(groups['math'])[0]-original) / (observed-original)
        expected = 77.4 if model == 'qwen' else 54.7
        assert round(recovered, 1) == expected
        print(f'Table 10, {model}: {delta*100:+.2f} GSM8K points, {recovered:.1f}% of the original gap recovered.')



def cpu_streaming():
    folder = ROOT / 'baseline/results/mistral--gather-latency-v3/raw'
    summary = load(folder / 'summary.json')
    measurements = {}
    for arm in ('cpu-100-dense', 'cpu-30-gather', 'cpu-20-gather'):
        rows = load(folder / f'{arm}-documents.json')
        keys = {(row['document'], row['repeat']) for row in rows}
        assert len(keys) == len(rows) == 24
        tokens = sum(row['tokens'] for row in rows)
        rate = tokens / sum(row['seconds'] for row in rows)
        payload = sum(row['cpu_to_device_weight_payload_bytes'] for row in rows) / tokens
        near(rate, summary[arm]['inference_tokens_per_second'])
        near(payload, summary[arm]['cpu_to_device_weight_payload_bytes_per_token'])
        measurements[arm] = keys, rate, payload
    dense_keys, dense_rate, dense_payload = measurements['cpu-100-dense']
    for arm, printed in [('cpu-30-gather', (0.40, 52)), ('cpu-20-gather', (0.61, 65))]:
        keys, rate, payload = measurements[arm]
        assert keys == dense_keys
        near(rate / dense_rate, summary[arm]['speedup_vs_dense'])
        assert (round(rate / dense_rate, 2), round(100 * (1 - payload / dense_payload))) == printed
    print('Section 9: both CPU-streaming speed ratios and weight-payload reductions reproduced.')


if __name__ == '__main__':
    assert build() == load(ROOT / "paper/measurements.json")
    baseline()
    references = magnitude()
    depth(references)
    adaptation(references)
    cpu_streaming()
