"""Build the numerical source index using the numbering in the final manuscript."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD_SECTIONS = {
    'Table 1': 'Table 1', 'Section 3': 'Section 3', 'Table 2': 'Table 7 / Figure 3',
    'Figure 2': 'Figure 3', 'Table 3': 'Table 4', 'Table 4': 'Table 5',
    'Table 5': 'Table 8 / Figure 4', 'Section 5.1': 'Section 5 controls',
    'Table 6 / Section 7': 'Tables 3 and 6 / Section 6', 'Table 6': 'Tables 3 and 6',
    'Section 7': 'Section 6 ablations', 'Section 6': 'Calibration analysis',
}


def load(file):
    return json.loads((ROOT / file).read_text())


def build():
    rows = []
    for row in load('baseline/ledger.json'):
        rows.append(dict(row, section=OLD_SECTIONS[row['section']], source='baseline/' + row['source']))

    def fields(section, arm, file, stem, keys, multiplier=100):
        root = load(file)
        for key in keys:
            pointer = stem + '/' + key
            value = root
            for part in pointer.strip('/').split('/'):
                value = value[int(part)] if isinstance(value, list) else value[part]
            values = enumerate(value) if isinstance(value, list) else [(None, value)]
            for i, v in values:
                leaf = key if i is None else f'{key}/{i}'
                rows.append(dict(section=section, arm=arm, metric=leaf, value=multiplier*v,
                                 source=file, pointer=stem + '/' + leaf, multiplier=multiplier))

    file = 'commit-depth/comparison.json'
    for i, arm in enumerate(load(file)['arms']):
        label = f"d{arm['commit_depth']:02d} " + ('magnitude' if arm['commit_depth'] == 28 else
                 'with history' if arm['history'] else 'without history')
        fields('Table 2 / Figure 2', label, file, f'/arms/{i}',
               ['relative_increase', 'text_retention', 'gsm8k_accuracy', 'gsm8k_retention', 'ppl_increase_ci'])
        fields('Table 2 / Figure 2', label, file, f'/arms/{i}', ['perplexity', 'dense_perplexity'], 1)
    for i, arm in enumerate(load(file)['paired']):
        label = f"d{arm['depth']:02d} paired history contrast"
        fields('Table 2 / Figure 2', label, file, f'/paired/{i}', ['gsm8k_with_minus_without', 'gsm8k_paired_ci95'])
        fields('Section 5', label, file, f'/paired/{i}', ['ppl_without_minus_with','paired_ppl_ci95'], 1)

    fields('Table 3', 'Qwen fixed mask', 'baseline/results/core--neuron-guessing-v1/raw/evaluation.json',
           '/results/fixed-50/overall', ['relative_ppl_increase','routed_mlp_retained'])
    fields('Table 3', 'Qwen NeuroPrefetcher-style, 512 centroids', 'baseline/results/neuro--neuro-quality-v1/raw/evaluation-0.5162.json',
           '/overall', ['relative_ppl_increase','routed_kept'])
    for model in ('qwen','smollm3','mistral'):
        file = f'magnitude/{model}/summary.json'
        fields('Table 9', model + ' magnitude', file, '', ['accuracy','retention','ci95'])
        for control in ('calibrated','dense'):
            fields('Table 9', model + ' magnitude vs ' + control, file, '/paired/' + control,
                   ['control_accuracy','control_retention','delta','ci95'])
    for model in ('qwen','smollm3'):
        file = f'math-adaptation/{model}-comparison.json'
        fields('Table 10', model, file, '', ['math_accuracy','general_accuracy','math_retention',
               'general_retention','paired_math_minus_general_accuracy','ci95'])
        fields('Table 10', model, file, '/general_text', ['relative_ppl_change','ci95'])
        for arm in ('math','general'):
            file = f'math-adaptation/runs/{model}-{arm}/text-evaluation.json'
            fields('Table 10', model + ' ' + arm, file, '/overall', ['relative_ppl_increase','routed_kept'])
    # The discussion estimates dense backbone FLOPs per token as twice its parameter count.
    compute_sources = (
        ('Qwen3-1.7B', 'baseline/results/planner--planner-v1/raw/autoregressive/budget-50/training.json',
         'math-adaptation/runs/qwen-math/launch-evidence.json', '/architecture/backbone_parameters'),
        ('Mistral-7B', 'baseline/results/mistral--mistral-lower-v1/raw/budget-30/checkpoint-10000000.json',
         'baseline/results/mistral--mistral-comparisons-v1/raw/prefix-2-prompt-64/budget-40/documents/planner.json',
         '/backbone_parameters'),
    )
    for arm, planner_file, model_file, model_pointer in compute_sources:
        planner_flops = load(planner_file)['accounting']['dense_matmul_flops_per_token']
        parameters = load(model_file)
        for field in model_pointer.strip('/').split('/'):
            parameters = parameters[field]
        rows.append(dict(section='Section 9 planner compute', arm=arm, metric='estimated_planner_compute_pct',
                         value=100 * planner_flops / (2 * parameters), source=planner_file,
                         pointer='/accounting/dense_matmul_flops_per_token', reference_source=model_file,
                         reference_pointer=model_pointer, formula='100 * planner_flops / (2 * backbone_parameters)'))

    file = 'baseline/results/mistral--gather-latency-v3/raw/summary.json'
    measurements = load(file)
    payload = 'cpu_to_device_weight_payload_bytes_per_token'
    for arm in ('cpu-100-dense', 'cpu-30-gather', 'cpu-20-gather'):
        fields('Section 9 CPU streaming', arm, file, '/' + arm, [payload, 'inference_tokens_per_second'], 1)
        fields('Section 9 CPU streaming', arm, file, '/' + arm, ['routed_kept'])
        if arm != 'cpu-100-dense':
            fields('Section 9 CPU streaming', arm, file, '/' + arm, ['speedup_vs_dense'], 1)
            saved = 100 * (1 - measurements[arm][payload] / measurements['cpu-100-dense'][payload])
            rows.append(dict(section='Section 9 CPU streaming', arm=arm, metric='weight_payload_reduction_pct',
                             value=saved, source=file, pointer=f'/{arm}/{payload}',
                             reference_pointer=f'/cpu-100-dense/{payload}', formula='100 * (1 - value / reference)'))
    return rows


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
