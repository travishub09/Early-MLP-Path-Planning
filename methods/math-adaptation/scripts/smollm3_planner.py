"""Run an original Qwen training stage on a frozen native SmolLM3 backbone."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, SmolLM3ForCausalLM

from pathpred.gated_qwen import GateController
from pathpred.open_loop import PlannerConfig, SuffixPlanner
from scripts import planner_experiment as pe

MODEL = Path('configs/smollm3-3b-base.json')
HELDOUT = Path('data/smollm3-heldout-v1')
ROOT = Path('artifacts/smollm3-planner-v1')


def make_planner(cfg, settings, device):
    if cfg.model_type != 'smollm3' or cfg.hidden_act != 'silu':
        raise ValueError('Expected the native SmolLM3 SwiGLU model.')
    return SuffixPlanner(PlannerConfig(llm_layers=cfg.num_hidden_layers,
        hidden_size=cfg.hidden_size, units=cfg.intermediate_size, dense_prefix=2,
        width=settings['width'], depth=settings['depth'], heads=settings['heads'],
        autoregressive=True, previous_path=True)).to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['copy', 'scheduled', 'e2e'])
    parser.add_argument('--budget', type=int, choices=[40, 50], default=50)
    args = parser.parse_args()
    model_ref = json.loads(MODEL.read_text())
    options = dict(revision=model_ref['revision'], local_files_only=True)
    cfg = AutoConfig.from_pretrained(model_ref['model_id'], **options)
    settings_path = Path('configs/smollm3-planner.json')
    settings = json.loads(settings_path.read_text())
    def load_backbone():
        model = SmolLM3ForCausalLM.from_pretrained(model_ref['model_id'], dtype=torch.bfloat16,
            attn_implementation='eager', device_map={'':'cuda'}, **options).eval()
        return model, GateController(model, group_size=1)

    original_data = pe.data
    def checked_data(source):
        path = Path(source)
        manifest = json.loads((path/'manifest.json').read_text())
        identity = manifest.get('model', manifest)
        if any(identity.get(k)!=v for k,v in model_ref.items()):
            raise ValueError(f'Unexpected tokenizer in {path}')
        return original_data(path)

    def heldout():
        tensors, rows = checked_data(HELDOUT)
        return tensors['input_ids'], [r for r in rows if r['split']=='validation'], [r for r in rows if r['split']=='test']

    original_fp = pe.fingerprint
    def fingerprint(file, variant):
        fp = original_fp(file,variant)
        for item in [MODEL, Path(__file__), ROOT/'calibration.json']:
            fp['files'][str(item)] = pe.file_sha256(item)
        return fp

    pe.ROOT = ROOT
    pe.CAL = ROOT/'calibration.safetensors'
    pe.data = checked_data
    pe.backbone = load_backbone
    pe.planner = lambda variant, c: make_planner(cfg,c,'cuda')
    pe.selections = heldout
    pe.fingerprint = fingerprint
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    pe.train(settings,settings_path,'autoregressive',args.stage,args.budget)


if __name__ == '__main__':
    main()
