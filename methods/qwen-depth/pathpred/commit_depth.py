"""Activation-selected prefix for the commit-depth experiment (one-based depth)."""
from contextlib import ExitStack, contextmanager
import torch


def commit_source(model, depth):
    return model.get_input_embeddings() if depth == 0 else model.model.layers[depth - 1]


@contextmanager
def observed_prefix(model, controller, planner, *, masks=None):
    """Set the gate before down_proj reads it, leaving its numerical path intact."""
    with ExitStack() as stack:
        for layer in range(2, planner.config.dense_prefix):
            def select(module, inputs, layer=layer):
                keep = inputs[0].detach().float().abs() > planner.prefix_cutoffs[layer - 2]
                controller.state.gates[layer, 'mlp'] = keep
                if masks is not None:
                    masks[layer] = keep
            handle = model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(select)
            stack.callback(handle.remove)
        yield


@torch.no_grad()
def fit_prefix(model, controller, ids, prefix, valid=None):
    """Calibrate each layer on activations produced by already-calibrated layers."""
    values = []
    with ExitStack() as hooks, controller.use_gates():
        for layer in range(2, prefix):
            def fit(module, inputs, layer=layer):
                magnitude = inputs[0].float().abs()
                sample = magnitude if valid is None else magnitude[valid]
                # kthvalue avoids quantile's 2**24 element limit.
                sample = sample.reshape(-1)
                cutoff = sample.kthvalue((sample.numel()+1)//2).values
                values.append(cutoff.detach())
                controller.state.gates[layer, 'mlp'] = magnitude > cutoff
            h = model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(fit)
            hooks.callback(h.remove)
        model.model(ids, attention_mask=valid, use_cache=False)
    return torch.stack(values) if values else torch.empty(0,device=ids.device)
