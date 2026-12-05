"""Observed-magnitude selection at the down-projection input in the paper decoder."""
from contextlib import ExitStack

import torch


class MagnitudePolicy:
    def __init__(self, dense_policy, prefix=2):
        self.dense = dense_policy
        self.model = dense_policy.model
        self.projections = [layer.mlp.down_proj for layer in self.model.model.layers[prefix:]]
        if not self.projections:
            raise ValueError("No routed MLPs")
        self.cutoffs = None
        self.capture = False
        self.samples = [[] for _ in self.projections]
        self.last_masks = None

    def reset(self):
        self.dense.reset()
        self.last_masks = None

    def prefill(self, ids, valid):
        return self.dense.prefill(ids, valid)

    def step(self, ids, valid):
        masks = []

        def hook_for(layer):
            def apply(module, args):
                values, = args
                if values.ndim != 3 or values.shape[1] != 1 or layer != len(masks):
                    raise RuntimeError("Expected one ordered down-projection call per routed decode layer")
                magnitude = values.detach().float().abs()
                if self.capture:
                    self.samples[layer].append(magnitude[:, 0].cpu())
                    masks.append(torch.ones_like(values[:, 0], dtype=torch.bool))
                    return None
                if self.cutoffs is None or len(self.cutoffs) != len(self.projections):
                    raise ValueError("Set a cutoff for every routed MLP")
                keep = magnitude > self.cutoffs[layer]
                masks.append(keep[:, 0])
                return (values.masked_fill(~keep, 0),)
            return apply

        with ExitStack() as stack:
            for layer, projection in enumerate(self.projections):
                handle = projection.register_forward_pre_hook(hook_for(layer))
                stack.callback(handle.remove)
            logits = self.dense.step(ids, valid)
        if len(masks) != len(self.projections):
            raise RuntimeError("Model bypassed a down-projection hook")
        self.last_masks = torch.stack(masks, dim=1)
        return logits

    def masks(self):
        return self.last_masks
