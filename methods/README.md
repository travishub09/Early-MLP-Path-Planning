# Method snapshots

The directories preserve the scientific routines used in the archived experiments. The [verification entry point](../verify.py) reads saved records and can be run independently of these GPU training scripts.

- [original](original/) contains historical planner training and evaluation code.
- [qwen-depth](qwen-depth/) implements the Qwen commit-depth and previous-path conditions.
- [math-adaptation](math-adaptation/) contains the adaptation and evaluation routines used for the equal-token controls.
- [observed-magnitude](observed-magnitude/) contains the GSM8K reference that selects neurons from their observed activation magnitudes.
- [historical_task](historical_task/) preserves the historical answer-scoring and generation routines used in the reference evaluation. Its pinned source fingerprints are in the [parent configuration](../magnitude/qwen/parent-config.json).

The snapshots retain the original imports and filesystem conventions. Running the original GPU jobs requires the associated training environment, prepared data, model revision, planner weights and calibration tensors. See the [weight inventory](../checkpoints/README.md) for availability.
