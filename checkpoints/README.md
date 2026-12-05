# Planner weights

[Download the GitHub release](https://github.com/travishub09/Early-MLP-Path-Planning/releases/tag/planner-weights-v1) · [File names, sizes and SHA-256](files.json) · [Mistral NT-50/40/30/20 and calibration on Hugging Face](https://huggingface.co/Tmoney29/neural-transformer)

The files contain learned planner tensors. Use the corresponding frozen base model, tokenizer, previous-token activation calibration and gate offsets for the intended evaluation.

| Asset names | Run |
|---|---|
| qwen- or smollm3- followed by a seed and nt30/nt20 | Independently trained text-curve checkpoints, including both Qwen seeds. Select the matching model, seed and target under [the low-retention collection](../baseline/results/planner--low-retention-checkpoints-v1). |
| qwen-math, qwen-general, smollm3-math or smollm3-general followed by adapted | The four final domain-adapted planners. Text thresholds are in text-threshold.json and GSM8K thresholds are in task-frozen.json under [the matching run](../math-adaptation/runs). |
| d00, d02, d04, d08 or d16 followed by history/current | The nine newly trained Qwen commit-depth arms. History includes the preceding token’s observed path. Current omits that input. The final checkpoint follows 2M end-to-end tokens. See [each run](../commit-depth/runs) for text and GSM8K thresholds. The original d02-history condition is a reused NT-50 reference. The d28 magnitude endpoint requires no planner. |

The [SmolLM3 calibration file](smollm3-calibration.safetensors) contains the original q75 and frequency tensors. The release index covers the weights available for this publication. Some original Qwen/SmolLM3 NT-50/40 assets and the original Qwen q75 tensor are outside this checkout. The CPU result verifier works directly from saved observations for those conditions.
