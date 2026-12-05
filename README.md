# How Early Is a Token’s MLP Computation Decided?

**Planning Per-Neuron Masks in SwiGLU Language Models** · Travis Waters · December 2026 preprint

[Read the paper](paper/Paper-Arxiv.pdf) · [Find a number by table or figure](PAPER-INDEX.md) · [Numerical provenance](paper/measurements.json) · [Planner checkpoints](checkpoints/README.md)

The Neural Transformer predicts a token’s MLP-neuron masks for the remaining layers of a frozen language model. This repository contains experiments on Qwen3-1.7B-Base, SmolLM3-3B-Base and Mistral-7B-v0.1, including the Qwen commit-depth sweep and the experiment that adapted Qwen and SmolLM3 planners to GSM8K.

![Qwen commit depth, text perplexity and GSM8K accuracy](paper/figures/figure-2-commit-depth.png)

On Qwen, reading the residual after layer 4 gave nearly identical text perplexity with and without explicit previous-token history. On the same depth comparison, history improved strict GSM8K accuracy by 4.78 percentage points (paired 95% interval 2.20–7.36), at 49.64% versus 48.48% retention on generated answers. Moving the commit point deeper also gives more layers their own activation-based masks. [All operating points](commit-depth/TABLE.md)

Training the layer-2 planner on GSM8K examples improved accuracy over an equal-token general-text control by 14.63 points on Qwen (48.90% versus 48.21% kept) and 24.87 on SmolLM3 (46.33% versus 45.54% kept). General-text perplexity rose by 23.75% and 15.29% relative to the respective controls. Each reasoning arm used one training seed. [Qwen comparison](math-adaptation/qwen-comparison.json) · [SmolLM3 comparison](math-adaptation/smollm3-comparison.json)

## Reproduce the main results on CPU

From the root of a fresh clone, using Python 3.10 or later:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
```

The observations are already in the checkout. The verifier checks the baseline source manifest and ledger, recomputes token-weighted perplexity and realized retention, joins GSM8K answers by identity, and reproduces the five depth/history accuracy intervals, the three magnitude comparisons and the two math-adaptation contrasts. Downloading base models or checkpoints is unnecessary for these checks. Gzipped JSONL contains one record per example and can be read with Python’s standard gzip module.

## What is here

| Directory | Contents |
|---|---|
| [paper](paper/) | Author’s final PDF, its four figures, and the manuscript-number index |
| [baseline](baseline/) | Training configuration, archived numerical ledger, per-document quality, HellaSwag, MMLU, GSM8K, GRIFFIN, NeuroPrefetcher and Qwen ablations |
| [commit-depth](commit-depth/) | Prespecified plan, all 11 operating points, per-question scores, per-document losses, calibration records, training histories and paired contrasts |
| [magnitude](magnitude/) | Three-family GSM8K observed-magnitude reference, paired answers, calibration splits, thresholds and reproduction checks |
| [math-adaptation](math-adaptation/) | Math and equal-token general controls, training counts and histories, held-out text results, GSM8K answers, thresholds and paired comparisons |
| [methods](methods/) | Source snapshots of the scientific training and evaluation routines. Original runs also used pinned model files and prepared training corpora. |
| [checkpoints](checkpoints/) | Weight index, size, SHA-256, calibration information and links |

## Reading the results

Retention counts the fraction of neurons kept in routed MLP layers; the percentages are measured separately for held-out text and generated answers. PPL changes are relative to the corresponding dense reference unless a different baseline is named. The 63 text documents were reused across experiments. The bootstrap intervals quantify evaluation-sample uncertainty. The commit-depth experiment varies both the readout layer and the length of the planned suffix. The math-trained planners were evaluated at depth 2 only.

The PDF is the author's final Desktop manuscript, dated December 5, 2026 in the archive. Appendix A pins the original results at [627843e](https://github.com/travishub09/Early-MLP-Path-Planning/tree/627843eb7d05e32cbaf6fc5ea65ea25a140bfcdb). The [CPU-streaming timing records](baseline/results/mistral--gather-latency-v3/) cited in the discussion accompany this version. The text and generation protocols used physical batching, including batched documents and four-question GSM8K batches. The HellaSwag prompt supplies the first answer-token likelihood densely. The two-layer-ahead 7.15× and 6.35× excess-perplexity ratios include additional end-to-end training. [Original protocol and historical record notes](baseline/paper/record-review.md)
