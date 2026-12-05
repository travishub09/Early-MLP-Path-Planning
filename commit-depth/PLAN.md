# Qwen commit depth and previous-token path information

Approved 2026-12-03 Pacific, before training. Nine new planners, single paired seed, combined hard cap USD 60 including storage. This hybrid runtime was explicitly requested by the author.

## Question

With all 26 suffix MLPs sparsified at about half retention, how do text perplexity and generated GSM8K accuracy change as direct observation replaces early prediction, and what does explicit previous-token path information add at each depth?

## Primary metric and decision rule

Primary endpoint is the token-weighted relative increase in held-out perplexity over the shared dense scorer. Show the entire curve; no winner selection, adaptive extensions or early stopping. The prespecified history contrast within each depth is PPL without history minus PPL with history; show its paired 95% document bootstrap interval stratified by domain. GSM8K is a secondary endpoint with strict accuracy, discordant counts and paired 95% question bootstrap intervals. Use 2,000 draws, seed 20261202, and label these single-seed comparisons. No equivalence margin or estimated layer of sufficiency is assumed.

## Conditions

Freeze Qwen/Qwen3-1.7B-Base, original tokenizer, checkpoint coordinate order, seed 20261113, corpora, data order and original staged recipe. All attention and MLPs 1–2 dense. For one-indexed d in 0, 2, 4, 8, 16 and 28, layers 3 through d use calibrated observed absolute SwiGLU down-input magnitude. The planner generates all masks for layers max(3,d+1) through 28 before the first of them executes, conditioning on the actual sparse-prefix residual at d. At d=0 the planner uses the current input embedding, even though the first two backbone layers still execute densely. At d=28 use a single pure observed-selector control. No fixed per-layer top-k at evaluation. Keep the original autoregressive generation of masks across layers and the original base-model decoder.

Nine new planners (with explicit history at 0, 4, 8, 16; without it at 0, 2, 4, 8, 16). Freeze the same initialization convention, base and data order for matched arms. Train each new arm from scratch with 10M imitation tokens, 1M scheduled feedback and 2M end-to-end tokens. Remove the previous-token path input in every stage and evaluation for the no-history arms, including the validity embedding. Preserve dependencies on earlier predicted layer masks for the current token. With history use original observed strong-neuron representation, never inaccessible dense oracle observations at decode. Reset at document boundaries. Cached residuals and labels may only be shared if they match the intended training-stage semantics and actual prefix inputs.

Use d=2 with history and d=28 as parity controls. Confirm checkpoint, documents, positions, prompts, seed, neuron order, denominator, thresholds and score identity against the original harness. Full Qwen GSM8K controls are archived in analysis--teal-gsm8k-v1. Historical magnitude top-k results do not substitute for thresholded TEAL PPL. Re-score any missing or incompatible endpoint; no endpoint retraining.

## Joint calibration and evaluation

Fit one median absolute-magnitude cutoff per observed layer from reserved training windows for training, then fit validation-profile medians from up to eight fixed validation windows, with earlier layers masked. For a scalar shift s, add s to the planner’s base score thresholds and multiply the observed-layer cutoffs by exp(s). Initialize s=0; directionally bracket from 0.0625, doubling until crossing, then bisect. Text validation allows 20 trials and targets 0.05 percentage points absolute error. GSM8K starts from the frozen text operating point, using 16 trials and 0.5 percentage points. Preserve the nearest fit trial if tolerance is missed; label misses, never retune on test. Count all routed neurons at scored positions and report prefix, suffix and per-layer retention. The reference for question pairing is the same question, not a forced common generated continuation.

Text uses original 63 web/code/conversation documents, token-weighted loss and native exact sequential history. For GSM8K repeat task calibration on the original 64 train-fit questions, confirm once on the separate 64, report achieved retention; 45–55% confirmation band as in the authorized evaluation. Fit toward 50%, freeze and report actual test retention and discrepancies. Eight fixed demonstrations, dense prefill except the last prompt input, greedy generation, sparse first answer prediction onward, batch four, 512-token cap, official 1,319 questions, strict final-number scorer. Reuse no test data to tune cutoffs. Report the original endpoints at their recorded retention and label any imperfect match. Score the dense reference within each protocol.

For interpretation report a common target-layer diagnostic on text: performance of masks on layers 17–28 against activation-magnitude reference masks on matched tokens, including layer-specific retention and the overlap expected at that retention. Where the reference uses a dense trajectory, label it explicitly. Later d simultaneously supplies a deeper representation and delegates more layers to magnitude selection. Hidden states after attention are contextual even without an explicit previous path. These comparisons quantify the value of the explicit input in this system and the performance of the hybrid policy; they do not identify a unique depth at which neurons become necessary or establish literal copying.

## Budget

A40 at $0.59 per GPU-hour. Expected 50–88 GPU-hours, including calibration, endpoint checks and archival overhead. Combined hard cap USD 60, including incidental storage. Expected 18–32 hours elapsed if three A40s are available. One-time pilot and endpoint parity before fan-out. Check actual throughput and remaining spend before each wave. The proposed budget is independent of the math-adaptation allocation.

## Planned outputs

Two curves (history and no explicit history) ending at the same observed endpoint, and a table of realized retention, dense and sparse PPL, relative PPL change, strict GSM8K accuracy and paired intervals. Preserve per-document and per-question observations, threshold traces, checkpoints, training histories, complete run/cost/release records, ledger and collection navigation. Archive on the canonical research branch and publish approved result artifacts to the intended public destination after identifying it. GitHub currently lists SwiGLU-Path-Planning-Results as private and Neural-Transformers as public.
