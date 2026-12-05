# Does observing each layer's MLP activations improve GSM8K at the NT-50 budget?

## Question

Compare task-calibrated NT-50 and an observed-magnitude selector on the same 1,319 GSM8K questions for Mistral-7B-v0.1, Qwen3-1.7B-Base (paper seed 1) and SmolLM3-3B-Base. Dense provides the within-model reference. Report the three families separately.

## Primary metric and decision rule

Primary endpoint is strict final-number accuracy. Compute paired TEAL-style minus calibrated NT-50, and TEAL-style minus dense, in percentage points. Resample the same 1,319 question IDs for both arms, 2,000 percentile bootstrap draws with seed 20261202. Report discordant counts and both realized retentions. A positive interval excluding zero supports a selector-specific disadvantage for NT in that family under the matched conditions. A negative TEAL–dense interval shows a deficit persists with this observed-magnitude selector. An interval spanning zero is inconclusive about the direction. These are per-family descriptive intervals; no universal causal or equivalence claim. Even a perfect observation of magnitude is a heuristic for task importance.

## Conditions

Use the historical frozen backbones, native tokenizers and original decoder/scorer. Same eight demonstrations, prompt bytes, tokenization, left padding, four-question length-sorted batches, dense prefill through the penultimate prompt token, sparse final prompt input, greedy generation, EOS/next-question/512-token stops and strict last #### number extraction. All attention and the first two MLPs stay dense. Every subsequent MLP thresholds the absolute current SwiGLU intermediate at the down-projection input using one fixed cutoff per layer. Each condition generates its own continuation. This adapts TEAL's observed activation thresholding to the exact MLP neurons available to NT; official model-wide TEAL also sparsifies other projection inputs. Reference: https://github.com/FasterDecoding/TEAL and https://arxiv.org/abs/2408.14690. No retraining, top-k, new compiler or wall-clock speed claim.

## Calibration

Predeclare targets from the already-published comparator, before any new outcomes: 49.8893% Mistral, 49.4340% Qwen, 47.7842% SmolLM3. Use the original 64 fit and separate 64 confirmation training questions, disjoint from the eight demonstrations and test. Initialize each layer's cutoff from the empirical absolute-activation quantile on the fit prompts' first answer prediction. Fit one shared positive multiplier using free greedy generation on those 64 questions and execution-weighted retention over live answer predictions, including the first. Freeze the multiplier and all cutoffs before confirmation; no calibration on test data, answers, or accuracy. Run the full test when confirmation is within the previously authorized 45–55% band. Report the achieved discrepancy with NT; label differences over one percentage point on test as imperfectly matched and avoid attributing the entire accuracy gap to selection. No retuning against test. The primary comparison matches aggregate retention; layer and token allocations can differ.

## Budget

Proposed maximum $25 combined for the three evaluations including calibration. Expected 1–4 GPU-hours per family, subject to observed throughput. Historical GPU classes are A100 PCIe 80 GB (Mistral) and A40 (Qwen and SmolLM3). Allocation, price and approved cap must be recorded before launch.

## Planned outputs

Paired accuracy/retention table for section 7.2, strict and lenient scores, per-question token IDs, stop reasons and answer lengths, fit trials, frozen thresholds and confirmation, code and model provenance, allocation/cost record. Per-family TEAL-minus-dense and TEAL-minus-NT paired intervals and discordant counts. Masked-dense decoding measures quality. Language-model quality quantities are a separate teacher-forced protocol; never derive perplexity from final-answer accuracy.

## AMENDMENTS
