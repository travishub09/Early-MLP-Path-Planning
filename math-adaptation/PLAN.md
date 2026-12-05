# Does math adaptation improve upfront GSM8K selection at the same budget?

## Question
Do original Qwen3-1.7B-Base and SmolLM3-3B-Base NT-50 planners improve more after an equal amount of math or general-text continuation training? The frozen backbone, early selector, initializer and loss are shared within each family.

## Primary metric and decision rule
Strict GSM8K accuracy difference in points, adapted math minus adapted general, on all 1,319 original test questions. Report paired question percentile bootstrap (2,000 draws, seed 20261202), each achieved retention, discordant counts, and comparisons to original task-calibrated NT-50, dense and observed-magnitude. A positive lower endpoint supports an advantage for the math regimen in that family, single seed. Label results imperfectly matched if realized retention differs by more than one percentage point. Perform the prespecified full budget, no test selection. Secondary outcome is general-text perplexity change on the original 63 reused documents and domain breakdown at general-text validation-calibrated 50% retention.

## Conditions
Two arms from identical published seed-1 NT-50 weights per family, frozen backbone and dense attention/first two MLPs. Adapt only the planner with original two-pass previous-token conditioning, original end-to-end cosine, full-vocabulary teacher KL and dual budget on routed neurons. Use existing shipped offsets for training; reset AdamW, dual and RNG identically. Use original learning rate and warmup/cosine, temperatures and switch to straight-through hard gates for the final 20%. Train on 6,000 variable-length questions with answers, up to 512 native tokens, one pass. Compare against equal-length sequences from the original general quality corpus with identical supervised position masks, padding, minibatch shapes, RNG seed, update count and warmup. Batch four independent records with right padding and causal attention. Loss terms use only positions predicting answer tokens, including the first. No padding or final unscored positions enter the loss. Sum nonpadding input tokens and supervised positions separately.

Pin GSM8K main revision 740312add88f781978c0658806c59bc2815b9866. Select unique train questions in seeded order; exclude all 1,319 test hashes, eight demonstrations and the 64+64 historical fit/check questions. Reserve 512 further eligible questions as development only. Keep the same training questions on both models. General-text controls use only train windows, exclude held-out documents and reserved threshold windows. Save identities, offsets and corpus reuse. Each control draws from the original quality pool, which may include material used to fit NT-50.

Recalibrate each trained checkpoint independently on 64 generated-answer fit questions, then freeze and confirm on 64 separate questions before the original 8-shot, cached, strict full GSM8K test, max 512 new tokens, sorted four-question batches. Seek realized 49.4340% Qwen and 47.7842% SmolLM3. Fit one common additive shift with a 0.5 percentage point fit tolerance. Up to 12 trials; if necessary freeze the closest fit trial. Accept confirmation inside 45–55%; report all discrepancies. Reuse saved dense, NT-50 and TEAL outcomes joined by ID and hash. General-text PPL uses original validation-only calibration and exact sequential decoding; report actual retention there separately.

## Budget
Single A40 at an expected $0.59/hour or two A40s with the same cumulative GPU-hour limit. Expected 12–20 aggregate GPU-hours. Combined $15 cap including setup/archival. Use network storage for results; mirror large checkpoints before releasing compute.

## Planned outputs
Four final checkpoints with SHA256, per-step training histories, raw calibration trials, question-level test outputs and paired CIs, per-document general-text perplexity, KL, agreement and retention, cost and release records, a two-model paired table. Validation and confirmation are distinct from test.

## AMENDMENTS

2026-12-04 UTC, before compute: use batches of up to four records and at most 640 padded token positions to fit a 48 GB A40, identically in both arms. Shuffle deterministic length buckets. A final fixed checkpoint is evaluated; the 512 reserved development records are unused for selection. Training uses short question/solution contexts; original eight-shot prompts are restored for evaluation.
