# Qwen and SmolLM3 budget-trained NT-30 and NT-20 checkpoints

## Question

How does held-out perplexity change at 30% and 20% routed-neuron training targets relative to each seed’s existing NT-50, NT-40 and dense references?

## Primary metric and decision rule

For every completed branch, evaluate the final 2M-token planner once on its original held-out protocol after validation-only calibration. Report token-weighted perplexity and relative increase versus its own dense reference alongside actual held-out retention, even if retention drifts. Use no test-based stopping or retuning.

## Conditions

Train the original upfront autoregressive planner on the frozen backbone. Use Qwen3-1.7B seeds 20261113 and 20261123 and SmolLM3-3B-Base seed 20261113. Each seed has two independent end-to-end branches from its own verified 1M-token scheduled-sampling checkpoint, targeting 0.30 and 0.20 in the dual budget throughout each branch. Use the parent recipe’s data, optimizer initialization, original neuron ordering, gate schedule, training duration, validation procedure and native sequential evaluation protocol. Record source revisions and seed-specific data selections before launch. Compare only within each model and seed on matching held-out inputs. No new Mistral branches.

## Budget

Estimate 8.2 GPU-hours of training on an A40 at USD 0.59/hour, approximately USD 4.85. Reserve USD 7–10 of incremental GPU time for training plus calibration, held-out evaluation and archival, within the existing USD 135 combined cap. Budget ceiling for these six branches is USD 12 GPU time. Distinguish incremental use of an existing allocation from posted charges. Verify remaining time on the allocation before dispatch.

## Planned outputs

Archive each checkpoint and its identity, source parent SHA256, actual training target, command, data hashes, loss history, validation trials, selected offsets, per-document results, paired document-bootstrap intervals and costs. Plot PPL versus realized retention separately for each model and identify both Qwen seeds. Downstream reasoning is separate from the cost and outputs of this experiment.
