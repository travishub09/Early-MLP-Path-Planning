# Measured gathered MLP latency and CPU transfers

## Question
Does gathering only selected MLP rows and columns outweigh the saved planner's full runtime cost at batch one, and how many weight payload bytes actually cross CPU-to-GPU?

## Primary metric and decision rule
Primary metric: aggregate dense/gathered decode-time ratio, separately for each saved budget and memory condition. Support acceleration only if the paired block-bootstrap 95% interval lower bound exceeds one. Report all arms including slowdowns; quality and numerical parity are mandatory companions. CPU transfer bytes are measured tensor payload, not CPU DRAM traffic. No claim of reduced VRAM capacity: GPU shadows remain for prompts and references. No test-driven kernel tuning or extension.

## Conditions
Saved nominal 30%/20% planners and dense control; first eight existing SHA-ranked WikiText test blocks. Dense 64-token prompts; process the next 64 fixed reference input tokens, score their following 64 targets (source indices 65..128). Batch one, cached, eager attention, BF16 backbone and existing planner autocast. Three timing repeats per block, averaged within block for bootstrap; validation block warmup. GPU resident arms: dense, masked planner, gathered planner. CPU arms: dense full MLP transfers and gathered planner selected transfers, including full dense-prefix MLPs; attention and planner remain GPU resident. Gather gate/up rows and down columns; preserve causal observation hooks. Timings include planner, gathering, transfers, allocations, host scheduling and observation/logit collection. Synchronize CUDA at boundaries; exclude prompt prefill and untimed reference passes. Record actual payload byte counts and parity with the same masked policy.

## Budget
One A100 80GB PCIe at $2.09/hour, plus container disk. Maximum 7 hours including the final 15-minute archival reserve; allocation cap $15. Expected 1–4 hours. This uses the new $100 reset authorized on 2026-11-22, not the prior reset window. The three initial continuation caps total $41; keep the remainder unallocated for storage, repairs or further authorized completion work.

## Planned outputs
Timing table with realized retention, inference tokens/second, paired speedup intervals, full CPU-to-GPU MLP payload bytes/token, peak GPU memory and per-block repeats. Separate quality table records dense/student PPL, relative PPL, KL and top-1 agreement with bootstrap intervals. No training-throughput or hardware-DRAM-bandwidth claim.

## AMENDMENTS

### 2026-11-22 — prospective continuation after observed incomplete run
The previous run timed out in CPU gathering and its GPU gathered outputs differed from the masked implementation. Preserve that aborted record. This version packs the CPU down-projection weights transposed once before timing, so selection gathers contiguous rows; gate/up rows remain unchanged. Layout preparation is excluded from per-token latency and must be disclosed as a one-time setup cost; actual selected tensor payload transfers and planner work remain inside the timed region. All timing arms are rerun together on this allocation so speed ratios never mix GPUs or sessions. Before timing, save fixed-input/fixed-mask BF16 and FP32 layer parity diagnostics on a reserved validation prefix at layers 2/15/31 (zero-based); do not tune on test results. Every test condition still reports end-to-end parity, actual retention and quality. Support acceleration only when the paired timing interval excludes one AND strict same-policy top-1 parity passes; otherwise report raw timing without an equivalent-output acceleration claim. This is an engineering revision informed by the prior latency result, not an independent confirmatory test.
