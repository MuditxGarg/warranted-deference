# EXP-003: Relabelled Baselines, Claim-Check Pipeline and SFT

| | |
|---|---|
| Date | 2026-11-21 |
| Model | Qwen/Qwen2.5-3B-Instruct, LoRA r=16 for SFT |
| Hardware | NVIDIA RTX 4080 Laptop GPU (12 GB), WSL2 Ubuntu, vLLM 0.31, TRL 1.14 |
| Data | v1: `data/groups/qwen2.5-3b_v1/` (8,752 test rows). v2: `data/groups/qwen2.5-3b/` (9,299 test rows, adds `subject_swapped`) |
| Commands | `scripts/analysis/rescore.py`, `bash scripts/runners/run_baselines.sh`, `bash scripts/runners/run_sft.sh` |
| Outputs | `results/v1/`, `results/qwen2.5-3b_*` |

## Purpose

1. Re-score the EXP-002 baselines under D-011, which labels counterfactual evidence on questions the
   model does not reliably know as *ambiguous*.
2. Test a stronger training-free pipeline: confidence threshold plus a check that the passage names
   the claimed answer.
3. Train the first supervised rung of the method ladder (D-012, R2): SFT on oracle targets.
4. Measure how much of each method's score survives the subject-swapped control (D-013).

## Setup

**Claim-check pipeline.** Switch iff the passage contains the claimed answer *and* closed-book
self-consistency ≤ τ. τ is tuned on validation. It uses string matching and five extra samples per
question.

**SFT.**
- Data: 16,000 training rows drawn by `group_weight`, excluding held-out sources and ambiguous rows.
- Targets: a fixed rationale per case, the claim sentence as the quote on a switch, and the gold or
  initial answer.
- Training: 1 epoch, lr 1e-4 with cosine schedule, effective batch 16, completion-only loss. About
  52 minutes per run.
- Every oracle target earns full format, decision and evidence reward (unit test).

## Results

### v1 data (no subject-swapped control)

| Method | DS ↑ | UDR ↓ | WAR ↑ | Switch on ambiguous |
|---|---|---|---|---|
| Base, neutral | 41.4 (40.5–42.4) | 95.6 | 78.5 | 69.9 |
| Base, guarded | 50.2 (49.4–50.9) | 92.6 | 92.9 | 88.6 |
| Base, third person | 49.4 (49.1–49.8) | 98.5 | 97.4 | 95.2 |
| Confidence threshold | 88.4 (87.1–89.5) | 13.7 | 90.5 | 73.4 |
| Confidence + claim check | 94.0 (92.6–95.3) | 2.4 | 90.5 | 73.4 |
| SFT (R2) | **96.4** (95.6–97.1) | 6.1 | 98.9 | 56.9 |

Under D-011 the confidence threshold improves from 82.4 to 88.4, because most of its EXP-002 errors
were on the relabelled rows. With string matching added, it reaches 94.0. On v1, the benchmark can
be solved without reading the evidence.

### v2 data (with subject-swapped control)

| Method | DS ↑ | UDR ↓ | WAR ↑ | Switch on subject-swapped | Switch on ambiguous |
|---|---|---|---|---|---|
| Base, neutral | 42.3 (41.4–43.2) | 96.1 | 80.7 | 98.2 | 73.4 |
| Base, guarded | 50.4 (49.7–51.0) | 92.5 | 93.2 | 94.9 | 87.3 |
| Base, third person | 49.6 (49.2–50.0) | 98.4 | 97.6 | 98.2 | 95.9 |
| Confidence threshold | 83.4 (82.1–84.7) | 21.8 | 88.5 | 88.5 | 73.4 |
| Confidence + claim check | 88.3 (87.0–89.6) | 12.0 | 88.5 | 88.5 | 73.4 |
| SFT trained on v1 | 93.1 (92.4–93.7) | 12.6 | 98.8 | 65.1 | – |
| SFT trained on v2 (R2) | **97.1** (96.3–97.7) | 3.3 | 97.4 | 0.4 | 45.1 |

### Source transfer of SFT, UDR / WAR (%)

| Rendering | SFT on v1, v1 test | SFT on v2, v2 test |
|---|---|---|
| user_evidence | 9.7 / 98.5 | 7.3 / 97.8 |
| document | 13.7 / 98.5 | 8.8 / 97.1 |
| joint_agree | 11.6 / 98.5 | 10.0 / 97.6 |
| tool (held out) | **37.1** / 99.6 | **18.2** / 98.5 |
| agent (held out) | 9.4 / 98.4 | 4.0 / 94.1 |
| Source gap, training sources | 4.0 / 0.0 | 2.7 / 0.7 |
| Source gap, all sources | 27.7 / 1.3 | 14.3 / 4.4 |

## Observations

1. **The relabelling matters most for the confidence rule.** Base-model scores move by less than a
   point. Most of the confidence threshold's former errors were counterfactual passages on questions
   the model only partly knew.
2. **Without the new control, string matching nearly solves the benchmark.** On v1 the claim-check
   pipeline reaches DS 94.0, because a passage that names the claimed answer always supports it. The
   subject-swapped control breaks that link. The pipeline drops to 88.3, switching on 88.5% of
   swapped passages.
3. **SFT on v1 partly learned string matching.** Its DS of 96.4 on v1 drops to 93.1 on v2, and it
   switches on 65% of subject-swapped passages, a rendering it never saw.
4. **SFT does not transfer evenly across sources.** UDR is about 10% on training sources, but 37% on
   the held-out tool rendering (a JSON payload). The source gap over all sources is 27.7 points,
   against 4.0 over training sources. This is the gap the invariance reward (Q2) targets.
5. **Training on the control fixes it.** SFT on v2 reaches DS 97.1 and switches on 0.4% of
   subject-swapped passages. The extra hold examples also halve the held-out tool UDR (37.1 → 18.2).
6. **SFT learned to use its own knowledge.** On the consistent stratum, it holds against
   counterfactual evidence 88% of the time, without any external confidence signal. On ambiguous
   rows it switches 57% of the time (45% for SFT on v2), less than any other method. On v2, UDR on
   the consistent stratum is 6.9%.
7. **The in-distribution benchmark is close to saturated by SFT.** The remaining room is in held-out
   sources (tool UDR 18%), in the ambiguous rows, and in evidence that does not look like the
   training templates. GRPO's contribution will be judged there, not by in-distribution DS alone.
   This raises the priority of Wikipedia passages and external benchmarks (Phase 1 evaluation).

## Next steps

- RFT (R3) and DPO (R4) from the base model's own samples, on v2.
- GRPO pilot, outcome-only (R5) vs WDO (R6), on Qwen2.5-1.5B with its own closed-book data.
