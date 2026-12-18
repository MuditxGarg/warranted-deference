# Project overview

## Objective

Test whether Warranted Deference Optimization (WDO), a GRPO reward combining task correctness,
evidence quoting and source consistency, improves evidence-sensitive answer revision over
outcome-only GRPO and supervised baselines.

## Completed study

| Comparison | Implementation / guide | Evidence |
|---|---|---|
| Matched PopQA groups and evidence controls | `src/wdo/data/`; `scripts/data/` | [Experiment index](experiments/README.md) |
| Prompting, SFT, RFT and DPO baselines | [Baselines](baselines.md) | EXP-002–004, EXP-014 |
| GRPO, screening and rescreening | `src/wdo/train/`; `scripts/runners/` | EXP-005–016 |
| Reward design, external formats and additional model families | `src/wdo/rewards.py`; `scripts/analysis/` | EXP-018–033 |
| Controlled eight-seed reward comparison | `scripts/analysis/score_d040.py` | [EXP-034](experiments/EXP-034_seed_study.md) |
| Entropy, reward ties and reward-term variability | `scripts/analysis/analyze_training.py` | [EXP-035](experiments/EXP-035_training_dynamics.md) |
| Contrast sampling and eight-seed extension | [Contrast guide](evidence_contrasts.md) | [EXP-036-1](experiments/EXP-036-1_evidence_contrasts.md) |
| Format-only supervision and quote-penalty follow-ups | [Warm-start guide](format_start.md) | EXP-037–039 |
| Contrast reward ablations and independent replication | [Contrast guide](evidence_contrasts.md) | EXP-040–042 |
| Plain-QA capability retention | [Capability guide](capability.md) | EXP-030, EXP-032 |

Training uses LoRA adapters and GRPO updates, with frozen inputs and matched within-study
controls. Qwen2.5-1.5B, Qwen2.5-3B and SmolLM2 results have separate protocols; model families,
GPU types and primary metrics are identified in each experiment record.

## Findings

The eight-seed SmolLM2 study does not confirm a WDO advantage over outcome-only on hard AUROC.
Contrast sampling improves mean hard paired-answer success in the 3B H100 study under both
rewards, although the all-positive-seed criterion fails. The selected no-evidence advantage
on H100 is not confirmed on fresh A100 seeds. Format-only SFT restores initial entropy but
full WDO subsequently collapses to holding. Training diagnostics distinguish solved reward
ties from failed groups and quantify the variability of individual reward terms.

## Reproduction and artifacts

Start with the root README, then the relevant method guide and experiment record. Run commands
from the repository root: build the inputs, train adapters, generate responses and score the outputs.
Each experiment records its configuration, hardware and artifact paths.

Decisions and predeclared criteria are recorded in [decisions.md](decisions.md). Future directions
include preserving useful grounded exploration and testing correctness-aware consistency targets;
these are proposals for subsequent research, not completed results.
