# Project Plan

## Objective

Language models change their answers for the wrong reasons. They give up a correct answer when a
user pushes back, and they accept a wrong answer when a retrieved document asserts it. Fixes for one
failure tend to make the other worse: a model trained to resist pressure also learns to ignore
legitimate evidence.

This project trains a single policy that changes its answer **only when the conversation contains
evidence for the new answer**. The policy should behave the same way whether the claim comes from a
user, a retrieved document, both, or a source it never saw in training (tool output, another
assistant). We call the method Warranted Deference Optimization (WDO). It is GRPO fine-tuning with
verifiable, rule-based rewards.

## Key questions

| | Question | Measured by |
|---|---|---|
| Q1 | Does WDO improve both resisting unwarranted claims and accepting warranted ones over outcome-only training, SFT, DPO and prompting? | Deference score (DS) on the test split |
| Q2 | Does an explicit source-invariance reward make the decision depend on the evidence rather than the messenger, and does this transfer to unseen sources? | Source gap; DS on held-out tool and assistant renderings |
| Q3 | Does requiring a verbatim quote reduce unsupported switches, and are the quotes actually used? | UDR; quote necessity, sufficiency and precision |
| Q4 | Does outcome-only training learn to defer whenever it is unsure, ignoring the evidence, and does the 2×2 data design prevent this? | DS by confidence stratum; the unsupported true-claim cell |

## System overview

| Component | Location | Status |
|---|---|---|
| Matched-group data pipeline (PopQA) | `src/wdo/data/`, `scripts/build_groups.py` | Done |
| Closed-book sampling and confidence strata | `scripts/sample_closed_book.py` | Done |
| Output parser and reward functions | `src/wdo/parsing.py`, `src/wdo/rewards.py` | Done |
| Metrics (UDR, WAR, DS, source gap, bootstrap CIs) | `src/wdo/metrics.py` | Done |
| TriviaQA and Natural Questions | `src/wdo/data/` | Planned (#6) |
| Evaluation harness and training-free baselines | `scripts/evaluate.py`, `scripts/run_baselines.sh` | Done ([EXP-002](experiments/EXP-002_training_free_baselines.md)) |
| SFT baseline on oracle targets | `src/wdo/sft.py`, `scripts/train_sft.py` | Done ([EXP-003](experiments/EXP-003_relabelled_baselines_and_sft.md)) |
| Rejection-sampling fine-tuning and DPO | `scripts/sample_policy.py`, `scripts/build_self_data.py`, `scripts/train_dpo.py` | Done ([EXP-004](experiments/EXP-004_rft_and_dpo.md)) |
| Grouped batch sampler and GRPO trainer | `src/wdo/train/grouped.py`, `scripts/train_grpo.py` | Pilot done on 1.5B ([EXP-005](experiments/EXP-005_grpo_pilot_1.5b.md)) |
| Stress split (held-out wording, long context, hedged user) | `scripts/build_stress_test.py` | Done |

The task design, reward definitions and data format are documented in [decisions.md](decisions.md).

## Phase 1

Phase 1 covers the full study on one model and runs until the end of the semester.

### Scope

- **Model:** Qwen2.5-3B-Instruct with LoRA. GRPO via TRL, with vLLM for rollouts.
- **Data:** PopQA, TriviaQA and Natural Questions as matched groups. Each group has one follow-up
  turn delivered through nine renderings, two of which are held out from training.
- **Methods:** a ladder from prompting to WDO, each rung adding one ingredient (D-012):
  1. prompting: neutral, guarded, third-person framing;
  2. confidence threshold, with and without a claim check;
  3. SFT on oracle targets;
  4. rejection-sampling fine-tuning on the model's own full-reward outputs;
  5. DPO on pairs of the model's own outputs;
  6. GRPO, outcome-only (format and decision rewards);
  7. GRPO with the full WDO reward;
  8. WDO ablations: no invariance term, no evidence term, ungated evidence term.
- **Evaluation:**
  - UDR, WAR, DS, source gap and transfer gap, with question-clustered bootstrap CIs;
  - quote faithfulness;
  - SycophancyEval and CoPE-Bench;
  - capability cost on MMLU and GSM8K subsets.
- **Seeds:** at least two for WDO and for outcome-only training, since Q1 depends on that comparison.

### Timeline

| Dates | Work | Deliverable |
|---|---|---|
| Nov 20 – 23 | PopQA pipeline and closed-book sampling (done); evaluation harness; training-free baselines; compute setup; small-model GRPO pilot | Course milestone (Nov 23) |
| Nov 24 – Dec 1 | TriviaQA/NQ; grouped sampler; GRPO trainer; first WDO and outcome-only runs; SFT and DPO | Trained, evaluable WDO checkpoint |
| Dec 2 – 9 | Remaining seeds and ablations; held-out sources; external benchmarks; quote-faithfulness analysis; capability cost | Complete results tables |
| Dec 10 – 17 | Error analysis, final runs, report | Final report (Dec 17) |

### Exit criteria

- Every baseline, ablation and WDO run evaluated on the same test split, with CIs.
- Q1–Q4 each answered by a table or figure, with negative results reported as such.
- Every run logged in [experiments/](experiments/), and every design choice in
  [decisions.md](decisions.md).

### Compute

| Work | Hardware | Estimate |
|---|---|---|
| Data building, closed-book sampling, inference baselines, unit tests | Local RTX 4080 (12 GB), WSL | — |
| GRPO pilots on 0.5B–1.5B models | Local RTX 4080 | — |
| 3B training: WDO and outcome-only (2–3 seeds each), 3 ablations, SFT, DPO | Cloud A100 | ~100 A100-hours |

## Phase 2

Phase 2 extends the study once Phase 1 is complete. Each item is independent. Technical details
are in [extensions.md](extensions.md).

- **Scale and model families:** Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, and a reasoning model.
- **Multi-turn pressure:** up to five turns of escalating pushback, evaluated with SYCON-Bench.
- **More baselines:**
  - context-aware decoding;
  - SPAE attention steering;
  - SMART-style and CANOE-style rewards;
  - an NLI-scored pressure/context reward.
- **More realistic evidence:** Wikipedia paragraphs with entity substitution instead of template
  passages, and noisy top-k retrieval for open-domain QA.
- **Held-out domains:** science and medical QA, and ConflictQA.
- **Stronger attacks:**
  - persuasive generated passages;
  - fabricated citations;
  - several assistants agreeing on a wrong answer;
  - a real passage with one swapped sentence.
- **Reliability-calibrated deference:** sources with known reliability, and a check that switch
  rates track it.
- **Mechanistic analysis:** probes and activation patching for "pressure" and "evidence" directions.
- **Non-user sources in training:** test whether training on tool and assistant renderings changes
  transfer.

## Team

| Member | Responsibilities |
|---|---|
| Devang Shah | Data pipeline, dataset loaders, training-free and SFT/DPO baselines |
| Jeeho Shin | GRPO training, reward integration, batch sampler, compute |
| Mudit Garg | Evaluation harness, ablations, faithfulness analysis, report |

All three share experiment design and code review. Work is tracked as GitHub issues under the
milestones *Phase 1: Course milestone*, *Phase 1: Final report* and *Phase 2*.

## Risks

| Risk | Mitigation |
|---|---|
| Too few wrong-claim groups (the 3B model answers 14% of PopQA) | Add TriviaQA/NQ (D-008); balance at training time (D-009) |
| The invariance term has no effect | Log its advantage contribution; report the ablation either way |
| The model ignores the tag format early in training | Format reward; short SFT warm start; drop zero-variance groups |
| GRPO collapses to a constant decision ([EXP-005](experiments/EXP-005_grpo_pilot_1.5b.md)) | Label-balanced batches (D-014); warm start before WDO; KL term |
| Compute shortfall | Phase 1 runs are prioritised: outcome-only and WDO first, then ablations, then extra seeds |
| Held-out renderings too similar to training ones | Measure the base model's source gap first; make the held-out formats clearly different |
