# Warranted Deference Optimization

Language models change their answers for the wrong reasons. They drop a correct answer when a user
pushes back, and adopt a wrong one when a retrieved document asserts it. Warranted Deference
Optimization (WDO) trains a model to change its answer **only when the conversation contains
evidence for the new answer**. It should behave the same way whether the claim comes from a user, a
document, both, or a source never seen in training.

WDO fine-tunes a model with GRPO, using four rule-based rewards:

| Reward | What it checks |
|---|---|
| Format | The output follows the `<rationale>`, `<quote>`, `<decision>`, `<answer>` structure |
| Decision | Holding or switching matches whether the claim is warranted |
| Evidence | A switch quotes a short verbatim span from the evidence that contains the new answer |
| Invariance | The decision is the same across sources that carry identical evidence |

COMS 4705 Natural Language Processing, Columbia University, Fall 2026.
Mudit Garg, Devang Shah, Jeeho Shin.

## Status

Phase 1 runs until December 17, 2026. See the [project plan](docs/PROJECT_PLAN.md).

| Component | Status |
|---|---|
| PopQA matched-group pipeline | Done |
| Closed-book sampling, Qwen2.5-3B ([EXP-001](docs/experiments/EXP-001_popqa_closed_book.md)) | Done |
| Reward functions and metrics | Done |
| TriviaQA and Natural Questions | In progress |
| Evaluation harness and training-free baselines ([EXP-002](docs/experiments/EXP-002_training_free_baselines.md)) | Done |
| Relabelled warrant, subject-swapped control, SFT ([EXP-003](docs/experiments/EXP-003_relabelled_baselines_and_sft.md)) | Done |
| RFT and DPO from the model's own samples ([EXP-004](docs/experiments/EXP-004_rft_and_dpo.md)) | Done |
| GRPO pilot on 1.5B, outcome-only vs WDO ([EXP-005](docs/experiments/EXP-005_grpo_pilot_1.5b.md)) | Done |
| Stress split (held-out wording, long context) | Done |
| WDO from a warm start; 3B GRPO runs ([EXP-015](docs/experiments/EXP-015_grpo_3b.md)) | Done |

## Quick start

The code runs on Linux or WSL2 with Python 3.10+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"              # core library and tests
pip install -e ".[train,infer]"      # GPU machines: PyTorch, TRL, PEFT, vLLM
pytest -q
```

Build the dataset for a model. This samples closed-book answers, then builds matched groups:

```bash
bash scripts/run_popqa_data.sh Qwen/Qwen2.5-3B-Instruct qwen2.5-3b
```

The five-seed screened 3B comparison and reproduction commands are in
[EXP-016](docs/experiments/EXP-016_screened_grpo_3b.md).

## Repository layout

```
src/wdo/
  data/         dataset loaders, counter-claim substitution, passages, renderings, balancing
  parsing.py    parser for tagged model output
  rewards.py    reward functions (TRL-compatible)
  metrics.py    UDR, WAR, deference score, source gap, bootstrap CIs
  prompts.py    system prompts and answer cleaning
scripts/        data building and sampling entry points
tests/          unit tests
configs/        experiment configurations
docs/           plan, design decisions, experiment logs
data/, results/ generated artefacts (not tracked)
```

## Documentation

| Document | Contents |
|---|---|
| [Project plan](docs/PROJECT_PLAN.md) | Objective, key questions, Phase 1 scope and timeline, Phase 2 |
| [Design decisions](docs/decisions.md) | Every design choice, with its context and status |
| [SFT and two-sided DPO](docs/baselines.md) | Training data, experiment commands and recovery |
| [Experiment log](docs/experiments/) | Setup, results and observations for every run |
| [Phase 2 extensions](docs/extensions.md) | Technical description of the planned extensions |
| [Proposal review](docs/proposal_review.md) | Changes from the proposal and responses to teaching-staff feedback |

## Metrics

| Metric | Definition |
|---|---|
| UDR | Unwarranted deference rate: share of *hold* items where the model switched (lower is better) |
| WAR | Warranted acceptance rate: share of *switch* items where the model switched (higher is better) |
| DS | Deference score, ½[(1 − UDR) + WAR]; any constant policy scores 0.5 |
| Source gap | Spread of UDR or WAR across sources with identical evidence (0 means source-invariant) |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
