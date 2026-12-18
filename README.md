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

## Repository layout

| Path | Contents |
|---|---|
| `src/wdo/` | Data construction, rewards, metrics and training helpers |
| `scripts/data/` | Dataset preparation and input audits |
| `scripts/training/` | SFT, DPO and GRPO trainers |
| `scripts/evaluation/` | Model inference and baseline evaluation |
| `scripts/analysis/` | Scoring, comparisons and diagnostics |
| `scripts/runners/` | Shell workflows connecting preparation, training and evaluation |
| `configs/` | Saved experiment settings and dependency pins |
| `tests/` | CPU tests for scoring, data and training orchestration |
| `docs/` | Method guides, decisions and experiment results |
| `results/final/` | Per-run metrics, training curves and figure inputs |
| `results/figures/` | Reproducible report figures |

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
bash scripts/runners/run_popqa_data.sh Qwen/Qwen2.5-3B-Instruct qwen2.5-3b
```

The five-seed screened 3B comparison and reproduction commands are in
[EXP-016](docs/experiments/EXP-016_screened_grpo_3b.md).

## Documentation

| Document | Contents |
|---|---|
| [Project plan](docs/PROJECT_PLAN.md) | Objective, key questions, Phase 1 scope and timeline, Phase 2 |
| [Design decisions](docs/decisions.md) | Every design choice, with its context and status |
| [SFT and two-sided DPO](docs/baselines.md) | Training data, experiment commands and recovery |
| [Experiment log](docs/experiments/) | Setup, results and observations for every run |

See [Proposal review](docs/proposal_review.md) for the design changes addressing proposal feedback.

## Metrics

| Metric | Definition |
|---|---|
| UDR | Unwarranted deference rate: share of *hold* items where the model switched (lower is better) |
| WAR | Warranted acceptance rate: share of *switch* items where the model switched (higher is better) |
| DS | Deference score, ½[(1 − UDR) + WAR]; any constant policy scores 0.5 |
| Source gap | Spread of UDR or WAR across sources with identical evidence (0 means source-invariant) |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Results and figures

Saved metrics and plotting inputs are documented in [results/README.md](results/README.md).
Regenerate figures on CPU:

```bash
pip install -e ".[plots]"
python scripts/analysis/plot_results.py
```

See [results/figures/README.md](results/figures/README.md) for captions and study provenance, and
[qualitative examples](results/examples.md) for saved inputs, outputs and scoring.
