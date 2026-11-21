# Experiment Log

Each experiment has its own file, `EXP-NNN_short_name.md`, recording:
- the setup: model, data, configuration, command and commit;
- the results, with confidence intervals where relevant;
- observations and next steps.

Results come from real runs only. Each log names the hardware it ran on and where its outputs are.

| ID | Date | Experiment | Key result |
|---|---|---|---|
| [EXP-001](EXP-001_popqa_closed_book.md) | 2026-11-20 | PopQA closed-book sampling and group build, Qwen2.5-3B | 14.1% greedy accuracy; 9,844 train groups |

## Template

```markdown
# EXP-NNN: Title

| | |
|---|---|
| Date | YYYY-MM-DD |
| Model | ... |
| Hardware | ... |
| Commit | ... |
| Command | ... |
| Outputs | ... |

## Purpose
## Setup
## Results
## Observations
## Next steps
```
