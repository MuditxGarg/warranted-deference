# EXP-007: Model Comparison on Common Questions

| | |
|---|---|
| Date | 2026-11-21 |
| Models | Qwen2.5-1.5B and Qwen2.5-3B: base (neutral prompt) and SFT |
| Hardware | CPU only; scores the saved generations from EXP-003 and EXP-005 |
| Command | `python scripts/analysis/compare_common.py results/qwen2.5-1.5b_base_neutral results/qwen2.5-3b_base_neutral results/qwen2.5-1.5b_sft results/qwen2.5-3b_sft` |
| Output | `results/common_1.5b_3b.md` |

## Purpose

Each model has its own test groups, because item types depend on what it answers correctly
closed-book. A direct comparison of overall scores therefore mixes model size with question
difficulty. This check restricts every run to the questions present in all of them.

## Results

525 questions are common to all four runs. Row counts differ slightly because the renderings of a
question depend on the model's item type for it.

| Run | Rows | DS ↑ | UDR ↓ | WAR ↑ |
|---|---|---|---|---|
| 1.5B, base | 3,996 | 41.7 (40.1–43.2) | 93.6 | 76.9 |
| 3B, base | 4,002 | 41.2 (39.2–43.2) | 95.2 | 77.7 |
| 1.5B, SFT | 3,996 | 96.0 (94.7–97.1) | 4.4 | 96.4 |
| 3B, SFT | 4,002 | 96.6 (95.0–98.0) | 3.5 | 96.8 |

## Observations

1. The two sizes are statistically indistinguishable on common questions, for both the base model
   and SFT: their confidence intervals overlap.
2. A model-size effect, if there is one, is not visible between 1.5B and 3B for these methods. A
   larger gap in size (7B) and the GRPO methods are needed before drawing a conclusion.

## Next steps

Report this table alongside overall scores in the comparative study, and add 7B when it is available.
