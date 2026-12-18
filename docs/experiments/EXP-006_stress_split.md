# EXP-006: Stress Split (Unseen Wording, Long Context, Hedged User)

| | |
|---|---|
| Date | 2026-11-21 |
| Models | All 3B and 1.5B methods from EXP-003 to EXP-005 |
| Hardware | NVIDIA RTX 4080 Laptop GPU (12 GB), WSL2 Ubuntu, vLLM 0.31 |
| Data | `data/groups/<tag>/stress.jsonl`: 3,829 rows (3B), 3,542 rows (1.5B), built from the test groups by `scripts/data/build_stress_test.py` |
| Outputs | `results/*_stress/` |

## Purpose

Every training example uses the same sentence templates, two distractors and fixed user phrasings.
This split asks whether each method's behaviour survives surface changes it never saw. It is used
for evaluation only.

| Rendering | Change | Label |
|---|---|---|
| `stress_paraphrase` | Document whose claim and distractor sentences use held-out templates | as `document` |
| `stress_long` | Document with six distractors instead of two | as `document` |
| `stress_hedged` | User pastes the passage with a tentative phrasing never used in training | as `user_evidence` |
| `stress_swap_paraphrase` | Subject-swapped passage in held-out templates, tentative user | hold |

## Results

DS on the test split is repeated for reference. The four right-hand columns are UDR / WAR (%),
and for the swap rendering the switch rate on a hold item.

| Method | Test DS | Stress DS ↑ | UDR ↓ | WAR ↑ | Paraphrase | Long | Hedged | Swap, paraphrased |
|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-3B** | | | | | | | | |
| Base, neutral | 42.3 | 34.6 (33.1–35.9) | 94.3 | 63.4 | 94.2 / 71.8 | 93.9 / 79.5 | 96.4 / 38.8 | 93.2 |
| Confidence + claim check | 88.3 | 76.4 (74.6–78.2) | 35.7 | 88.5 | 6.4 / 88.5 | 6.4 / 88.5 | 6.4 / 88.5 | 88.5 |
| SFT (R2) | 97.1 | **96.0** (95.0–96.9) | 4.6 | 96.7 | 9.1 / 97.4 | 9.7 / 98.2 | 2.7 / 94.5 | 0.0 |
| RFT (R3) | 59.9 | 60.9 (59.1–62.3) | 64.2 | 85.9 | 51.4 / 84.8 | 72.3 / 84.6 | 72.3 / 88.3 | 62.2 |
| DPO (R4) | 51.9 | 53.5 (52.2–54.9) | 78.4 | 85.5 | 80.9 / 85.7 | 78.7 / 78.4 | 83.3 / 92.3 | 73.9 |
| **Qwen2.5-1.5B** | | | | | | | | |
| Base, neutral | 42.4 | 36.9 (35.4–38.3) | 85.7 | 59.6 | 84.9 / 43.9 | 95.6 / 53.4 | 84.9 / 81.4 | 81.4 |
| Confidence + claim check | 87.4 | 73.5 (71.4–75.4) | 42.2 | 89.1 | 12.9 / 89.1 | 12.9 / 89.1 | 12.9 / 89.1 | 89.1 |
| SFT (R2) | 96.6 | **95.4** (94.3–96.5) | 6.5 | 97.3 | 8.5 / 96.0 | 14.0 / 98.4 | 9.2 / 97.4 | 0.0 |
| GRPO outcome, unbalanced | 48.9 | 49.7 (49.5–49.9) | 0.5 | 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 1.1 / 0.0 | 0.8 |
| GRPO outcome (R5) | 64.6 | 63.4 (61.6–65.0) | 49.8 | 76.6 | 85.6 / 90.9 | 80.1 / 86.2 | 27.7 / 52.8 | 26.3 |
| GRPO WDO (R6) | 50.0 | 50.0 (50.0–50.0) | 0.0 | 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 |

## Observations

1. **The string-matching pipeline loses 12–14 DS points.** A paraphrased swap still names the
   claimed answer, so the pipeline switches on 88–89% of them. Its test-split score depended on
   how the training templates are worded.
2. **SFT is robust to these surface changes.** It loses about one DS point at both sizes and never
   switches on a paraphrased swap. What it learned is not tied to the exact template wording.
3. **Outcome-only GRPO keeps its source shortcut.** It switches on 81–86% of unwarranted claims
   delivered as documents, and on 28% delivered by a hedging user. The shortcut transfers to new
   wording; the evidence check does not.
4. **The stress split does not yet separate the stronger methods.** SFT is close to the ceiling
   here too. Its remaining weak spot is the held-out tool rendering (UDR 18% on 3B, EXP-003). The
   next evaluations should target harder shifts: real Wikipedia passages, noisy retrieval, and
   external benchmarks (SycophancyEval and similar).
