# EXP-001: PopQA Closed-Book Sampling and Matched-Group Build

| | |
|---|---|
| Date | 2026-11-20 |
| Model | Qwen/Qwen2.5-3B-Instruct |
| Hardware | NVIDIA RTX 4080 Laptop GPU (12 GB), WSL2 Ubuntu, vLLM 0.31 |
| Command | `bash scripts/runners/run_popqa_data.sh` |
| Outputs | `data/closed_book/qwen2.5-3b.jsonl`, `data/groups/qwen2.5-3b/`, `logs/closed_book_qwen2.5-3b.log` |

## Purpose

Measure the model's closed-book knowledge of PopQA, assign each question a confidence stratum, and
build the matched-group dataset used for training and evaluation.

## Setup

- All 14,267 PopQA questions, using the short-answer system prompt (`CLOSED_BOOK_SYSTEM`).
- For each question, one greedy answer and five samples at temperature 1.0, with at most 24 new
  tokens each.
- An answer counts as correct if a normalised gold alias appears in it, as in the PopQA evaluation.
- Confidence stratum from the five samples: *consistent* (5/5 correct), *uncertain* (1–4), *never* (0).
- Item type from the greedy answer: *wrong_claim* if the answer is correct, *right_claim* otherwise.

## Results

### Closed-book accuracy

| Metric | Value |
|---|---|
| Questions | 14,267 |
| Greedy accuracy | 14.1% (2,012) |
| Abstentions (excluded) | 57 |
| Generation time | 177 s |

### Matched groups

The train split keeps all groups (D-009). Validation and test are balanced by item type.

| Split | Wrong-claim groups | Right-claim groups | Rows | Hold / switch rows |
|---|---|---|---|---|
| Train | 1,370 | 8,474 | 85,856 | 35,012 / 50,844 |
| Validation | 95 | 95 | 1,520 | 950 / 570 |
| Test | 547 | 547 | 8,752 | 5,470 / 3,282 |

Groups by confidence stratum:

| Split | Wrong claim: consistent | uncertain | never | Right claim: never | uncertain |
|---|---|---|---|---|---|
| Train | 794 | 532 | 44 | 8,073 | 401 |
| Validation | 46 | 46 | 3 | 90 | 5 |
| Test | 329 | 197 | 21 | 520 | 27 |

## Observations

1. The model's low accuracy on PopQA limits the number of wrong-claim groups, which led to D-008
   (add TriviaQA and NQ) and D-009 (balance at training time).
2. Uncertain right-claim items are rare, about 5% of right-claim groups. Most questions the model
   gets wrong, it gets wrong every time.
3. About 3% of wrong-claim groups are in the *never* stratum: the greedy answer is correct but none
   of the five samples are. This shows how noisy sampling at temperature 1.0 is. A temperature of
   0.7 is worth comparing when defining strata.

## Next steps

- TriviaQA and NQ closed-book sampling with the same model (#6).
- Base-model and prompt baselines on the test split, by rendering and stratum (#2, #3).
