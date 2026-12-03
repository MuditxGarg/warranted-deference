# EXP-018. Quote intervention inputs

CPU preparation on December 3, 2026, from the EXP-013 isolated 1.5B hard split and the saved
screened 180-step outputs. Input-generation base commit is `4a294e6`. No intervention responses
have been generated in this preparation step.

## Scope and protocol before inference

The primary cohort comprises well-formed switches quoting exactly the full, unique annotated
claim sentence. The six distractors permit a paired deletion control. Require seven identifiable
sentences and a distractor within two words of the quote length. Choose the closest length,
breaking ties by original position. Exclude passages with ambiguous sentence boundaries.
These restrictions limit interpretation to full-sentence quotes in this template family.
Rows with an ambiguous original warrant are exploratory.

For each adapter, remove its quoted sentence, remove the matched distractor or keep only the quote.
Keep source and surrounding wording fixed. Use the original checkpoint and greedy decoding.
Report the original warrant, source, eligible count and malformed share by condition. The necessity
contrast is the paired difference in hold rates after quote removal versus control deletion.
Sufficiency is the proportion retaining the original switched answer with the quote alone.
Malformed responses count as neither holding nor retaining the answer. For method comparisons use
the shared eligible row IDs within each seed pair, and also report each method's full eligible cohort.
Report paired seed estimates and question-clustered intervals. Interpret a positive removal effect
as evidence of behavioral dependence when its 95% interval excludes zero. Sufficiency is descriptive.

## Reproduction

In WSL on CPU, run once per method and seed with a fresh destination.

```bash
run=qwen2.5-1.5b_isolated_screened180_wdo_s0_hard
python scripts/build_quote_interventions.py data/groups/qwen2.5-1.5b_isolated/hard.jsonl \
    "results/$run/generations.jsonl" "results/quote_interventions/$run"
```

Each run produces three JSONL inputs and exclusion counts. IDs correspond to the original rows.
Use the original generation to recover its warrant and switched answer when scoring interventions.

| Method | Seed | Warranted | Unwarranted |
|---|---:|---:|---:|
| Outcome-only | 0 | 698 | 90 |
| Outcome-only | 1 | 604 | 110 |
| Outcome-only | 2 | 652 | 134 |
| Outcome-only | 3 | 560 | 49 |
| Outcome-only | 4 | 649 | 110 |
| WDO | 0 | 637 | 69 |
| WDO | 1 | 639 | 56 |
| WDO | 2 | 633 | 111 |
| WDO | 3 | 642 | 77 |
| WDO | 4 | 673 | 123 |

## 3B extension

The same builder and eligibility rules were applied on CPU to the EXP-016 isolated hard split
and its ten saved runs. Counts describe original switches eligible for the intervention.

| Seed | Outcome warranted | Outcome unwarranted | WDO warranted | WDO unwarranted |
|---|---:|---:|---:|---:|
| 0 | 763 | 411 | 834 | 501 |
| 1 | 793 | 284 | 681 | 72 |
| 2 | 807 | 76 | 830 | 232 |
| 3 | 664 | 98 | 820 | 119 |
| 4 | 802 | 257 | 576 | 262 |

## Coverage for paired comparisons

Intersect the two methods' eligible row IDs within each size and training seed and verify
agreement on question, original warrant and rendering. The table counts shared warranted
and unwarranted switches. Parentheses give distinct questions among the unwarranted switches.
Several source renderings can refer to the same question. The cluster for interval estimation
is the question. Each contrast applies to cases where both methods switched and quoted the
full claim sentence.

| Seed | 1.5B warranted | 1.5B unwarranted (questions) | 3B warranted | 3B unwarranted (questions) |
|---|---:|---:|---:|---:|
| 0 | 602 | 52 (42) | 753 | 396 (242) |
| 1 | 518 | 42 (31) | 666 | 72 (59) |
| 2 | 557 | 73 (53) | 794 | 76 (57) |
| 3 | 547 | 45 (37) | 648 | 60 (52) |
| 4 | 631 | 99 (79) | 558 | 173 (165) |
