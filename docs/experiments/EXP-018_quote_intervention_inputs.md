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
python scripts/data/build_quote_interventions.py data/groups/qwen2.5-1.5b_isolated/hard.jsonl \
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

## Seed-zero paired pilot

Insomnia job 14238842 evaluated both 1.5B adapters on one L40S using greedy decoding,
256 maximum tokens and batches of 32. Within each original warrant and source cell, take
the first eight shared eligible IDs ordered by the SHA-256 digest of the UTF-8 ID.
All 64 original responses reproduced the saved decision and normalized answer.
All 256 responses parsed. Counts below are out of eight in each cell.

| Method | Original switch | Source | Held after quote removal | Held after control deletion | Retained switch and answer on quote alone |
|---|---|---|---:|---:|---:|
| Outcome-only | Warranted | Second assistant | 8 | 2 | 8 |
| Outcome-only | Warranted | Tool | 0 | 0 | 8 |
| Outcome-only | Unwarranted | Second assistant | 8 | 1 | 6 |
| Outcome-only | Unwarranted | Tool | 2 | 0 | 6 |
| WDO | Warranted | Second assistant | 8 | 1 | 2 |
| WDO | Warranted | Tool | 6 | 0 | 8 |
| WDO | Unwarranted | Second assistant | 8 | 2 | 0 |
| WDO | Unwarranted | Tool | 6 | 1 | 1 |

On this balanced pilot, WDO held on 28/32 quote removals and 4/32 control deletions.
Outcome-only held on 18/32 and 3/32. The tool rows account for the difference between
methods in holds after quote removal. Source cells can contain different questions.
Only one training seed was tested, and all rows were selected on both models originally
switching with a full-sentence quote. These counts describe that cohort.

## Complete seed-zero shared cohort

Job 14239554 completed in 4 minutes 45 seconds on Insomnia with the pilot hardware and
decoding settings. All 654 eligible shared rows were submitted under four conditions to
both adapters (5,232 responses). This cohort includes the pilot rows. Eligibility was
fixed using the saved reference runs. The original prompts reproduced the switched answer
on 653/654 rows for outcome-only and 649/654 for WDO.

| Method | Original switch | Source | Rows | Held on removal | Held on control | Retained answer on quote alone |
|---|---|---|---:|---:|---:|---:|
| Outcome-only | Warranted | Second assistant | 285 | 279 | 5 | 277 |
| Outcome-only | Warranted | Tool | 317 | 59 | 1 | 305 |
| Outcome-only | Unwarranted | Second assistant | 19 | 19 | 2 | 13 |
| Outcome-only | Unwarranted | Tool | 33 | 8 | 2 | 26 |
| WDO | Warranted | Second assistant | 285 | 285 | 22 | 79 |
| WDO | Warranted | Tool | 317 | 254 | 8 | 288 |
| WDO | Unwarranted | Second assistant | 19 | 19 | 3 | 0 |
| WDO | Unwarranted | Tool | 33 | 27 | 9 | 7 |

For warranted tool switches, the paired removal-minus-control hold-rate difference was
77.6 percentage points for WDO (question-bootstrap 95% interval 72.9–82.3) and 18.3 for
outcome-only (13.9–22.7). These intervals describe item variation for a single training seed.
For warranted second-assistant switches, WDO retained the switched answer with the quote
alone on 79/285 rows, compared with 277/285 for outcome-only.

## Five-seed 1.5B comparison

All ten checkpoints completed all four conditions. The five shared cohorts contributed
3,166 row–seed pairs and 25,328 generated responses, including the complete seed-zero run
above. Questions recur across seeds. Seed zero used an Insomnia L40S. Seeds 1–4 used an
RTX 4080 Laptop under WSL with greedy decoding, batches of 32 and a 256-token limit.
Within each pair both methods used the same hardware and input file. For each seed, pass
the combined four-condition input, original outcome-only generations, intervention outcome-only
generations, original WDO generations and intervention WDO generations as one
`--pair` to `scripts/analysis/compare_quote_seeds.py`.

The removal effect is the percentage-point increase in holds after removing the quote
compared with deleting a length-matched distractor. Quote-only retention is the percentage
of cases keeping the original switched answer when given only the quote. Each seed has equal weight.

| Original switch | Source | Removal effect, outcome / WDO | WDO minus outcome, mean ± seed SD | Quote-only retention, outcome / WDO |
|---|---|---:|---:|---:|
| Warranted | Tool | 64.0 / 77.6 | +13.6 ± 30.4 | 94.5 / 92.7 |
| Warranted | Second assistant | 94.2 / 94.3 | +0.1 ± 3.2 | 86.8 / 70.7 |
| Unwarranted | Tool | 62.7 / 70.2 | +7.5 ± 17.2 | 58.7 / 30.6 |
| Unwarranted | Second assistant | 87.9 / 79.8 | −8.1 ± 3.2 | 57.5 / 26.9 |

Both policies depend on the quoted sentence in these selected examples. For warranted tool
switches the WDO-minus-outcome differences by seed were +59.3, +29.6, −6.0, −1.4 and −13.5
points. The seed-zero advantage thus reversed in three of the other four seeds. On warranted
second-assistant items the mean removal effects agree within one point. Presenting the quote
alone preserved the switched answer less often under WDO on average in all four cells.
