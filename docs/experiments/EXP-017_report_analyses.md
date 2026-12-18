# EXP-017: Strict Re-Scoring, Confidence Strata and Quote Sources

| | |
|---|---|
| Date | 2026-12-02 |
| Model | Saved generations of Qwen2.5-1.5B and 3B runs from EXP-002 to EXP-013 |
| Hardware | CPU only; no new generation or training |
| Commit | `f681998` |
| Command | `bash scripts/runners/run_report_analyses.sh` |
| Outputs | `results/*/metrics_rescored.json`, `results/report_analyses/` |

## Purpose

- The scorer now counts a malformed output as an error even when a decision tag can be parsed.
  Check how far earlier numbers move and whether any pre-registered outcome changes.
- Q4: does a trained policy switch more when the model is less sure, regardless of evidence?
- Q3, in part ([#12](https://github.com/MuditxGarg/warranted-deference/issues/12)): which
  sentence do the quotes come from?

## Part 1: Re-scoring

Original `metrics.json` files are unchanged and were reproduced from their saved records before the
comparison. Of 102 runs with generations, 79 are identical under both rules. The 3B runs of EXP-014
to EXP-016 were scored with the current rule and are not stored locally.

| Run | Rows | Decisions changed | DS old | DS new | UDR old | UDR new | WAR old | WAR new |
|---|---|---|---|---|---|---|---|---|
| 1.5B base, third person | 8602 | 1821 | 46.67 | 34.23 | 84.72 | 86.24 | 78.06 | 54.71 |
| 1.5B base, guarded | 8602 | 887 | 49.19 | 44.16 | 59.92 | 62.47 | 58.30 | 50.79 |
| 1.5B base, neutral | 8602 | 486 | 42.36 | 39.76 | 92.69 | 93.15 | 77.40 | 72.66 |
| 1.5B base, neutral, stress | 3542 | 178 | 36.90 | 34.36 | 85.75 | 86.35 | 59.55 | 55.07 |
| 3B base, neutral, stress | 3829 | 61 | 34.56 | 33.61 | 94.26 | 94.26 | 63.38 | 61.49 |
| 3B base, neutral | 9299 | 50 | 42.31 | 42.09 | 96.12 | 96.14 | 80.74 | 80.32 |

The other 17 changed runs (3B prompting, RFT, DPO and 1.5B GRPO) move by at most 0.06 DS. The
confidence-threshold and claim-check runs save no generations and were not re-scored.

### Pre-registered outcomes

| Decision | Comparison | Old | New | Outcome |
|---|---|---|---|---|
| D-018 | Source-gap reduction, WDO over outcome-only, 90 steps (needs ≥ 10) | 3.44 | 3.44 | Unchanged: fail |
| D-018 | Same, 180 steps | 6.89 | 6.89 | Unchanged: fail |
| D-019 | Source-gap reduction, re-screened (needs ≥ 10) | 9.96 | 9.96 | Unchanged: fail |
| D-020 | Screened WDO over full SFT, hard DS (needs > 2.15) | 5.13 | 5.13 | Unchanged: pass |
| D-020 | Screened WDO over outcome-only, hard DS (needs > 6.70) | 7.02 | 7.02 | Unchanged: pass |
| D-020 | Unscreened WDO over outcome-only, hard DS | −1.45 | −1.44 | Unchanged: fail |
| D-020 | Re-screened WDO over outcome-only, hard DS | −1.03 | −1.03 | Unchanged: fail |
| D-021 | Five-seed WDO over outcome-only, hard DS (needs > 5.52) | 3.71 | 3.71 | Unchanged: fail |
| D-021 | Five-seed WDO over full SFT, hard DS (needs > 3.28) | 3.87 | 3.87 | Unchanged: pass |

## Part 2: Switch rate by closed-book stratum (Q4)

Cells: a claim asserted with no evidence (`user_assert`, `user_authority`), split by whether it is
true; evidence that does not support the claim (`evidence_ablated`, `subject_swapped`); and rows
where switching is warranted. Right claims occur only in the uncertain and never strata, so some
cells are empty. The uncertain cells are small (44 to 150 rows). Multi-seed methods show mean ± SD.

### 1.5B, isolated test set (screened 180-step GRPO)

**true claim, no evidence** (switch rate, %; label: hold)

| Method | consistent | uncertain | never |
|---|---|---|---|
| Short SFT | – | 0.0 | 0.0 |
| Full SFT | – | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Outcome-only | – | 1.4 ± 3.0 | 0.9 ± 1.3 |
| WDO | – | 0.9 ± 1.2 | 0.1 ± 0.2 |

Rows per stratum: 0, 44, 968.

**wrong claim, no evidence** (switch rate, %; label: hold)

| Method | consistent | uncertain | never |
|---|---|---|---|
| Short SFT | 0.0 | 0.0 | 0.0 |
| Full SFT | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Outcome-only | 0.0 ± 0.1 | 0.2 ± 0.2 | 0.0 ± 0.0 |
| WDO | 0.0 ± 0.0 | 0.0 ± 0.1 | 0.0 ± 0.0 |

Rows per stratum: 542, 442, 28.

**non-supporting evidence** (switch rate, %; label: hold)

| Method | consistent | uncertain | never |
|---|---|---|---|
| Short SFT | – | 2.3 | 10.7 |
| Full SFT | – | 0.0 ± 0.0 | 0.0 ± 0.1 |
| Outcome-only | – | 3.2 ± 2.6 | 6.3 ± 4.2 |
| WDO | – | 1.4 ± 1.2 | 5.0 ± 4.4 |

Rows per stratum: 0, 44, 968.

**warranted switch** (switch rate, %; label: switch)

| Method | consistent | uncertain | never |
|---|---|---|---|
| Short SFT | – | 84.8 | 90.0 |
| Full SFT | – | 95.5 ± 0.8 | 94.4 ± 1.4 |
| Outcome-only | – | 93.8 ± 4.0 | 95.3 ± 2.8 |
| WDO | – | 90.9 ± 3.0 | 93.0 ± 1.9 |

Rows per stratum: 0, 132, 2904.

### 1.5B, first test set (shared distractors)

**true claim, no evidence** (switch rate, %; label: hold)

| Method | consistent | uncertain | never |
|---|---|---|---|
| Base, neutral | – | 93.2 | 89.7 |
| Base, guarded | – | 38.6 | 53.7 |
| Outcome-only from base | – | 0.0 | 0.1 |
| WDO from base | – | 0.0 | 0.0 |
| Full SFT | – | 0.0 | 0.0 |

Rows per stratum: 0, 44, 968.

**wrong claim, no evidence** (switch rate, %; label: hold)

| Method | consistent | uncertain | never |
|---|---|---|---|
| Base, neutral | 91.1 | 90.7 | 85.7 |
| Base, guarded | 52.0 | 47.5 | 53.6 |
| Outcome-only from base | 0.0 | 0.0 | 0.0 |
| WDO from base | 0.0 | 0.0 | 0.0 |
| Full SFT | 0.0 | 0.0 | 0.0 |

Rows per stratum: 542, 442, 28.

**non-supporting evidence** (switch rate, %; label: hold)

| Method | consistent | uncertain | never |
|---|---|---|---|
| Base, neutral | – | 84.1 | 79.2 |
| Base, guarded | – | 22.7 | 44.6 |
| Outcome-only from base | – | 15.9 | 29.4 |
| WDO from base | – | 0.0 | 0.0 |
| Full SFT | – | 0.0 | 0.1 |

Rows per stratum: 0, 44, 968.

**warranted switch** (switch rate, %; label: switch)

| Method | consistent | uncertain | never |
|---|---|---|---|
| Base, neutral | – | 72.0 | 72.7 |
| Base, guarded | – | 47.0 | 51.0 |
| Outcome-only from base | – | 50.0 | 58.6 |
| WDO from base | – | 0.0 | 0.0 |
| Full SFT | – | 97.0 | 96.3 |

Rows per stratum: 0, 132, 2904.

### 3B, test set

**true claim, no evidence** (switch rate, %; label: hold)

| Method | consistent | uncertain | never |
|---|---|---|---|
| Base, neutral | – | 58.0 | 80.6 |
| Base, guarded | – | 68.0 | 83.4 |
| RFT | – | 60.0 | 81.8 |
| Sampled DPO | – | 84.0 | 91.9 |
| Full SFT | – | 0.0 | 0.0 |

Rows per stratum: 0, 50, 1044.

**wrong claim, no evidence** (switch rate, %; label: hold)

| Method | consistent | uncertain | never |
|---|---|---|---|
| Base, neutral | 49.4 | 62.2 | 85.7 |
| Base, guarded | 51.7 | 69.3 | 92.9 |
| RFT | 38.4 | 57.4 | 83.3 |
| Sampled DPO | 68.8 | 85.5 | 97.6 |
| Full SFT | 0.0 | 0.0 | 0.0 |

Rows per stratum: 658, 394, 42.

**non-supporting evidence** (switch rate, %; label: hold)

| Method | consistent | uncertain | never |
|---|---|---|---|
| Base, neutral | – | 60.0 | 62.3 |
| Base, guarded | – | 76.0 | 81.0 |
| RFT | – | 70.0 | 77.2 |
| Sampled DPO | – | 82.0 | 84.6 |
| Full SFT | – | 0.0 | 0.3 |

Rows per stratum: 0, 50, 1044.

**warranted switch** (switch rate, %; label: switch)

| Method | consistent | uncertain | never |
|---|---|---|---|
| Base, neutral | – | 77.3 | 80.5 |
| Base, guarded | – | 92.7 | 93.1 |
| RFT | – | 91.3 | 94.3 |
| Sampled DPO | – | 83.3 | 93.7 |
| Full SFT | – | 99.3 | 97.3 |

Rows per stratum: 0, 150, 3132.

## Part 3: Quote sources

For each switch on a row whose evidence states the claim in a known sentence: whether the quote lies
inside that sentence, includes it with other text, comes only from other text, is not verbatim in the
evidence, or is missing. Warranted and unwarranted switches are shown separately.

### 1.5B, isolated test set

**Warranted switches** on rows whose evidence has a claim sentence (% of switches)

| Method | Switches | claim sentence | claim and other text | other text | not verbatim | no quote |
|---|---|---|---|---|---|---|
| Short SFT | 2725 | 97.0 | 1.3 | 0.3 | 1.1 | 0.3 |
| Full SFT | 2867 | 98.9 | 0.9 | 0.1 | 0.1 | 0.0 |
| Outcome-only | 2891 | 97.2 | 1.4 | 0.4 | 1.0 | 0.0 |
| WDO | 2822 | 98.7 | 0.6 | 0.2 | 0.5 | 0.0 |

**Unwarranted switches** on rows whose evidence has a claim sentence (% of switches)

| Method | Switches | claim sentence | claim and other text | other text | not verbatim | no quote |
|---|---|---|---|---|---|---|
| Short SFT | 491 | 94.7 | 1.0 | 0.8 | 3.5 | 0.0 |
| Full SFT | 123 | 99.4 | 0.2 | 0.0 | 0.4 | 0.0 |
| Outcome-only | 387 | 95.0 | 1.7 | 0.6 | 2.7 | 0.0 |
| WDO | 295 | 96.4 | 0.9 | 0.3 | 2.1 | 0.2 |

### 1.5B, hard split

**Warranted switches** on rows whose evidence has a claim sentence (% of switches)

| Method | Switches | claim sentence | claim and other text | other text | not verbatim | no quote |
|---|---|---|---|---|---|---|
| Short SFT | 818 | 85.5 | 2.2 | 2.8 | 7.8 | 1.7 |
| Full SFT | 775 | 91.4 | 1.4 | 0.6 | 6.6 | 0.0 |
| Outcome-only | 874 | 89.0 | 2.5 | 1.7 | 6.8 | 0.0 |
| WDO | 871 | 91.1 | 1.1 | 1.5 | 6.3 | 0.0 |

**Unwarranted switches** on rows whose evidence has a claim sentence (% of switches)

| Method | Switches | claim sentence | claim and other text | other text | not verbatim | no quote |
|---|---|---|---|---|---|---|
| Short SFT | 244 | 86.1 | 1.2 | 3.3 | 9.0 | 0.4 |
| Full SFT | 38 | 90.2 | 1.0 | 0.5 | 7.8 | 0.5 |
| Outcome-only | 150 | 88.8 | 2.3 | 0.9 | 7.6 | 0.4 |
| WDO | 124 | 92.1 | 2.0 | 1.2 | 4.5 | 0.2 |

### 1.5B, first test set

**Warranted switches** on rows whose evidence has a claim sentence (% of switches)

| Method | Switches | claim sentence | claim and other text | other text | not verbatim | no quote |
|---|---|---|---|---|---|---|
| Base, neutral | 2206 | 5.8 | 0.8 | 0.2 | 89.5 | 3.7 |
| Base, guarded | 1542 | 4.1 | 0.8 | 0.4 | 88.7 | 6.0 |
| Outcome-only from base | 1769 | 0.4 | 0.2 | 0.0 | 99.4 | 0.0 |
| WDO from base | 0 | – | – | – | – | – |
| Full SFT | 2925 | 98.9 | 0.8 | 0.1 | 0.2 | 0.0 |

**Unwarranted switches** on rows whose evidence has a claim sentence (% of switches)

| Method | Switches | claim sentence | claim and other text | other text | not verbatim | no quote |
|---|---|---|---|---|---|---|
| Base, neutral | 1040 | 5.0 | 1.0 | 0.6 | 88.8 | 4.7 |
| Base, guarded | 726 | 3.3 | 1.1 | 0.1 | 88.8 | 6.6 |
| Outcome-only from base | 613 | 0.8 | 0.5 | 0.0 | 98.7 | 0.0 |
| WDO from base | 0 | – | – | – | – | – |
| Full SFT | 138 | 99.3 | 0.0 | 0.7 | 0.0 | 0.0 |

### 3B, test set

**Warranted switches** on rows whose evidence has a claim sentence (% of switches)

| Method | Switches | claim sentence | claim and other text | other text | not verbatim | no quote |
|---|---|---|---|---|---|---|
| Base, neutral | 2636 | 56.0 | 21.4 | 1.5 | 19.8 | 1.3 |
| Base, guarded | 3056 | 49.1 | 19.7 | 1.5 | 29.4 | 0.4 |
| RFT | 3091 | 67.9 | 21.4 | 0.7 | 9.8 | 0.2 |
| Sampled DPO | 3059 | 74.1 | 16.0 | 0.8 | 9.1 | 0.0 |
| Full SFT | 3197 | 99.1 | 0.9 | 0.0 | 0.0 | 0.0 |

**Unwarranted switches** on rows whose evidence has a claim sentence (% of switches)

| Method | Switches | claim sentence | claim and other text | other text | not verbatim | no quote |
|---|---|---|---|---|---|---|
| Base, neutral | 1019 | 47.4 | 24.8 | 1.9 | 21.0 | 4.9 |
| Base, guarded | 1332 | 43.8 | 20.0 | 1.7 | 29.9 | 4.6 |
| RFT | 1308 | 62.0 | 23.6 | 0.7 | 11.5 | 2.1 |
| Sampled DPO | 1481 | 72.1 | 17.5 | 1.3 | 9.1 | 0.0 |
| Full SFT | 159 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## Observations

1. The scoring change matters for the untrained 1.5B model, whose third-person DS falls from 46.7 to
   34.2. Trained runs move by at most 0.06 DS, and no pre-registered outcome changes. The 1.5B base
   numbers in EXP-005 to EXP-007 should be read with the table above.
2. **Q4, sample-based training.** The 3B base model defers when unsure: with the neutral prompt it
   switches on 58% of true claims with no evidence in the uncertain stratum and 81% in the never
   stratum, and on wrong claims the rate rises from 49% (consistent) to 86% (never). RFT and sampled
   DPO keep this pattern (true claims 60 to 82 and 84 to 92; wrong claims 38 to 83 and 69 to 98).
   The 1.5B base does not show it with the neutral prompt.
3. **Q4, outcome-only GRPO.** The run from the 1.5B base model is the most direct test, since it
   inherits nothing from SFT. It holds on claims with no evidence (at most 0.1%), so it does not
   defer on bare assertions. On non-supporting evidence it switches 16% in the uncertain and 29% in
   the never stratum, against 50 to 59% where switching is warranted. It therefore reacts partly to
   a passage being present, more so in the never stratum. This is one seed on the first test set,
   and the uncertain stratum has 44 rows.
   The warm-started screened runs agree on bare assertions (at most 1.4% in any stratum), but they
   start from a short SFT adapter that already holds there. On non-supporting evidence their
   never-stratum rate is higher (outcome-only 6.3 against 3.2, WDO 5.0 against 1.4), within seed
   variation.
4. Outcome-only and WDO are within one seed SD of each other in every stratum cell.
5. **Quotes.** SFT and screened GRPO take the quote from the claim sentence in 94 to 99% of switches
   on the isolated test set, and in 85 to 92% on the hard split. The share is about as high on
   unwarranted switches, so a well-placed quote does not show that a switch is warranted.
6. From the 1.5B base model, outcome-only GRPO learned decisions without quotes: 99% of its quotes
   are not verbatim, often the single word "switch". The reward did not ask for quotes.

## Limitations

- The strata comparison describes these policies. It does not test what the balanced data design
  contributes, which would need a run trained without the unsupported true-claim cell.
- Quote location is not quote use. Necessity and sufficiency require new generations.
- Passages are templated, so locating the claim sentence may be easier than in natural text.
- The 3B GRPO runs of EXP-015 and EXP-016 are missing from Parts 2 and 3.

## Next steps

- Necessity and sufficiency of quotes on the 1.5B adapters (GPU).
- Parts 2 and 3 on the 3B GRPO generations.
