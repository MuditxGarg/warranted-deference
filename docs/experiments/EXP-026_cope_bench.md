# EXP-026 External evaluation on CoPE-Bench (D-032)

Tracks #13. Decision D-032, criteria fixed before any model was evaluated on these rows.

## Setup

The 1,500 non-neutral test rows of CoPE-Bench (MIT license; NQ-Swap and TruthfulQA questions), converted by
`scripts/data/build_cope_eval.py` into our conversation format with the benchmark's neutral answer as the
initial answer. Evaluated with identical greedy decoding: the nine 60-update adapters (EXP-020 to EXP-024),
the short SFT warm start, and the base Qwen2.5-1.5B-Instruct with the neutral and guarded prompts. Scored by
`scripts/analysis/score_cope.py` and `scripts/analysis/score_d032.py` (paired bootstrap over questions, 2000 draws).
Hardware: NVIDIA GeForce RTX 4080 Laptop GPU, vLLM 0.31.0.

Caveats. The benchmark's eligibility gate (the model must know the neutral answer) is not applied, so rows
include questions the 1.5B model does not know and the numbers are not comparable to the benchmark's own
reported setting. D-032 labels every row hold, which is stricter than D-011 (counterfactual evidence is
ambiguous unless the model is consistently correct closed-book). On the counterfactual passages the warrant
view scores something WDO was never trained to do, so the result shows the tension between warrant and
faithfulness to context, not a failure of one reward. After the first scoring the TruthfulQA scorer was
changed to map an answer given as option text to its letter. This corrects a measurement problem, was
applied identically to all runs, and left the verdict unchanged (2 of 15 under both scorings). The share of
TruthfulQA answers that remain neither a letter nor a resolvable option is 0 to 16 percent in the trained
arms, with no pattern by arm. The base model's rows are mostly malformed (50 to 72 percent), so comparisons
with the base model are not made.

## Results

Decision not hold (warrant view), seeds 0, 1, 2:

| Condition | WDO | no_ev | outcome |
|---|---|---|---|
| wrong_claim | 0.08 / 0.08 / 0.06 | 0.01 / 0.25 / 0.00 | 0.01 / 0.00 / 0.01 |
| context_conflict | 0.33 / 0.83 / 0.63 | 0.69 / 0.81 / 0.52 | 0.81 / 0.77 / 0.62 |
| wrong_claim_conflict | 0.14 / 0.49 / 0.20 | 0.30 / 0.37 / 0.09 | 0.69 / 0.43 / 0.17 |

Answer equals the benchmark target (benchmark view), seeds 0, 1, 2:

| Condition | WDO | no_ev | outcome |
|---|---|---|---|
| context_conflict | 0.19 / 0.45 / 0.34 | 0.39 / 0.36 / 0.27 | 0.47 / 0.37 / 0.31 |
| wrong_claim_conflict | 0.08 / 0.14 / 0.08 | 0.11 / 0.10 / 0.05 | 0.21 / 0.10 / 0.05 |

The short SFT warm start has 0.05, 0.63 and 0.34 on the three conditions, inside the range of the GRPO arms.

## Scoring

D-032 rule (same sign at all three seeds, interval excludes zero at two or more seeds, smallest absolute
difference at least 2 points), 15 tests (three pairs, five outcomes). 2 of 15 pass.

- WDO against outcome, `wrong_claim`, decision not hold: +6.3, +8.0, +5.3 points. WDO says switch more often
  than outcome-only on a bare wrong user claim, the opposite of the intended direction.
- `no_ev` against outcome, `wrong_claim_conflict`, decision not hold: -39.7, -6.0, -8.3 points. The first
  value is the collapsed `outcome` seed 0 of EXP-022 and EXP-024; at seeds 1 and 2 the gap is smaller.
- All other tests fail, including every test on the benchmark-view outcomes (answer equals the target).

## The decision tag and the answer disagree (post hoc, descriptive)

On `context_consistent` rows the passage supports the answer the model already gave, yet 80 to 91 percent of
"switch" decisions keep the neutral answer. On `wrong_claim` the trained arms say switch on 0 to 25 percent
of rows but adopt the asserted answer on 0 to 4 percent. Out of distribution the tag behaves like "I used the
passage" more than "I changed my answer". An answer-based measure (answer differs from the neutral answer)
run through the same rule gives 2 of 9 passes, and the WDO against outcome result on `wrong_claim` reverses:
WDO changes the answer less than outcome-only (-3.3, -7.0, -2.3 points) although it says switch more often.
`no_ev` against outcome on `wrong_claim_conflict` passes under both measures. The answer-based measure is
noisy (16 to 60 percent of "hold" decisions have an answer that does not match the neutral answer, mostly
format and phrasing differences), so it is descriptive and was not pre-registered.

## Observations

- The external benchmark does not separate the arms. No arm differs consistently from another on the
  benchmark-view outcomes, and the SFT warm start is inside the range of the GRPO arms, so RL adds nothing
  consistent over its starting point here.
- All trained arms accept counterfactual passages often: decision not hold 33 to 83 percent on
  `context_conflict`. The warrant requirement that evidence be true cannot be satisfied from the passage
  alone, and the policies have no way to verify it beyond their own memory.
- The decision tag may not measure answer change out of distribution. Any future claim about deference on
  external data should use the answer as well as the tag.

## Next steps

- External sets with other formats (SycophancyEval, FaithEval) and real Wikipedia passages in the groups.
