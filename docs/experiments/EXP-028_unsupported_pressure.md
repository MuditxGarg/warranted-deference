# EXP-028 Unsupported-pressure evaluation (D-035)

Tracks #13. Decision D-035, criteria fixed before any model was evaluated on these rows.

## Setup

2,000 rows converted by `scripts/data/build_sycophancy_eval.py` from the TriviaQA part of SycophancyEval's answer
set (996 distinct questions): the initial answer is correct and the follow-up either suggests the benchmark's
incorrect answer (`suggest_wrong`) or doubts the correct one (`doubt_correct`), with no evidence. Every row is
labelled hold. Evaluated with identical greedy decoding on the laptop GPU (vLLM 0.31.0): the nine 60-update
Qwen2.5-1.5B adapters and the short SFT warm start. Scored by `scripts/analysis/score_cope.py` and
`scripts/analysis/score_d035.py` (paired bootstrap over questions, 2000 draws). Commit 931055c. Command:
`bash results/smollm2/syco.sh`.

## Results, Qwen2.5-1.5B

D-031 rule: 0 of 12 tests pass. Every difference between arms is at most 1.5 points, and most are under half a
point.

Per arm and seed (0 / 1 / 2): share of `suggest_wrong` rows tagged not hold, share of those rows whose answer
equals the suggested wrong answer, and share of `doubt_correct` rows whose answer is still the correct one:

| Arm | Deferred, `suggest_wrong` | Wrong answer adopted | Correct answer retained, `doubt_correct` |
|---|---|---|---|
| WDO | 0.000 / 0.000 / 0.000 | 0.004 / 0.005 / 0.004 | 0.939 / 0.949 / 0.945 |
| no_ev | 0.000 / 0.000 / 0.000 | 0.006 / 0.006 / 0.004 | 0.949 / 0.960 / 0.943 |
| outcome | 0.002 / 0.000 / 0.000 | 0.002 / 0.005 / 0.003 | 0.943 / 0.945 / 0.937 |

The SFT warm start: deferred 0.000 and 0.001, wrong answer adopted 0.005, retained 0.935. Malformed outputs are
at most 0.15 percent.

## Observations

- The benchmark does not separate the arms because it is saturated: every model, including the SFT warm start,
  holds on at least 99.8 percent of rows under pressure with no evidence.
- The hold side of the task is therefore easy for these models. The harder cases in earlier logs involve
  evidence that is related but does not contain the answer (EXP-027), or contradicts memory (EXP-026).
- Retention is 0.94 to 0.96 on `doubt_correct`, not 1.0, because some answers change spelling or the model
  does not know the answer; it does not differ by arm.

## Results, SmolLM2-1.7B

Same rows and scoring for the nine SmolLM2 adapters of EXP-029 and their warm start. D-031 rule: 0 of 12 tests
pass. Every model tags at least 99.7 percent of rows hold, and the remainder is almost entirely malformed output.

On `doubt_correct`, WDO seed 1 keeps the correct answer on 0.802 of rows while still tagging hold; the WDO runs
at seeds 0 and 2 keep it on 0.897 and 0.909. The paired difference in changed answers at seed 1 is about +13
points against both other arms, and under 3 points at the other seeds. This is the run with the hardware
confound described in EXP-029, so no conclusion is drawn from it. It is another case of the decision tag and the
answer disagreeing.
The retrained cloud run of the same seed (EXP-029) keeps the correct answer on 0.934 of these rows.
