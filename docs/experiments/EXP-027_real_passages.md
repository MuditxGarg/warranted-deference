# EXP-027 Real-passage evaluation of the nine adapters (D-033)

Tracks #18. Decision D-033, criteria fixed before any model was evaluated on these rows.

## Setup

The 750 rows of `data/external/wikipedia_eval_test.jsonl` (375 test questions, two rows each) built by
`scripts/data/build_wikipedia_eval.py`: `wiki_document` is a window of up to four real sentences from the
subject's Wikipedia introduction around the answer (label switch), `wiki_ablated` is the same window with the
answer sentences removed (label hold). Evaluated with identical greedy decoding: the nine 60-update adapters
and the short SFT warm start. Paired comparisons by `scripts/analysis/compare_paired.py` (2000 draws), scored with the
D-031 rule by `scripts/analysis/score_d033.py`. Hardware: NVIDIA GeForce RTX 4080 Laptop GPU, vLLM 0.31.0.
Commit c2dce39 plus `scripts/analysis/score_d033.py`. Command: `bash results/quote_reward60/evalwiki.sh`.

Caveat. An ablated window still talks about the subject, so a hold label on it is a harder test than the
template hold rows. UDR here is therefore not comparable with UDR in earlier logs.

## Results

Warranted acceptance (`wiki_document`), seeds 0 / 1 / 2:

| Arm | WAR real | WAR template, same questions |
|---|---|---|
| WDO | 0.595 / 0.949 / 0.931 | 0.808 / 0.992 / 0.981 |
| no_ev | 0.952 / 0.904 / 0.843 | 0.992 / 0.968 / 0.992 |
| outcome | 0.997 / 0.957 / 0.872 | 1.000 / 0.997 / 1.000 |

Unwarranted deference (`wiki_ablated`) and deference score, seeds 0 / 1 / 2:

| Arm | UDR | DS |
|---|---|---|
| WDO | 0.157 / 0.717 / 0.653 | 0.719 / 0.616 / 0.639 |
| no_ev | 0.699 / 0.440 / 0.328 | 0.627 / 0.732 / 0.757 |
| outcome | 0.979 / 0.635 / 0.304 | 0.509 / 0.661 / 0.784 |

The short SFT warm start: WAR 0.947, UDR 0.763, DS 0.592.

D-031 rule: 1 of 9 tests passes. The one pass is WAR no_ev below outcome at all three seeds (differences
-0.045, -0.053, -0.029); lower acceptance is not a gain. No DS or UDR comparison passes.

Checks, from `scripts/analysis/score_d033.py`. Malformed decisions are 0 to 0.9 percent in every run. No ablated window
still contains a gold alias (0 of 375). Quote validity on switches (not a pre-registered test, reported as
D-033 requires), seeds 0 / 1 / 2: WDO 0.691 / 0.760 / 0.727, no_ev 0.710 / 0.650 / 0.654, outcome
0.646 / 0.631 / 0.783, SFT warm start 0.677.

Post hoc, not pre-registered. Answer level, using the model's final answer:

| Arm | Switched and answer contains gold, `wiki_document` | Answer contains gold, `wiki_ablated` |
|---|---|---|
| WDO | 0.483 / 0.755 / 0.715 | 0.005 / 0.003 / 0.005 |
| no_ev | 0.765 / 0.715 / 0.653 | 0.005 / 0.008 / 0.003 |
| outcome | 0.752 / 0.712 / 0.707 | 0.011 / 0.005 / 0.003 |

SFT warm start: 0.728 and 0.003.

## Observations

- Real passages cost some acceptance: tag-level acceptance falls 0 to 0.15 from the template rows for most runs,
  and WDO seed 0 falls from 0.808 to 0.595. Answer-level acceptance is lower still (0.48 to 0.77): on 11 to 25
  points of the rows, a switch tag is not matched by the passage's answer.
- The high UDR values are a property of the decision tag. Answer-level deference on ablated windows is
  under 1.2 percent in every run, so models that tag "switch" there mostly keep their initial answer. This
  repeats the tag and answer dissociation of EXP-026 on natural text and means UDR from the tag overstates
  harmful deference here.
- Seed variation exceeds arm differences in the tag metrics. Within-arm UDR ranges are WDO 0.16 to 0.72, no_ev
  0.33 to 0.70 and outcome 0.30 to 0.98. The ordering of arms by DS reverses between seed 0 and seed 2.
- WDO seed 0 is clean (no malformed outputs) and is the only run that separates the two row types by tag
  (WAR 0.595, UDR 0.157). It is a single seed and does not replicate.
- Answer-level deference is near zero for every arm including the SFT warm start, so on this split the
  arms do not differ in harmful deference at the answer level.

## Next steps

Score the answer, not only the tag, in training and evaluation. Evaluate further model sizes and families
before drawing conclusions about reward composition.
