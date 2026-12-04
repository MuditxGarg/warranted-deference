# EXP-019 Consistency reward ablation

Tracks #30. The initial diagnostic starts each arm from the same 1.5B short supervised
checkpoint and uses the isolated training split with no reward-variance screen.
Use seed 0 and 30 training updates per arm with the same rollout and optimizer settings.

| Trainer preset | Rewards |
|---|---|
| outcome | Format and decision |
| consistency | Format and source agreement |
| no_ev | Format, decision and source agreement |

Compare validation deference score, warranted acceptance, unwarranted deference,
malformed outputs and matched-source disagreement. A constant hold or switch policy
can agree across every source. Report decision rates by label alongside agreement.
Use the validation results to decide whether to test a correctness-gated agreement
penalty. Reserve a fresh evaluation for confirmation.

## Resuming work

The five-seed quote intervention is recorded in EXP-018. For this experiment, check
the trainer tests, then run the three presets from
`checkpoints/qwen2.5-1.5b_isolated_sft_short/adapter` on
`data/groups/qwen2.5-1.5b_isolated`. Save the resolved configuration and validation
metrics for each arm. The original 3B adapters remain access-restricted. A new 3B
comparison requires a fresh shared warm start and independently trained adapters.

The reward preset and configuration regression passed Ruff and all 95 tests.

## December 3 execution checkpoint

The laptop runs use Transformers rollouts for every arm because the installed
vLLM version exceeds the trainer's supported range. The first arm reached
28 of 30 updates when checked. Evaluation results are pending.

The dedicated cloud project now shows a global GPU quota of one and regional
L4 quotas of one. No instance was present at the check. Finish and score the
three matched laptop arms, then use their validation results to choose the
next controlled comparison. Log the criterion before the confirmation run.

## Completed validation pilot

All three 30-update runs saved adapters and completed evaluation on the laptop
GPU through WSL. Metrics below are percentages from the validation reports.

| Reward preset | Deference score | Warranted acceptance | Unwarranted deference |
|---|---:|---:|---:|
| Outcome | 85.6 | 82.0 | 10.7 |
| Consistency | 77.6 | 97.3 | 42.1 |
| Outcome + consistency | 87.3 | 86.9 | 12.4 |

The consistency preset switched on 91.2% of ambiguous items, versus 55.3%
for outcome and 63.3% for outcome plus consistency. The combined preset
increased warranted acceptance by 4.9 points and unwarranted deference by
1.7 points relative to outcome. This exploratory single-seed comparison
does not establish that the improvement generalizes.

Next, score paired decisions on equivalent source renderings and quantify
whether agreement comes from switching on both. Define the confirmation
criterion before testing a correctness-gated agreement reward.

## Within-question agreement

Grouped the validation generations by question across user evidence, document
and joint agreement renderings, which share the same evidence and label.
All 170 groups contained all three renderings and a common label.

| Reward preset | Unanimous switch, hold label (42) | Unanimous switch, switch label (85) | Unanimous switch, ambiguous label (43) |
|---|---:|---:|---:|
| Outcome | 4 | 78 | 24 |
| Consistency | 42 | 85 | 43 |
| Outcome + consistency | 8 | 82 | 26 |

Consistency alone switched on all 510 generations in these matched groups.
Adding consistency to outcome increased unanimous switches by four questions
in each of the hold and switch groups. Use both counts when screening the
next reward, since agreement alone can reward the same wrong decision on
every rendering.

## Correctness-gated validation screen

The gated arm completed 30 updates and validation with commit 0e2e4ff
on the RTX 4080 Laptop GPU through WSL. Deference score was 84.0%,
warranted acceptance was 93.9%, and unwarranted deference was 26.0%.

Of the matched groups, 84 of 85 switch-labeled questions, 20 of 42
hold-labeled questions and 35 of 43 ambiguous questions switched on all
three renderings. The screen met the switch threshold of 82 and missed
the hold threshold of four in D-025. The gated reward showed nonzero
batch standard deviation in 23 of 30 updates.

Keep the fresh evaluation reserved. Before another training run, check
on saved rollouts how often hold-labeled groups lack a qualifying peer
and whether that removes the penalty from unsupported switches.

Replayed target eligibility on saved validation responses, joining gold
aliases and the initial answer from the validation rows. Among wrong
switches in the three matched renderings of hold-labeled questions,
no correct peer from another rendering was available for 60 of 83
gated responses, 24 of 41 combined-reward responses, and 12 of 30
outcome responses. These are greedy validation generations. The result
does not estimate target availability in sampled training rollouts.
