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
