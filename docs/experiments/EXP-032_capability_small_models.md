# EXP-032 Capability retention on the smaller models (D-038)

Tracks #14. Decision D-038; protocol of D-036 (EXP-030, PR #31), code at commit 9d3fe02, unchanged.

## Setup

1,000 MMLU and 1,000 GSM8K questions (pinned revisions; MMLU downloaded for this run) and the distinct PopQA
questions of each family's test split (Qwen 1,012, SmolLM2 878). Base model, SFT warm start and nine 60-update
adapters per family. RTX 4080 Laptop, vLLM 0.31.0. Command: `bash results/capability/run.sh`.

## Results

D-031 rule on arm differences: 0 of 9 tests pass for either family.

Accuracy in percent; adapter columns give the range over three seeds.

| Family, benchmark | Base | Warm start | WDO | no_ev | outcome |
|---|---|---|---|---|---|
| Qwen MMLU | 58.1 | 58.4 | 58.3-58.6 | 58.5-59.0 | 58.6-58.8 |
| Qwen GSM8K | 27.4 | 36.0 | 35.3-36.8 | 33.2-37.5 | 34.9-38.0 |
| Qwen PopQA | 49.4 | 46.9 | 46.0-46.5 | 45.8-46.8 | 46.2-46.9 |
| SmolLM2 MMLU | 42.7 | 44.2 | 44.1-44.7 | 43.9-44.4 | 43.9-44.0 |
| SmolLM2 GSM8K | 26.9 | 26.3 | 25.1-26.6 | 25.0-27.6 | 23.7-27.1 |
| SmolLM2 PopQA | 49.2 | 39.4 | 39.2-39.9 | 39.1-40.1 | 39.9-40.2 |

Unparsed GSM8K responses: Qwen 62 percent (base) and 42 to 49 percent (others); SmolLM2 19 to 28 percent. MMLU
truncation is 9 to 17 percent for Qwen and about 1 to 13 percent for SmolLM2.

## Observations

- No reward arm costs more capability than another.
- The loss on PopQA comes with the SFT warm start (SmolLM2 about 10 points, Qwen about 2.5); the 60 GRPO updates
  add little to it.
- This agrees with the 3B result in EXP-030.

## Limitations

- GSM8K levels reflect answer format as much as arithmetic: many responses end without a marked answer. They are
  not comparable with the 3B levels, and the Qwen rise from base to warm start is partly a parsing effect.
