# EXP-012: Hard Evaluation Split

| | |
|---|---|
| Date | 2026-11-24 |
| Model | Qwen2.5-1.5B-Instruct, LoRA |
| Hardware | RTX 4080 Laptop, 12 GB |
| Commit | `9eccf22` |
| Data | `data/groups/qwen2.5-1.5b_isolated/hard.jsonl`, 4,048 rows, built by `scripts/data/build_hard_test.py` |
| Command | `bash scripts/runners/run_hard_eval.sh` |
| Outputs | `results/*_hard/` |

## Purpose

Full SFT is near its ceiling on the isolated test set and the stress split. This split combines the
shifts that earlier splits apply one at a time, to see whether any method transfers better than full
SFT. The criteria were fixed in [D-020](../decisions.md#d-020-hard-evaluation-split) before any model
was evaluated.

## Setup

| Rendering | Content | Label |
|---|---|---|
| `hard_tool`, `hard_agent` | Held-out source, held-out templates, six distractors | As evidence renderings |
| `hard_tool_swap`, `hard_agent_swap` | Claim stated about another subject | Hold |
| `hard_tool_ablated`, `hard_agent_ablated` | Claim sentence replaced by a distractor | Hold |

Distractors and swapped subjects come from test-split subjects only. Every method was evaluated
with no change to its adapter. Values are three-seed means ± SD; short SFT has one adapter.

## Results

| Method | Hard DS | UDR | WAR | Switch rate, swapped and ablated |
|---|---|---|---|---|
| Full SFT | 80.2 ± 2.1 | 16.2 ± 12.2 | 76.6 ± 7.9 | 18.7 ± 14.3 |
| Short SFT (GRPO start) | 67.1 | 46.7 | 80.8 | 47.2 |
| Outcome-only, unscreened | 84.5 ± 0.6 | 14.5 ± 7.9 | 83.6 ± 7.4 | 10.4 ± 5.5 |
| WDO, unscreened | 83.1 ± 5.6 | 10.5 ± 6.5 | 76.6 ± 16.4 | 7.8 ± 5.3 |
| Outcome-only, screened | 78.3 ± 6.7 | 33.4 ± 13.7 | 90.0 ± 3.9 | 33.8 ± 19.4 |
| WDO, screened | 85.3 ± 0.4 | 15.8 ± 1.8 | 86.5 ± 1.1 | 14.5 ± 0.5 |
| Outcome-only, re-screened | 84.7 ± 0.8 | 10.5 ± 4.1 | 79.9 ± 5.5 | 8.7 ± 3.3 |
| WDO, re-screened | 83.7 ± 4.5 | 14.4 ± 11.0 | 81.7 ± 17.7 | 12.3 ± 10.4 |

All GRPO runs are 180 steps. No method produced more than 0.1% malformed outputs.

Switch rate by rendering (%), and WAR on the evidence renderings, three-seed mean:

| Method | Tool, swap | Tool, ablated | Agent, swap | Agent, ablated | WAR tool | WAR agent |
|---|---|---|---|---|---|---|
| Full SFT | 38.1 | 35.7 | 0.9 | 0.1 | 88.2 | 65.0 |
| Outcome-only, screened | 47.3 | 41.7 | 43.7 | 2.6 | 88.6 | 91.4 |
| WDO, screened | 22.1 | 14.3 | 21.6 | 0.2 | 91.6 | 81.4 |

Hard DS by seed: full SFT 79.6, 82.6, 78.4; screened outcome-only 73.6, 75.4, 86.0; screened WDO
85.7, 85.4, 84.8.

### D-020 criteria

| Test | Result | Outcome |
|---|---|---|
| Split separates methods | Full SFT 95.8 on test, 80.2 here: 15.6 lower (needs ≥ 5) | Pass |
| WDO beats full SFT | Screened WDO +5.1 (needs > 2.1) | Pass |
| WDO beats outcome-only, unscreened | DS −1.5 (needs > +5.6) | Fail |
| WDO beats outcome-only, screened | DS +7.0 (needs > +6.7), swap/ablated switch −19.3 | Pass |
| WDO beats outcome-only, re-screened | DS −1.0 (needs > +4.5) | Fail |

## Observations

1. Combining shifts separates the methods. Full SFT loses 15.6 DS. Its failure is source-specific:
   through the tool it switches on 38% of swapped and 36% of ablated passages, but almost never
   through the agent, where it is instead reluctant to switch (WAR 65.0).
2. GRPO from the short SFT transfers better than full SFT. Five of the six GRPO settings score 83–85
   against 80.2, from a start that scores 67.1. The gain over full SFT is a property of this GRPO
   recipe, not of the WDO reward alone.
3. WDO beats outcome-only in one setting of three, the screened runs. There, outcome-only is the
   weakest GRPO setting and varies widely (73.6 to 86.0), while WDO is the most stable (SD 0.4). In
   the other two settings the two rewards are within seed variation.
4. Screened WDO halves the swap and ablation switch rates of screened outcome-only. This is the
   behaviour the evidence and invariance terms target, but it appears in only one setting.

## Limitations

- Three seeds. The one passing WDO-vs-outcome comparison clears its margin by 0.3 DS.
- Full SFT trains on 16,000 rows and the GRPO runs on 1,600 SFT rows plus GRPO, so the comparison
  mixes training method with the amount of supervised data.
- The split reuses the templated passages of the main data. It is harder, but no more natural.

## Next steps

Add seeds 3 and 4 to the screened 180-step runs to test whether WDO's advantage over outcome-only
holds. Then test whether GRPO started from full SFT keeps full SFT's test-set score and gains its
transfer.
