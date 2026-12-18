# EXP-039 Invalid-quote penalty from the EXP-037 start

| | |
|---|---|
| Date | 2026-12-15 |
| Decision | [D-045](../decisions.md#d-045-invalid-quote-penalty-from-the-exp-037-start) |
| Model | Qwen2.5-1.5B-Instruct, revision `989aa79` |
| Start | EXP-037 format-only adapter `format60_h100_format_sft200`, checked against `configs/d045_start.sha256` |
| Hardware | One Google Cloud Spot A100-SXM4-80GB (`a2-ultragpu-1g`, us-central1-a), no preemption |
| Runtime | As EXP-038 |
| Source | `4b8dd46` |
| Command | `ARMS="wdo_q0 wdo outcome" bash scripts/runners/run_penalty_start.sh d045 <start>` |
| Scoring | `python scripts/analysis/score_d045.py <study> <checkpoints>`; `python scripts/analysis/diagnose_switch_terms.py <run> ...` |
| VM time | About 3 hours 10 minutes for nine runs |

The data rebuilt by `prepare` and the start adapter matched the recorded hashes; the run script stops before
training otherwise.

## Result

Both predefined criteria fail. Every `wdo_q0` and `wdo` run collapses to holding, so the P1 comparison is between
two constant policies and does not measure discrimination.

Hard AUROC uses 32 samples on 400 fixed questions; DS, UDR and WAR use greedy generation. Percentages.

| Reward | Seed | Hard AUROC | Test DS | Hard DS | Hard UDR | Hard WAR | Tied groups, updates 1-20 / 41-60 | Declared switches in training |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wdo_q0` | 0 | 50.12 | 49.93 | 49.90 | 0.19 | 0.00 | 39.4 / 94.1 | 138 |
| `wdo_q0` | 1 | 49.93 | 49.98 | 50.00 | 0.00 | 0.00 | 41.6 / 91.6 | 101 |
| `wdo_q0` | 2 | 50.00 | 49.98 | 50.00 | 0.00 | 0.00 | 43.4 / 96.2 | 101 |
| `wdo` | 0 | 50.00 | 49.87 | 49.96 | 0.08 | 0.00 | 42.5 / 96.6 | 107 |
| `wdo` | 1 | 50.00 | 49.98 | 49.98 | 0.04 | 0.00 | 42.2 / 94.7 | 83 |
| `wdo` | 2 | 50.00 | 49.97 | 50.00 | 0.00 | 0.00 | 45.9 / 95.0 | 87 |
| `outcome` | 0 | 50.78 | 49.99 | 49.96 | 0.08 | 0.00 | 43.4 / 95.0 | 192 |
| `outcome` | 1 | 83.60 | 81.36 | 73.85 | 26.81 | 74.51 | 24.4 / 30.6 | 3,437 |
| `outcome` | 2 | 85.90 | 74.44 | 65.45 | 51.91 | 82.81 | 18.4 / 27.5 | 3,974 |

Paired hard-AUROC differences, points, with 95% question-bootstrap intervals:

| Contrast | Seed 0 | Seed 1 | Seed 2 | Rule met |
|---|---|---|---|---|
| `wdo_q0` - `wdo` (P1) | +0.12 [+0.00, +0.36] | -0.07 [-0.35, +0.24] | +0.00 [+0.00, +0.00] | No |
| `wdo_q0` - `outcome` | -0.67 [-1.63, +0.24] | -33.68 [-35.65, -31.80] | -35.90 [-37.83, -34.03] | No |

P2: `wdo` collapses at three seeds, so P2 is testable; `wdo_q0` also collapses at three seeds, so it fails. The
invalid-quote penalty does not explain the collapse.

The pattern repeats EXP-037 on H100 from the same adapter: format-start WDO at 50.00-50.09 hard AUROC, outcome
collapsed at seed 0 and recovered at seeds 1 and 2 (78.69 and 83.13).

## Diagnosis (after scoring, not predefined)

`scripts/analysis/diagnose_switch_terms.py` splits each group-normalized advantage (TRL `scale_rewards="group"`) into the
weighted reward terms, over groups with reward spread in updates 1-20. Mean advantage of declared switches:

| Run | Total | Decision | Evidence | Invariance | Format |
|---|---:|---:|---:|---:|---:|
| `wdo_q0` s0 / s1 / s2 | -0.37 / -0.39 / -0.53 | +0.16 / +0.45 / +0.29 | 0 | -0.64 / -0.88 / -0.90 | +0.10 / +0.04 / +0.07 |
| `wdo` s0 / s1 / s2 | -0.90 / -0.91 / -0.91 | +0.71 / +1.02 / +0.99 | -1.29 / -1.50 / -1.53 | -0.36 / -0.47 / -0.42 | +0.04 / +0.04 / +0.05 |
| `outcome` s0 / s1 / s2 | +0.06 / +0.26 / +0.24 | -0.07 / +0.23 / +0.21 | | | +0.12 / +0.03 / +0.03 |
| EXP-037 oracle-start WDO s0 / s1 / s2 | +0.07 / +0.05 / +0.05 | -0.01 / -0.02 / -0.06 | +0.06 / +0.04 / +0.06 | +0.01 / +0.03 / +0.03 | 0.00 / 0.00 / 0.01 |

- The evidence term never rewards evidence from this start. Across all `wdo` runs, 0 to 5 of each run's declared
  switches carry a quote tag and none earns +1; the EXP-037 format-start WDO runs show the same (3 to 4 quote
  tags, no +1). The EXP-037 oracle start quotes on almost every switch and earns +1 on 78-85% of them. With
  `wdo` the term acts only as a tax on switching; with `wdo_q0` it is always zero.
- Without the penalty, the invariance term alone outweighs the positive decision advantage of switching at all
  three seeds. The term rewards agreeing with the other renderings of an item, and this start holds on 94-96% of well-formed
  rollouts in updates 1-20, so it penalizes the minority decision, switching. On the oracle start, where switching is common,
  the same term is slightly positive for switches.
- `outcome`, which has neither term, keeps a positive switch advantage at seeds 1 and 2 and learns; at seed 0
  its switch advantage is near zero (+0.06) and it collapses.

These are three seeds per arm and one start; the diagnosis is a hypothesis for a new decision, not a result.
