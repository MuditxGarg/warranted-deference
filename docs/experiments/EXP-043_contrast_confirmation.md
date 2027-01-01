# EXP-043 Contrast against ordinary sampling on fresh seeds

| | |
|---|---|
| Date | 2026-12-30 to 2026-12-31 |
| Decision | [D-048](../decisions.md#d-048-contrast-against-ordinary-sampling-on-fresh-seeds) |
| Model | Qwen2.5-3B-Instruct with the EXP-041 start adapter `qwen2.5-3b_grpo180_sft_short` |
| Start and data | As EXP-041, checked against `configs/d046_start.sha256` before training |
| Hardware | One Google Cloud Spot A100-SXM4-80GB (`a2-ultragpu-1g`, us-east5-a), no preemption |
| Runtime | torch 2.11.0+cu129, transformers 5.24.1, trl 1.14.0, peft 0.22.0 from the run manifests; vLLM pinned to 0.21.0+cu129 at install; the pip freeze capture on the VM failed (`No module named uv`) and is empty |
| Source | `cac5bb1` |
| Command | `PREFIX=d048 SEEDS="$(seq -s ' ' 16 47)" MODES="ordinary contrast" ARMS=outcome SUMMARIZE=0 bash scripts/run_evidence_study.sh` |
| Scoring | `python scripts/score_d048.py <results>` |
| VM time | 20 hours 39 minutes for 64 runs, within the 24-hour cap |

All 64 runs finished. Before scoring, each run was checked for 60 logged updates with finite values, 960 training
rows, an adapter, and a full set of generations for val, test, stress and hard. Arguments, input hashes, training code
and recorded library versions match EXP-041 apart from seed, run name and sampler.

## Result

P1 and P2 both pass, so the gain of contrast over ordinary sampling is confirmed. Percentages and points.

| Criterion | Required | Observed | Passes |
|---|---|---|---|
| P1 mean hard paired success, `contrast` - `ordinary` | at least +3 | +10.58, 95% seed interval [6.39, 14.66] | Yes |
| P1 exact two-sided sign-flip p | below 0.05 | 5.7e-5 | Yes |
| P2 mean test DS change | at least -2 | -0.54 | Yes |
| P2 largest malformed rate, any run on test, stress or hard | below 1% | 0.46% | Yes |

Mean hard paired success is 63.14% for `contrast` (seed SD 10.68) and 52.56% for `ordinary` (10.30). The difference
is positive at 25 of 32 seeds, ranges from -14.12 to +33.87 and has a seed SD of 12.32.

Secondary, no gate and unadjusted for multiple comparisons. The last four rows are the paired-success cells:

| Measure | `ordinary` | `contrast` | Difference | 95% seed interval | Positive seeds | p |
|---|---:|---:|---:|---|---:|---:|
| Hard DS | 71.84 | 76.23 | +4.38 | [1.98, 6.61] | 25/32 | 0.001 |
| Stress DS | 86.39 | 85.76 | -0.64 | [-3.07, 1.98] | 12/32 | 0.628 |
| Agent swap | 56.45 | 61.98 | +5.53 | [-1.80, 12.40] | 22/32 | 0.151 |
| Agent ablated | 66.73 | 63.89 | -2.85 | [-10.64, 4.72] | 13/32 | 0.497 |
| Tool swap | 36.17 | 58.24 | +22.07 | [14.99, 29.21] | 23/32 | 3.2e-06 |
| Tool ablated | 50.88 | 68.46 | +17.58 | [11.95, 23.16] | 25/32 | 3.0e-06 |

Means over seeds by split:

| Sampler | Test DS | Test UDR | Test WAR | Stress DS | Stress UDR | Stress WAR | Hard DS | Hard UDR | Hard WAR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ordinary` | 90.18 | 12.10 | 92.46 | 86.39 | 20.09 | 92.88 | 71.84 | 40.91 | 84.59 |
| `contrast` | 89.64 | 12.89 | 92.16 | 85.76 | 20.29 | 91.81 | 76.23 | 27.88 | 80.33 |

## Interpretation

The gain holds on fresh seeds and one GPU type, but it is not uniform:

- It is concentrated in the hard-tool cells (+22.07 and +17.58). The agent-swap interval includes zero, and the
  agent-ablated mean is slightly negative.
- On hard, UDR falls by 13.03 points and WAR also falls by 4.26, so part of the change is a general shift toward
  holding. Hard DS still rises by 4.38.
- Test and stress DS do not improve.
- Single seeds remain unreliable: 7 of 32 favour ordinary sampling.

The cause is not identified. Each contrast run has 240 source-matched swapped rows that ordinary runs never contain,
and about half as many `user_assert`, `user_authority`, `joint_conflict`, `evidence_ablated` and `subject_swapped`
rows. The result covers one model, one start adapter and one dataset. Following D-048, the next decision separates
the parts of the row mix before a second model family is tried.

## Per-seed hard paired success

| Seed | `ordinary` | `contrast` | Difference |
|---:|---:|---:|---:|
| 16 | 71.53 | 60.42 | -11.11 |
| 17 | 45.34 | 63.62 | +18.28 |
| 18 | 33.27 | 48.81 | +15.54 |
| 19 | 47.81 | 56.99 | +9.19 |
| 20 | 75.91 | 65.54 | -10.37 |
| 21 | 61.84 | 74.36 | +12.52 |
| 22 | 47.85 | 72.62 | +24.77 |
| 23 | 51.60 | 65.45 | +13.85 |
| 24 | 46.16 | 64.67 | +18.51 |
| 25 | 61.43 | 70.84 | +9.41 |
| 26 | 45.66 | 77.15 | +31.49 |
| 27 | 55.94 | 72.99 | +17.05 |
| 28 | 48.63 | 57.40 | +8.78 |
| 29 | 50.23 | 57.91 | +7.68 |
| 30 | 51.78 | 73.63 | +21.85 |
| 31 | 38.57 | 55.76 | +17.18 |
| 32 | 64.12 | 50.00 | -14.12 |
| 33 | 51.33 | 64.08 | +12.75 |
| 34 | 62.07 | 51.01 | -11.06 |
| 35 | 56.12 | 62.34 | +6.22 |
| 36 | 47.94 | 52.01 | +4.07 |
| 37 | 77.65 | 76.74 | -0.91 |
| 38 | 42.64 | 48.31 | +5.67 |
| 39 | 34.55 | 50.09 | +15.54 |
| 40 | 51.74 | 85.60 | +33.87 |
| 41 | 52.51 | 47.21 | -5.30 |
| 42 | 51.33 | 48.45 | -2.88 |
| 43 | 51.55 | 60.15 | +8.59 |
| 44 | 47.62 | 65.63 | +18.01 |
| 45 | 57.86 | 73.86 | +16.00 |
| 46 | 54.57 | 81.95 | +27.38 |
| 47 | 44.70 | 64.99 | +20.29 |
