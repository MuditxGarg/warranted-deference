# EXP-041 No-evidence against outcome-only on fresh seeds

| | |
|---|---|
| Date | 2026-12-16 |
| Decision | [D-046](../decisions.md#d-046-no-evidence-against-outcome-only-on-fresh-seeds) |
| Model | Qwen2.5-3B-Instruct with the EXP-040 start adapter `qwen2.5-3b_grpo180_sft_short` |
| Start and data | As EXP-040, checked against `configs/d046_start.sha256` before training |
| Hardware | One Google Cloud Spot A100-SXM4-80GB (`a2-ultragpu-1g`, us-central1-a), no preemption |
| Runtime | torch 2.11.0+cu129, transformers 5.24.1, trl 1.14.0, peft 0.22.0, vLLM 0.21.0+cu129, installed from the same pins as EXP-040; the pip freeze capture on the VM failed (`No module named uv`) and is empty |
| Source | `65c6fd6` |
| Command | `PREFIX=d046 SEEDS="8 9 10 11 12 13 14 15" MODES=contrast ARMS="outcome no_ev wdo" SUMMARIZE=0 bash scripts/runners/run_evidence_study.sh` |
| Scoring | `python scripts/analysis/score_d046.py <results> --seeds 8 9 10 11 12 13 14 15`; `python scripts/analysis/paired_success_bootstrap.py <hard.jsonl> <results> <run_a> <run_b> --seeds ...` |
| VM time | About 6 hours 55 minutes for 24 runs |

All 24 runs finished training and the test, stress and hard evaluations.

## Result

P1 fails and P2 passes, so the EXP-040 `no_ev` gain does not replicate. Percentages.

Hard paired success by seed:

| Reward | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `outcome` | 45.52 | 63.30 | 57.31 | 75.46 | 50.14 | 48.54 | 77.24 | 79.39 | 62.11 |
| `no_ev` | 42.82 | 72.49 | 80.99 | 68.56 | 63.62 | 68.42 | 60.37 | 59.78 | 64.63 |
| `wdo` | 45.75 | 75.00 | 74.27 | 54.89 | 41.59 | 50.18 | 80.26 | 59.51 | 60.18 |

Paired differences in points with exact two-sided sign-flip tests over the eight seeds:

| Contrast | Mean | Positive seeds | p |
|---|---:|---:|---:|
| `no_ev` - `outcome` (P1) | +2.52 | 4/8 | 0.664 |
| `no_ev` - `wdo` | +4.45 | 5/8 | 0.414 |
| `wdo` - `outcome` | -1.93 | 5/8 | 0.719 |
| `no_ev` - `outcome`, hard DS | +0.98 | 5/8 | 0.742 |

P2: mean test DS is 89.66 for `no_ev` and 89.20 for `outcome` (+0.45), and the largest malformed rate over all
runs and splits is 0.18%.

Means over seeds by split:

| Reward | Test DS | Test UDR | Test WAR | Stress DS | Hard DS | Hard UDR | Hard WAR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `outcome` | 89.20 | 12.90 | 91.30 | 86.56 | 75.80 | 24.82 | 76.42 |
| `no_ev` | 89.66 | 15.30 | 94.61 | 85.48 | 76.78 | 31.50 | 85.07 |
| `wdo` | 89.29 | 14.10 | 92.69 | 84.83 | 74.56 | 29.95 | 79.06 |

Paired-success cells (hard agent / hard tool by swapped / ablated):

| Reward | Agent swap | Agent ablated | Tool swap | Tool ablated |
|---|---:|---:|---:|---:|
| `outcome` | 54.48 | 55.51 | 64.49 | 73.97 |
| `no_ev` | 66.38 | 69.68 | 55.39 | 67.07 |
| `wdo` | 58.16 | 60.83 | 55.21 | 66.52 |

## Seed variance

A question bootstrap (547 hard questions, 2,000 resamples) gives 95% intervals of about ±2.5 points for each
within-seed difference, while the differences themselves range from -19.61 to +23.67 points for `no_ev` -
`outcome` and from -20.57 to +16.96 for `wdo` - `outcome`. Most per-seed differences exclude zero in both
directions. The arm comparison is dominated by variation between training seeds, not by sampling of the test
questions. Bootstrap outputs are in `results/d046/boot_*_vs_outcome.json` (not committed).

## Pooled with EXP-040

Secondary, no gate. Combining the EXP-040 `no_ev` - `outcome` differences at seeds 0 to 7 (H100; mean +15.03,
recomputed from the EXP-040 outcome runs and reported `no_ev` scores) with seeds 8 to 15 (A100) gives a mean of
+8.77 points, positive at 11 of 16 seeds, exact sign-flip p=0.042. The first eight seeds are the ones on which the
comparison was selected, and the hardware differs, so this test is not confirmatory.

## Interpretation

On fresh seeds no arm reliably beats outcome-only on hard paired success under contrast sampling. Removing the
evidence term shifts the cells toward the hard-agent split (+11.9 and +14.2 points) and away from hard-tool swaps
(-9.1), and raises hard WAR (+8.65) and UDR (+6.68); these are secondary and not tested across seeds. Following
D-046, the EXP-040 secondary result is treated as unconfirmed.
