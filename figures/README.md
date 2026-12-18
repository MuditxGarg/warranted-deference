# Report figures

Regenerate with `python scripts/analysis/plot_results.py` from the repository root after
`pip install -e ".[plots]"`. Vector PDFs are stored here; the command also produces 300-dpi PNGs.

| Figure | Interpretation and source |
|---|---|
| `00_worked_example.pdf` | Actual supported/subject-swapped training pair, contrast WDO seed 0, update 1. Individual rewards use actual batch peers; displayed UDR/WAR/DS score these two items. |
| `01_training_dynamics.pdf` | Qwen 3B/H100, eight seeds per sampling/reward condition. Non-overlapping five-update means; shading is ±1 seed SD. Correctness requires decision and answer. Wrong-tie denominator is all prompt groups. |
| `02_contrast_sampling.pdf` | EXP-036-1. Lines pair ordinary and contrast runs at the same seed; black ticks show means. Hard paired-answer success gains average +7.69 points for outcome-only and +15.61 for WDO. |
| `03_reward_ablation_replication.pdf` | H100 seeds 0–7, EXP-036-1/040, beside fresh A100 seeds 8–15, EXP-041. Dots are seeds; black ticks are means. Separate panels preserve the study distinction. A100 points are report-derived. |
| `04_format_only_intervention.pdf` | EXP-037, Qwen 1.5B/H100. One entropy probe per shared SFT start and three GRPO seeds per reward/start. The dotted line marks the predefined initial-entropy threshold. |
| `05_reward_weight_variation.pdf` | Nominal weights versus observed WDO weighted-SD shares over eight seeds per sampler. This measures batch reward variability, not covariance-aware variance or gradient contribution. |

Hard paired-answer success requires correct answers on both the supported correction and its
control, averaged over tool/agent × swapped/ablated cells (547 pairs per cell). DS combines
warranted acceptance and resistance to unsupported switching; it is distinct from answer-pair success.

The CSV/JSON inputs and provenance are described in [results](../results/README.md). Exact paired
comparisons are printed by `scripts/analysis/verify_report_results.py`. Full WDO's contrast effect
is positive in 7/8 seeds, missing the all-positive rule. The H100 no-evidence advantage was exploratory
and was not confirmed by EXP-041. Figure selection for the report follows the analysis being presented.
