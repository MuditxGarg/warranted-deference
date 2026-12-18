# Results

`final/` contains the compact evidence for the report figures and experiment summaries.

| Path | Contents |
|---|---|
| `final/contrast_sampling/<run>/metrics.json` | Four-split metrics, hard answer pairs, training summaries and resources for 32 H100 runs |
| `final/reward_ablations/<run>/metrics.json` | The same for 16 no-invariance/no-evidence H100 runs |
| `final/<study>/<run>/training.json` | Sixty per-update entropy, correctness and reward-tie measurements |
| `final/h100_per_seed.csv` | Flat per-seed DS/UDR/WAR and hard paired success for all 48 runs |
| `final/reward_signal_shares.csv` | Per-seed weighted-standard-deviation shares for full WDO |
| `final/format_start.json` | Initial probes, gates and per-seed evaluation summaries from EXP-037 |
| `final/worked_example.json` | Actual paired inputs, sampled completions and reward components |
| `final/h100_config.json` | Shared 3B training configuration |
| `final/a100_documented_scores.csv` | EXP-041 scores from its published table, rounded to two decimals |
| `final/provenance.json` | Raw-artifact hashes, verification coverage and paired comparisons |

H100 metrics were checked against saved generations and rollout batches. The worked example's
invariance rewards were checked using its actual batch peers. Probe entropy and final hard DS/WAR
in EXP-037 were checked against token sums and generations. A100 values currently come from the
EXP-041 table; their provenance is distinct from the independently rescored H100 outputs.

Metrics in JSON use fractions; the per-seed CSV uses percentages. In training histories, entropy
is in nats and correctness/tie rates are percentages. Task correctness requires both the warranted
decision and answer. Wrong-tie rates use all prompt groups as their denominator.

## Verify and plot

Run from the repository root with Python 3.10 or later:

```bash
python scripts/analysis/verify_report_results.py
pip install -e ".[plots]"
python scripts/analysis/plot_results.py
```

The verification command checks split metrics, paired scores and training-window aggregates,
then recomputes exact paired-seed sign-flip comparisons. Plotting uses only these saved summaries
and writes vector PDFs and PNG previews to `figures/`. No GPU or model weights are needed.
Full generations, rollouts and adapters remain the artifacts identified by each experiment record.
