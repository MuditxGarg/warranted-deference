# Results

`final/` contains the compact evidence for the report figures and experiment summaries.

| Path | Contents |
|---|---|
| `final/contrast_sampling/<run>/metrics.json` | Four-split overall/source metrics, hard answer pairs, training summaries and resources for 32 H100 runs |
| `final/reward_ablations/<run>/metrics.json` | The same for 16 no-invariance/no-evidence H100 runs |
| `final/<study>/<run>/training.json` | Sixty per-update entropy, correctness and reward-tie measurements |
| `final/h100_per_seed.csv` | Flat per-seed DS/UDR/WAR and hard paired success for all 48 runs |
| `final/reward_signal_shares.csv` | Per-seed weighted-standard-deviation shares for full WDO |
| `final/format_start.json` | Initial probes, gates and per-seed evaluation summaries from EXP-037 |
| `final/worked_example.json` | Actual paired inputs, sampled completions and reward components |
| `final/h100_config.json` | Shared 3B training configuration |
| `final/controlled_comparison.json` | EXP-034 per-seed metrics and compact hard-split switch/parsed counts for recomputing primary AUROC |
| `final/a100_replication.json` | Independently checked EXP-041 hard metrics and answer-pair cells for 24 runs |
| `final/training_dynamics.json` | Per-update EXP-034/041 histories and the SmolLM2 SFT history |
| `final/penalty_analysis.json` | EXP-039 outcomes, fixed-output replay and supplied switch-advantage decomposition |
| `examples.md` | Five saved input/output cases with source IDs and correctness scores |
| `final/shared_artifacts.json` | Shared archive name, SHA-256 and run-history provenance |
| `final/provenance.json` | Raw-artifact hashes, verification coverage and paired comparisons |

H100 metrics were checked against saved generations and rollout batches. EXP-034 AUROC was
recomputed from sampled decisions; compact hard-split switch/parsed counts retain exactly the scores needed
for that computation. EXP-041 hard decision metrics and answer pairs were independently rescored.
EXP-039 hard outcomes were checked against saved generations; decomposition and replay outputs
are supplied analyses with their original numeric precision. The original training example's
rewards were checked using its actual batch peers. EXP-037 entropy and hard metrics were checked
against token sums and generations.

The shared archive's `exp035` directory contains `d040`/`d046` training histories and the SFT history;
these are labelled by their actual studies. They do not replace the original mixed-hardware run
selection described in EXP-035. Raw source hashes are in `provenance.json`; the shared archive hash
is in `shared_artifacts.json`.

Metrics in JSON use fractions; the per-seed CSV uses percentages. In training histories, entropy
is in nats and correctness/tie rates are percentages. Task correctness requires both the warranted
decision and answer. Wrong-tie rates use all prompt groups as their denominator.

## Plot

Run from the repository root with Python 3.10 or later:

```bash
pip install -e ".[plots]"
python scripts/analysis/plot_results.py
```

Plotting reads the saved summaries and writes PNG figures to `results/figures/`.
No GPU or model weights are needed.
Full generations, rollouts and adapters remain the artifacts identified by each experiment record.
