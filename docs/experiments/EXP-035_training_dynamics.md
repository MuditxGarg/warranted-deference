# EXP-035 Training dynamics of the GRPO runs (D-041)

Decision D-041, descriptive, no thresholds. Command: `python scripts/analysis/analyze_training.py <train logs>` on the
per-step logs of the finished 60-update runs. Runs: SmolLM2 WDO 12 (seeds 0 to 2, `s1c`, 3 to 10), outcome-only
11, no_ev 3; Qwen WDO 2, outcome-only 3, no_ev 2. Left out: Qwen seed 0 runs and several variant runs whose logs
have other names or 30 updates, and the SFT log (different format; read by hand). Mixed hardware, as in EXP-029.

## Policy entropy and signal (mean over updates 1 to 10, then 51 to 60)

| Run group | Entropy | Groups with zero reward variance | Within-group reward std | Gradient norm |
|---|---|---|---|---|
| SmolLM2 WDO | 0.020 → 0.008 | 0.58 → 0.83 | 0.64 → 0.59 | 0.120 → 0.088 |
| SmolLM2 outcome-only | 0.021 → 0.010 | 0.66 → 0.88 | 0.44 → 0.41 | 0.105 → 0.065 |
| SmolLM2 no_ev | 0.021 → 0.011 | 0.60 → 0.86 | 0.46 → 0.40 | 0.117 → 0.095 |
| Qwen WDO | 0.018 → 0.009 | 0.66 → 0.86 | 0.55 → 0.48 | 0.170 → 0.258 |
| Qwen outcome-only | 0.016 → 0.013 | 0.71 → 0.92 | 0.36 → 0.35 | 0.158 → 0.176 |
| Qwen no_ev | 0.018 → 0.010 | 0.68 → 0.94 | 0.39 → 0.36 | 0.164 → 0.165 |

The SFT stage (SmolLM2) takes the policy from entropy 0.75 and token accuracy 0.82 at the first logged step to
entropy 0.021 and accuracy 0.993 at the end. GRPO therefore starts from a near-deterministic policy.

## Reward by term

SmolLM2 WDO: decision reward 0.72 → 0.77, evidence 0.38 → 0.47, invariance -0.083 → -0.015. SmolLM2 outcome-only:
decision 0.71 → 0.77. Completion length is unchanged (about 55 tokens). Clip ratio is 0 throughout.

Share of the summed weighted reward standard deviation (the nominal weights are 1.0, 0.5, 0.2 and 0.1):

| Run group | Decision | Evidence | Invariance | Format |
|---|---|---|---|---|
| SmolLM2 WDO | 0.60 | 0.37 | 0.03 | 0.002 |
| Qwen WDO | 0.55 | 0.40 | 0.05 | 0.000 |
| SmolLM2 no_ev | 0.95 | 0 | 0.05 | 0.002 |

## Observations

- Between 58 and 71 percent of groups carry no reward variance in the first ten updates, and 83 to 94 percent in
  the last ten. Those groups give zero advantage, so most of the late updates have no learning signal.
- The decision reward rises by about 0.05 in 60 updates for every arm, WDO included.
- Evidence weight 0.5 gives the evidence term about 37 to 40 percent of the reward variance, while weight 0.2
  gives the invariance term 3 to 5 percent. The invariance term improves (-0.083 to -0.015) but contributes little
  gradient. The format term carries almost none.
- The weight sweep of D-017 covered only the invariance weight and had no valid result; the weights 0.5 and 0.1
  were set by the rule in the code (evidence below decision) and were not tuned.
- Nothing here separates the arms; it describes why all three move little from the warm start.

## Limitations

Descriptive and exploratory. Logs average over groups, so zero-variance groups cannot be broken down by question
type. No causal test (for example a higher sampling temperature) was run.
