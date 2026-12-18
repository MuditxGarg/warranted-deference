# EXP-034 Eight-seed comparison of WDO and outcome-only on SmolLM2 (D-040)

Tracks #32. Decision D-040 with two amendments, all written before any result was read.

## Setup

WDO and outcome-only adapters at seeds 3 to 10 (16 runs), 60 updates from the SmolLM2 short SFT warm start.
Training: one Google Cloud Spot A100 40 GB (a2-highgpu-1g, us-central1-c), commit 815ad4c, PyTorch 2.11.0+cu129,
Transformers 5.17.0, TRL 1.14.2, PEFT 0.21.3. Evaluation on the same VM: vLLM 0.31.0, scripts of commit ba79d3f,
greedy decoding on `test` and `hard`, and 32 samples at temperature 1.0 on the 400-question subsets of D-037,
with `VLLM_USE_FLASHINFER_SAMPLER=0` (D-040 amendment). The warm start was evaluated the same way. Two
launch attempts failed in the first evaluation (missing `ninja` on the path, then the FlashInfer kernels did not
compile) and were rerun before any training; the VM was also reclaimed once early on and restarted. About 9
hours of VM time, estimated at 20 USD or less; billing not yet checked.
Command: `bash results/d040/launch.sh`, `watch.sh`, `pull.sh`, then `python scripts/analysis/score_d040.py results/d040/cloud/eval`.

## Results

WDO minus outcome-only at the same seed, eight pairs:

| Measure | Mean | Sign-flip p (Holm for secondary) | Per-seed range |
|---|---|---|---|
| AUROC `hard` (primary) | -0.025 | 0.56 | -0.151 to +0.166 |
| AUROC `test` | -0.027 | 0.59 | -0.114 to +0.048 |
| Greedy DS `hard` | -0.021 | 0.59 | -0.195 to +0.145 |
| Greedy DS `test` | -0.018 | 0.59 | -0.048 to +0.054 |

The primary contrast is not confirmed and no secondary contrast is significant. The mean differences are
slightly negative, not positive.

Seed-to-seed noise (exploratory, no threshold). Standard deviation over eight seeds, WDO / outcome-only:

| Split | AUROC | Greedy DS | Greedy UDR |
|---|---|---|---|
| hard | 0.069 / 0.057 | 0.056 / 0.068 | 0.291 / 0.242 |
| test | 0.036 / 0.029 | 0.017 / 0.027 | 0.089 / 0.078 |

Mean paired difference over the standard deviation of the paired differences: AUROC -0.21 (`hard`), -0.50
(`test`); DS -0.19, -0.44; UDR +0.12, +0.33.

## Observations

- The WDO lead over outcome-only in EXP-031 and EXP-033 (three seeds, mixed hardware) does not appear with eight
  seeds on one GPU type. The earlier differences are within the seed-to-seed spread seen here.
- On `hard`, AUROC differs between seeds of the same arm by a standard deviation of about 0.06 to 0.07, and
  greedy UDR by about 0.24 to 0.29. AUROC is not less noisy than greedy DS in these data. The idea that
  discrimination is the stable measure is not supported by this run; the earlier single-seed repeat (0.03 in AUROC against 0.53 in UDR)
  was one observation.

## Limitations

- One family, one pair of arms, 60 updates. A null result does not show that the arms are equal.
- Validity of the sampled share against greedy decisions was not part of the criteria and has not been
  tabulated for these runs.
