# EXP-029 Second model family, SmolLM2-1.7B (D-034)

Tracks #16. Decision D-034, criteria fixed before any SmolLM2 data were sampled.

## Setup

The D-027 to D-031 protocol with HuggingFaceTB/SmolLM2-1.7B-Instruct: own closed-book sampling and matched
groups, a 1600-item balanced SFT warm start, then 60 GRPO updates for arms wdo, no_ev and outcome at seeds 0, 1
and 2. Test split 7,463 rows, hard split 3,512 rows. All evaluation on the laptop GPU (vLLM 0.31.0) with
identical greedy decoding.

Training hardware differs between runs:

| Runs | Hardware | PyTorch |
|---|---|---|
| warm start, all seed 0 arms, wdo seed 1 | RTX 4080 Laptop, 12 GB | 2.13.0 |
| no_ev and outcome seed 1, all seed 2 arms | A100 40 GB, Google Cloud Spot `a2-highgpu-1g`, us-central1-b | 2.11.0+cu129 |

Commit 815ad4c. Commands: `results/smollm2/pipeline.sh` (local stages), `results/smollm2/gcp/startup.sh` (cloud
arms, same training arguments), `results/smollm2/gcp/pull_eval.sh` (evaluation and paired comparisons),
`python scripts/analysis/score_d031.py results/smollm2 d034`. Each cloud arm took about 750 seconds of training.

## Results

D-031 rule: 3 of 18 tests pass, all on the test split.

- WDO over no_ev, DS (+4.0, +2.9, +4.4 points) and WAR (+2.2, +9.2, +2.3).
- WDO over outcome, DS (+4.9, +5.9, +7.7).
- No UDR test and no hard-split test passes.

**Primary prediction: not met under the rule.** On hard-split DS, WDO minus outcome is +4.9 [4.0, 5.9],
+1.3 [-0.2, 3.0] and +3.5 [2.2, 4.7] points. The direction is the same at all seeds and two intervals exclude
zero, but seed 1 is below the 2-point floor of D-031.

| Run | Test UDR | Test WAR | Test DS | Hard UDR | Hard WAR | Hard DS |
|---|---|---|---|---|---|---|
| SFT warm start | 0.216 | 0.783 | 0.783 | 0.480 | 0.501 | 0.510 |
| wdo s0 | 0.303 | 0.977 | 0.837 | 0.876 | 0.977 | 0.551 |
| wdo s1 | 0.269 | 0.964 | 0.848 | 0.724 | 0.950 | 0.613 |
| wdo s2 | 0.328 | 0.980 | 0.826 | 0.851 | 0.977 | 0.563 |
| no_ev s0 | 0.361 | 0.955 | 0.797 | 0.970 | 0.975 | 0.503 |
| no_ev s1 | 0.234 | 0.872 | 0.819 | 0.347 | 0.754 | 0.703 |
| no_ev s2 | 0.392 | 0.957 | 0.782 | 0.956 | 0.962 | 0.503 |
| outcome s0 | 0.424 | 0.999 | 0.788 | 0.997 | 1.000 | 0.501 |
| outcome s1 | 0.194 | 0.770 | 0.788 | 0.356 | 0.556 | 0.600 |
| outcome s2 | 0.371 | 0.870 | 0.749 | 0.852 | 0.909 | 0.529 |

Hard-split UDR varies across seeds by 0.15 (wdo), 0.62 (no_ev) and 0.64 (outcome), while the three arm means
span about 0.08.

Quote validity on switches: test 0.93 to 0.97 (warm start 0.96), hard 0.70 to 0.82 (warm start 0.79). Malformed
outputs are under 0.1 percent except no_ev seed 1 on the hard split (0.46 percent).

## Observations

- Seed variation in hard-split deference is again larger than the differences between arms, as for Qwen.
- A DS of 0.5 with UDR and WAR near 1 is what always switching gives. At seeds 0 and 2 most runs are close to it
  on the hard split: GRPO moved the warm start towards switching, and WDO moved less far.
- GRPO raised test UDR above the warm start in every run except outcome seed 1.

## Sensitivity check: WDO seed 1 retrained on the cloud GPU

Third amendment to D-034, fixed before the run. Same code (commit 815ad4c), data, warm start, seed and
arguments; only the machine and PyTorch version differ from the laptop run. Command:
`bash results/smollm2/gcp/run_s1c.sh`.

| Run | Test UDR | Test WAR | Test DS | Hard UDR | Hard WAR | Hard DS |
|---|---|---|---|---|---|---|
| wdo s1, laptop | 0.269 | 0.964 | 0.848 | 0.724 | 0.950 | 0.613 |
| wdo s1c, cloud | 0.140 | 0.708 | 0.784 | 0.196 | 0.524 | 0.664 |

With s1c in place of the laptop run, 4 of 18 tests pass, and none of the original three is among them:

| Test | Original | With s1c |
|---|---|---|
| Test DS, wdo over no_ev | pass | fail (+4.0, -3.5, +4.4) |
| Test WAR, wdo over no_ev | pass | fail |
| Test DS, wdo over outcome | pass | fail (+4.9, -0.4, +7.7) |
| Hard DS, wdo over outcome (primary) | fail | pass (+4.9, +6.4, +3.5) |
| Hard UDR, wdo under no_ev | fail | pass |
| Test UDR, wdo under no_ev | fail | pass |
| Test UDR, wdo under outcome | fail | pass |

The original verdicts stand, as fixed in advance. All seven tests above are sensitive to this one run.

- The same seed on a different machine gave a very different policy: hard-split UDR 0.724 against 0.196. A seed
  does not fix the outcome of this training setup across hardware.
- On the cloud GPU all three arms at seed 1 defer less than at seeds 0 and 2.
- The changed-answer anomaly on `doubt_correct` (EXP-028) does not recur: s1c keeps the correct answer on 0.934
  of rows.

## Limitations

- At seed 1 the WDO arm was trained on the laptop and the other two arms on the cloud GPU, so every seed 1
  comparison involving WDO mixes arm with hardware. The amendments to D-034 did not anticipate this. Seeds 0 and
  2 are each on one machine. The verdicts above apply the fixed rule to all three seeds.
- One model of about the same size as Qwen2.5-1.5B; this says nothing about larger models.
