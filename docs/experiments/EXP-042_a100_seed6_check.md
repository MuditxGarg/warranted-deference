# EXP-042 A100 check at EXP-040 seed 6

| | |
|---|---|
| Date | 2026-12-16 |
| Decision | [D-047](../decisions.md#d-047-a100-check-at-a-fixed-h100-seed) |
| Model | Qwen2.5-3B-Instruct with the EXP-040 start adapter `qwen2.5-3b_grpo180_sft_short` |
| Start and data | As EXP-040, checked against `configs/d046_start.sha256` before training |
| Hardware | One Google Cloud Spot A100-SXM4-80GB (`a2-ultragpu-1g`, us-central1-c), no preemption |
| Runtime | torch 2.11.0+cu129, vLLM 0.21.0+cu129, transformers 5.24.1, trl 1.14.0, peft 0.22.0; the pip freeze matches the EXP-040 H100 freeze except for packages outside the training path (anthropic, openai, multidict, markdown-it-py) |
| Source | `65c6fd6`; training and reward code for `outcome` and `no_ev` is unchanged from the EXP-040 branch |
| Command | `PREFIX=d047 SEEDS="6" MODES=contrast ARMS="outcome no_ev" SUMMARIZE=0 bash scripts/runners/run_evidence_study.sh` |
| VM time | About 35 minutes for two runs |

## Result

Not reproduced. Hard paired success at seed 6, percentages:

| Reward | H100 (EXP-036-1, EXP-040) | A100 (this run) | Change |
|---|---:|---:|---:|
| `outcome` | 51.69 | 79.98 | +28.29 |
| `no_ev` | 84.23 | 60.05 | -24.18 |
| `no_ev` - `outcome` | +32.54 | -19.93 | |

The A100 difference has a 95% question-bootstrap interval of [-22.58, -17.23] (547 questions, 2,000 resamples).
Both arms differ from their H100 value by more than 15 points, and d is below +10, so both "not reproduced"
conditions of D-047 hold.

## Interpretation

With the same code, seed, start, data and library versions, the two runs reverse their order. One seed cannot
separate a GPU effect from run-to-run nondeterminism in vLLM generation and bf16 training, so this does not show
that A100 favors `outcome`. It does show that a fixed seed does not fix the trained policy across these setups:
the same seed index gave differences of +32.54 and -19.93 points, so per-seed results behave like draws from a
wide distribution. This is consistent with EXP-041, where between-seed differences spanned -19.61 to +23.67
points.

Following D-047, the H100 and A100 studies are reported separately and the 16-seed pool in EXP-041 is treated as
confounded. Arm comparisons in this setting need many more runs per arm than eight to detect differences of a
few points.
