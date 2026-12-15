# EXP-038 Invalid-quote penalty on the format-only start

| | |
|---|---|
| Date | 2026-12-14 |
| Decision | [D-044](../decisions.md#d-044-invalid-quote-penalty-on-the-format-only-start), with its amendment |
| Model | Qwen2.5-1.5B-Instruct, revision `989aa79` |
| Hardware | One Google Cloud Spot A100-SXM4-80GB (`a2-ultragpu-1g`, us-central1-c) |
| Runtime | Python 3.12.16; PyTorch 2.11.0+cu129; Transformers 5.24.1; TRL 1.14.0; PEFT 0.22.0; vLLM 0.21.0+cu129; datasets 5.2.0; accelerate 1.16.0; `VLLM_USE_FLASHINFER_SAMPLER=0` |
| Source | `19504e5` (prefix `d044b`), `ccfc855` (prefix `d044c`) |
| Command | `STARTS=format ARMS="wdo_q0 wdo outcome" bash scripts/run_format_start.sh run <prefix>`, with `SFT_ATTEMPTS="100 200 300"` for `d044c` |
| VM time | About 95 minutes |

## Result

The study stopped at the warm-start gate both times, so no GRPO run was trained and the penalty question is not
answered. Format-only validation parseability (1,445 validation rows; the oracle start parsed all 1,445 at every
attempt):

| Attempt | 100 updates | 200 updates | 300 updates | Gate (95%) |
|---|---:|---:|---:|---|
| `d044b` | 27.8% (402) | 88.7% (1,281) | not run | Fail |
| `d044c` | 84.5% (1,221) | 68.9% (996) | 81.7% (1,180) | Fail |
| EXP-037, H100 | 12.0% | 96.3% | not run | Pass at 200 |

Both prefixes used the same commit content for the SFT stage, data, seed, GPU type and library versions.

## Observations

- Repeating the format-only SFT recipe under identical settings changed validation parseability by up to 57 points
  at 100 updates (27.8% against 84.5%) and 20 points at 200 updates (88.7% against 68.9%).
- Parseability does not rise with training length: in `d044c` it falls from 100 to 200 updates and rises again
  at 300.
- The EXP-037 start passed the 95% gate by 1.3 points. In view of the spread here, that start is one draw from
  a wide distribution, and conclusions drawn from it may not carry over to another start trained the same way.
- Only the format-only start is unstable; the oracle start parses every row.

## Limitations

- Two repeats on one GPU type. The source of the variation (GPU nondeterminism in training or in batched greedy
  evaluation) was not isolated.
- The penalty hypothesis from D-044 remains untested.
