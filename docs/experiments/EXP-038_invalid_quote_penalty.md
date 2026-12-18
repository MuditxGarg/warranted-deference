# EXP-038 Invalid-quote penalty on the format-only start

| | |
|---|---|
| Date | 2026-12-14 |
| Decision | [D-044](../decisions.md#d-044-invalid-quote-penalty-on-the-format-only-start), with its amendment |
| Model | Qwen2.5-1.5B-Instruct, revision `989aa79` |
| Hardware | One Google Cloud Spot A100-SXM4-80GB (`a2-ultragpu-1g`, us-central1-c) |
| Runtime | Python 3.12.16; PyTorch 2.11.0+cu129; Transformers 5.24.1; TRL 1.14.0; PEFT 0.22.0; vLLM 0.21.0+cu129; datasets 5.2.0; accelerate 1.16.0; `VLLM_USE_FLASHINFER_SAMPLER=0` |
| Source | `19504e5` (prefix `d044b`), `ccfc855` (prefix `d044c`) |
| Command | `STARTS=format ARMS="wdo_q0 wdo outcome" bash scripts/runners/run_format_start.sh run <prefix>`, with `SFT_ATTEMPTS="100 200 300"` for `d044c` |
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

## Repeat scoring

To separate training variation from evaluation variation, each saved format-only adapter was scored twice more
on the same validation rows with greedy decoding on an RTX 4080 Laptop GPU (vLLM 0.31.0, PyTorch 2.13.0,
Transformers 5.17.0, PEFT 0.21.3; `scripts/evaluation/evaluate.py`, batch size 128). Validation parseability:

| Adapter | Cloud gate | Local repeat 1 | Local repeat 2 |
|---|---:|---:|---:|
| `d044b` 100 updates | 27.8% | 30.6% | 25.9% |
| `d044b` 200 updates | 88.7% | 85.9% | 88.1% |
| `d044c` 100 updates | 84.5% | 86.0% | 87.0% |
| `d044c` 200 updates | 68.9% | 67.2% | 67.9% |
| `d044c` 300 updates | 81.7% | 81.9% | 81.0% |

Scoring the same adapter again moves parseability by 0.1 to 4.7 points, while adapters trained with identical
settings differ by up to 57 points. Most of the variation therefore comes from training. The evaluation noise is
still large next to a 95% threshold: a start measured at 96.3% could score a few points lower on a repeat.

## Limitations

- Two training repeats on one GPU type; the training-side source (nondeterministic GPU kernels or data order) was
  not isolated. The local repeats used a different library stack from the gate.
- The penalty hypothesis from D-044 remains untested.
