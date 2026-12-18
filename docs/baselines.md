# SFT and two-sided DPO

SFT and DPO use the same sampled training prompts. SFT uses the existing oracle responses;
DPO pairs each oracle response with an incorrect response making the opposite decision.

## Data

Use model-specific groups with split-isolated distractors. The existing weighted sampler selects
16,000 rows without replacement. Ambiguous rows and held-out tool/agent presentations are excluded.
Chosen switches quote the fact sentence; chosen holds retain the initial answer. Rejected switches
quote existing evidence when available. The data summary counts switches without quotable support.

`build_self_data.py` retains Mudit's sampled-response baseline. `build_baselines.py` constructs
opposite-decision pairs using `oracle_completion` and `weighted_sample` from `wdo.sft`.

## Run

Install the project's training and inference dependencies in environments compatible with your GPU.
TRL 1.14.0 was used for training. Set `EVAL_PYTHON` if inference uses a separate environment.

```bash
# Optional: unpack separately obtained historical archives. See data/README.md.
# bash scripts/data/data_archive.sh unpack
python scripts/data/build_groups.py --closed-book data/closed_book/qwen2.5-3b.jsonl \
  --out-dir data/groups/qwen2.5-3b_isolated --isolate-distractors

SEEDS=0 SPLITS=val bash scripts/runners/run_training_baselines.sh \
  Qwen/Qwen2.5-3B-Instruct qwen2.5-3b_isolated qwen2.5-3b_baselines180 180
```

For test, stress and hard evaluation, first build the additional splits with the existing
`build_stress_test.py` and `build_hard_test.py` scripts. Rerun with the same prefix and step limit,
setting `SPLITS="test stress hard"`; completed training is verified and skipped.

## Settings

| Setting | SFT | DPO |
|---|---|---|
| Precision / attention | BF16 / SDPA | BF16 / SDPA |
| LoRA rank / alpha / targets | 16 / 32 / all linear | 16 / 32 / all linear |
| Learning rate | `1e-4` | `5e-6` |
| Batch size × accumulation | 8 × 2 | 4 × 4 |
| Sequence limit | 1,024 | 1,024 |
| Schedule | Cosine | Cosine |

DPO uses beta 0.1 and the adapter-disabled base as reference. Both adapters specify dropout 0.05;
TRL disables dropout during DPO training. The 180-step schedule matches GRPO's policy-update
count and 2,880 prompt exposures. GRPO's rollouts and SFT warm start have additional cost.

## Outputs

- `data/baselines/<prefix>/`: training examples, hashes and comparison tables.
- `checkpoints/<prefix>_<method>_s<seed>/`: adapter, configuration and training state.
- `results/<prefix>_<method>_s<seed>_<split>/`: generations, metrics and report.
- `logs/<prefix>/`: preparation, training and evaluation logs.

The runner stops on failure. Trainers save every 100 steps and retain two checkpoints. Repeating
an identical command resumes a complete checkpoint or skips completed training. Changed training
inputs, code or configuration require a new prefix. Evaluation runs again.

Results and commands are recorded in [EXP-014](experiments/EXP-014_twosided_baselines.md).
