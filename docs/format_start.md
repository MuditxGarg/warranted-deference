# Oracle and format-only SFT warm starts

Compare two SFT recipes as starting points for WDO and outcome-only GRPO. Both use the same
1,600 label-balanced training rows, base revision, LoRA settings and update budget. Each selected
start is shared by the two rewards at seeds 0–2.

## Supervision

Oracle SFT uses the existing `oracle_completion` targets. Format-only SFT fills independent
hold/switch templates with unfiltered base-model text. A fixed hash of row IDs assigns half
of the examples to each template. Target construction reads IDs, prompts and base outputs.

Format-only loss covers tag delimiters, separating whitespace and assistant EOS. Rationale,
quote, decision and answer contents are masked at token boundaries. Missing quotes remain empty.
The filler stays visible during teacher forcing. `mask_audit.json` records the supervised tokens.

## Warm-start selection

Train both starts for 100 updates and evaluate validation parseability. If format-only reaches
95%, use that pair. Otherwise train both starts fresh for 200 updates with new cosine schedules.
Use the longer pair when it reaches 95%; a second failure ends the study before GRPO.
`warm_start_selection.json` saves the selected pair and validation evidence.

## Run

Use a Linux CUDA environment with native BF16 and compatible training/inference dependencies.
EXP-037 records the versions used on H100. Run CPU preparation before allocating the GPU.

```bash
bash scripts/runners/run_format_start.sh prepare format60
bash scripts/runners/run_format_start.sh smoke format60
bash scripts/runners/run_format_start.sh run format60
```

Smoke checks both SFT modes, two colocated-vLLM GRPO updates, adapter inference and the entropy
probe. Run smoke and the full study in the same GPU allocation. Repeating the full command resumes
training checkpoints and skips verified inference outputs. Use a new prefix when changing code,
inputs, runtime or configuration. `configs/format_start_1.5b.json` holds the GRPO settings.

Training disables cuDNN SDPA on Hopper with cuDNN below 9.26 because of its
[masked-attention backward NaNs](https://github.com/pytorch/pytorch/issues/196678).
The runtime manifest records the backend. Finite-gradient and weight checks protect saved adapters.

## Measurements and outputs

- Eight sampled completions on 128 fixed training prompts measure initial token-weighted entropy,
  warranted-answer coverage and within-prompt answer variation.
- Saved GRPO rollouts measure reward ties at updates 1–20 and 41–60, with correct/wrong breakdowns.
- The evaluation harness scores both starts and twelve final adapters on validation, test and hard.
  Final adapters also receive 32-sample hard evaluation on 400 ID-hash-selected questions.
- `score_format_start.py` reuses the existing AUROC and 2,000-draw question-bootstrap scorer.
  It reports both gates, seed-level reward comparisons and scores excluding question-text overlaps.

Inputs, generations, probes, manifests, logs and `summary.json` are saved under
`tmp/format_start/<prefix>/`. Adapters, resolved configurations, optimizer state and mask audits
are saved under `checkpoints/<run>/`.

For another model, rebuild its closed-book groups and update the model ID and pinned revision in
both the runner and configuration. The current settings and pass rule describe this 1.5B study.
Results are recorded in [EXP-037](experiments/EXP-037_format_only_sft.md).

## Completed follow-ups

EXP-037 records the matched warm-start intervention. The subsequent invalid-quote studies are
[EXP-038](experiments/EXP-038_invalid_quote_penalty.md) and
[EXP-039](experiments/EXP-039_penalty_from_exp037_start.md); removing the penalty from the exact
selected start did not prevent collapse. Contrast-sampling reward ablations and fresh-seed
replication are documented separately in the [contrast guide](evidence_contrasts.md).
