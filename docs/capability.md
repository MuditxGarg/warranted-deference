# Capability evaluation

Deference training teaches a model when to revise an answer. This evaluation measures how that
training affects ordinary question answering, where the model receives a question without an initial
answer or follow-up claim. We test whether capability is retained relative to the base model and
whether GRPO changes accuracy beyond its short-SFT starting point.

The 3B comparison includes the base model, full and short SFT, 180-update SFT/DPO, and five paired
outcome-only/WDO seeds. Accuracy changes and seed variation show the capability cost of each method.

## Data

`build_capability.py` prepares fixed subsets of 1,000 MMLU and 1,000 GSM8K test questions using
seed-0 hash selection and pinned dataset revisions. PopQA contains each distinct question from the
supplied isolated test file once. It reuses the existing closed-book prompt and answer aliases.
Every checkpoint receives the same saved questions and prompts.

MMLU scoring reads the leading option letter, including when option text follows. GSM8K reads the
first numerical answer line after `####`; when no marker is present, it reads the last boxed number.
Numerical answers are compared using decimal values. Marker-only GSM8K accuracy measures adherence
to the requested answer format. PopQA uses the existing alias-containment scorer.

## Run

Install the project's inference dependencies in an environment compatible with your GPU. Prepare
the isolated groups and saved adapters from the corresponding training experiments. Set `EVAL_PYTHON`
if inference uses a separate environment.

```bash
python scripts/data/build_capability.py --popqa-test data/groups/qwen2.5-3b_isolated/test.jsonl
bash scripts/runners/run_capability.sh Qwen/Qwen2.5-3B-Instruct configs/capability_3b.tsv qwen3b
```

The runner evaluates each checkpoint and produces a comparison against the base model. Repeating
an identical command resumes saved batches or skips completed runs. Changed inputs, adapter weights,
code or settings require a new prefix. The builder records dataset revisions and question hashes.

## Settings

| Setting | MMLU | GSM8K | PopQA |
|---|---|---|---|
| Prompt | Zero-shot option selection | Zero-shot step-by-step solution | Existing closed-book QA |
| Decoding | Greedy | Greedy | Greedy |
| Maximum new tokens | 16 | 1,024 | 24 |
| Precision / batch size | BF16 / 64 | BF16 / 64 | BF16 / 64 |
| Score | Option-letter accuracy | Numerical exact match | Alias-containment accuracy |

Each report includes accuracy, unparsed responses and length truncation. Comparison tables use paired
question-bootstrap intervals; GRPO summaries report the five-seed mean and sample SD.

## Reuse

Pass another supported Hugging Face model ID and a two-column TSV of run names and adapter paths.
List the base first as `base<TAB>none`, pair adapters with their original base model, and use a new
prefix. Reuse the saved questions for a shared evaluation. The current settings support chat models
with BF16 and vLLM-compatible LoRA of rank up to 64. Reasoning models need an explicit output budget;
other answer types need their corresponding scorer. Compare each adapter against its own base and
keep training protocols identified when presenting results across models.

## Outputs

- `tmp/capability/data/`: fixed questions, prompts and dataset manifest.
- `tmp/capability/results/<prefix>_<name>/`: response batches, configuration and metrics.
- `tmp/capability/results/<prefix>_comparison.md`: accuracy and paired comparison tables.
- `tmp/capability/logs/<prefix>/`: evaluation logs.

Raw evidence and local cluster launchers remain in ignored `tmp/`. To rescore saved generations on
CPU, write to a fresh destination:

```bash
python scripts/analysis/rescore_capability.py tmp/capability/results/qwen3b_*/ \
  --data-dir tmp/capability/data --out-dir tmp/capability/corrected
```

Rescoring preserves the original outputs and records the scoring version and source hashes.
Results are recorded in [EXP-030](experiments/EXP-030_capability_3b.md).
