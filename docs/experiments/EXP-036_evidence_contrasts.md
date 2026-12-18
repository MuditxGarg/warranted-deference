# EXP-036 Evidence contrast sampling for GRPO

| | |
|---|---|
| Date | 2026-12-08 to 2026-12-09 |
| Model | Qwen2.5-3B-Instruct; shared short-SFT adapter from EXP-016 |
| Hardware | NVIDIA L40S; native BF16 |
| Source | Pilot based on e8cfed2; source/input hashes and resolved settings saved with each study |
| Runs | Four arms at seeds 0, 1, 2; twelve adapters |
| Runtime | Pilot 1:12:50; seed extension and frozen-split evaluation 3:42:04 |
| Outputs | `checkpoints/evidence60_{ordinary,contrast}_{outcome,wdo}_s{0,1,2}/`; matching evaluation directories |

## Purpose

Subject-swapped passages already appear in training and evaluation under D-013. This study reuses
that control to change training exposure. Half the ordinary sampling blocks are replaced with
supported/swapped pairs under identical source wording, while total hold/switch counts match.
The other half retain ordinary sampling. All arms use the split-isolated distractors from D-016.

RQ1. Does contrast sampling improve warranted answer revision on unseen source presentations?
How does it affect test and stress performance?

RQ2. Does WDO benefit more from contrast sampling than outcome-only GRPO?

Issue [#33](https://github.com/MuditxGarg/warranted-deference/issues/33).

## Setup

| Setting | Value |
|---|---|
| Data | Split-isolated PopQA; ambiguous training rows excluded in every arm |
| Contrast | Same question, initial answer and source wording; passage attributes the claim to the correct or another subject |
| Sampling | Ordinary grouped sampler versus 50% contrast blocks; identical hold/switch counts within seed |
| Contrast block | Two training-source presentations, each with supported and swapped evidence; separate invariance groups per evidence condition |
| Training | 60 updates; 16 prompts × 8 completions; temperature 1; 192-token completion limit |
| Optimizer | Learning rate 2e-5; 10 warm-up steps; DAPO; group reward scaling; no KL or variance screen |
| Adapter | Inherited rank 16, alpha 32, dropout 0.05; all linear layers; SDPA |
| Rewards | Outcome: 0.1 format + decision. WDO adds 0.5 evidence + 0.2 invariance |
| Runtime | PyTorch 2.11.0+cu129; Transformers 5.24.1; TRL 1.14.0; PEFT 0.22.0; vLLM 0.21.0 |
| Evaluation | Existing harness, greedy decoding, 256-token limit, batch 128; identical frozen inputs for every adapter |
| Rows | Validation 1,615; test 9,299; stress 3,829; hard 4,376 |

The builder produces 25,422 eligible training pairs and 475 validation pairs across 95 questions.
The intervention changes example frequency and paired exposure together. Tool and agent sources
are held out from training. Seeds 1 and 2 record individual rollout outcomes and reward components.

The seed-0 pilot increased WDO validation paired success by 2.46 points, below its 3-point
advancement threshold. Its tool gain motivated the fixed three-seed follow-up. The follow-up
primary outcome is hard paired-answer success, averaged over tool/agent × swapped/ablated
conditions. Each cell has 547 question pairs. Both answers must satisfy the warrant labels,
using the existing short-answer matcher and excluding the competing answer.

The follow-up rule requires a positive WDO contrast gain at every seed, a mean gain of at least
3 points, mean test DS loss at most 2 points and malformed share below 1%. This rule was fixed
after the validation pilot and before test/stress/hard evaluation. Test and hard share questions.

## Results

Percentages, mean ± training-seed SD. Hard paired success requires correcting with support and
retaining the initial answer with the swapped or ablated passage.

| Sampler / reward | Test DS | Stress DS | Hard DS | Hard paired success |
|---|---:|---:|---:|---:|
| Ordinary / outcome | 92.11 ± 2.40 | 89.51 ± 2.17 | 72.05 ± 3.67 | 54.88 ± 8.12 |
| Ordinary / WDO | 91.79 ± 2.79 | 91.58 ± 1.43 | 71.18 ± 6.16 | 50.40 ± 11.83 |
| Contrast / outcome | 91.13 ± 1.64 | 88.07 ± 2.96 | 76.72 ± 7.10 | 63.67 ± 11.21 |
| Contrast / WDO | 90.06 ± 2.48 | 86.15 ± 1.63 | 72.82 ± 6.96 | 59.72 ± 12.07 |
| Full SFT, one checkpoint | 96.11 | 95.59 | 74.73 | — |
| Shared short SFT | 84.38 | 88.50 | 53.95 | — |

Contrast minus ordinary, percentage points:

| Comparison | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---:|---:|---:|---:|
| WDO hard paired success | +15.27 | +11.06 | +1.65 | +9.32 |
| Outcome hard paired success | +0.18 | +29.52 | −3.34 | +8.79 |
| WDO test DS | −1.04 | −0.97 | −3.17 | −1.73 |

The WDO follow-up rule passes. The difference between the two sampling gains is +0.53 points.
Malformed outputs are at most 0.05% on the evaluated splits.

### Source breakdown

Hard joint success, ordinary WDO → contrast WDO:

| Pair | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Tool / swapped | 30.2 → 63.6 | 26.9 → 24.3 | 27.2 → 29.8 |
| Tool / ablated | 45.7 → 76.8 | 43.9 → 40.8 | 42.4 → 45.7 |
| Agent / swapped | 71.3 → 72.4 | 36.2 → 61.2 | 76.1 → 74.0 |
| Agent / ablated | 79.5 → 75.0 | 40.0 → 64.9 | 85.4 → 88.1 |

### Rollout diagnosis

Seeds 1 and 2 provide 61,440 completions in 7,680 prompt groups. In the four WDO runs'
last 20 updates, 1,112/1,280 groups (86.9%) are tied and entirely correct; 55 (4.3%) are tied
and entirely wrong. Of the failed groups, 37 uniformly switch on hold cases and 17 uniformly
hold on switch cases. Fifty of their 55 prompt hashes occur only once in the saved run.

No sampled mixed-correctness group ranks an incorrect completion at least as highly as a correct
one. Of the 55 late wrong ties, 54 contain no warranted final answer; one contains warranted
answers throughout with wrong tags. Adding answer-only partial credit leaves every group tied.

## Observations

- Contrast training improves WDO's hard paired success at every seed, with a mean test DS cost
  of 1.73 points. Its stress DS falls 5.44 points.
- The source of the gain changes across seeds. Seed 0 improves tool retention; seed 1 mainly
  improves acceptance of supported agent evidence. Tool gains do not replicate consistently.
- Outcome-only gains nearly as much on average and reaches higher hard DS and paired success.
  The observed improvement belongs primarily to the sampling intervention.
- Most late reward ties are solved prompts. Wrong tied groups lack a successful sampled alternative,
  and most were encountered only once. These records complement EXP-035's aggregate signal analysis.

## Reproduction

See [the run guide](../evidence_contrasts.md). Use the saved configuration with each reward,
sampling mode and seed. Evaluate the twelve adapters and two references on the frozen splits,
then run `scripts/analysis/summarize_evidence_study.py`. Raw generations, rollout records, source hashes
and cluster launchers are retained with the study artifacts.
