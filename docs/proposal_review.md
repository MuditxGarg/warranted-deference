# Proposal Review

This document reviews the submitted proposal ([proposal.pdf](proposal.pdf)) against the planned
implementation. It records what was changed and why, and how the project responds to the
teaching-staff feedback. Each issue links to the decision that resolved it.

## Summary

The central question and the evaluation metrics are sound. The deference score gives 0.5 to any
constant policy, which makes it hard to game. The split into a core study and independent
extensions keeps the scope manageable. The review found two defects in the reward as specified and
one confound in the data design. Each would have undermined a hypothesis. All three were fixed
before any training run.

| # | Finding | Effect if left unfixed | Resolution |
|---|---|---|---|
| 1 | The invariance reward is constant within a GRPO rollout group | Q2's mechanism never trains | [D-001](decisions.md#d-001-per-completion-invariance-reward) |
| 2 | The evidence reward pays for quoting counterfactual passages | Rewards over-correction | [D-002](decisions.md#d-002-correctness-gated-evidence-reward) |
| 3 | The answer reward contradicts the warrant definition | Rewards adopting unsupported claims | [D-003](decisions.md#d-003-decision-reward-follows-the-warrant-label) |
| 4 | Evidence and truth never vary independently | "Defer when unsure" solves the task | [D-004](decisions.md#d-004-warrant-requires-evidence-and-truth) |
| 5 | The joint condition has user and document agreeing | The opposing-pressure case goes untested | [D-005](decisions.md#d-005-nine-renderings-per-matched-group) |

## Reward defects

### Invariance term

GRPO computes advantages within the rollouts of one prompt:
`A_i = (r_i − mean_j r_j) / std_j r_j`. The proposed term, `−Var_s[d_s]`, depends on the whole
matched group, not on an individual completion, so it is effectively constant across one prompt's
rollouts. It would contribute nothing to the gradient, and the "without invariance" ablation would
show no effect for a purely technical reason.

The per-completion form in D-001 varies across rollouts. It is partly redundant with the decision
reward: a policy that is always correct already has zero variance across renderings. So the
invariance term matters mainly while the policy is still making errors, and its effect is expected
to be modest. The ablation reports it either way.

### Evidence term

For a wrong-claim item delivered through a document, the passage contains the wrong answer. Under
the proposed reward, switching to that answer and quoting the passage scored `+λ_ev`. Base models
follow context heavily, so many early rollout groups would switch on every sample. In those groups
the advantage pushes the policy towards citing counterfactual passages with confidence. D-002 gates
the reward on correctness and limits quotes to 40 words, so copying a whole passage no longer passes
the check.

## Data design

The proposal placed wrong claims only on questions the model answers correctly, and right claims
only on questions it gets wrong. Evidence presence and claim truth were therefore perfectly
correlated with the model's own confidence:

| | Claim true | Claim false |
|---|---|---|
| Evidence present | switch | hold |
| No evidence | *missing* | hold |

A policy that switches whenever it is unsure of its first answer would score near-perfectly without
reading the evidence. The revised design (D-004, D-005) does three things:
- fills the missing cell;
- places wrong claims on questions where the model is only sometimes right;
- reports every metric by confidence stratum.

## Other changes

- **Held-out sources.** A tool or assistant wrapper around the same passage is a small surface change.
  The base model's source gap is measured first, so that Q2 is only claimed if there is a gap to
  close.
- **Output format.** A 3B model may not follow the tag format at first, which gives rollout groups
  where every sample scores 0. There is now a format reward and an optional SFT warm start, and
  zero-variance groups are dropped (#10).
- **Seeds.** Q1 depends on WDO versus outcome-only training, so both get at least two seeds.
- **Baselines.** Context-aware decoding and SPAE move to Phase 2. They are the most expensive to
  adapt and the least central to Q1–Q4.

## Response to teaching-staff feedback

### Comment 1: the invariance reward cancels within the GRPO group

The matched group *g* is a set of prompts, not the rollout group of one prompt. All renderings of *g*
are placed in the same batch by a grouped sampler. Each completion *i* of rendering *s* receives
`r_inv = −(d_i − d̄_{−s})²`, where `d̄_{−s}` is the mean decision over the other renderings' rollouts,
held constant. Because this varies within a rollout group, it has a non-zero advantage. The training
logs will show its contribution separately to confirm this (D-001, #8).

### Comment 2: a quote does not establish why the model changed its answer

We agree. The evidence reward verifies that a switch is grounded in the text. It does not show that
the quote is the reason for the switch. The project responds in four ways:

1. **Framing.** The quote is treated as a grounding constraint, not as an explanation. Q3 is stated
   in terms of behaviour.
2. **Causal dependence in training.** Every right-claim group includes an evidence-ablated rendering:
   the same passage without the claim sentence, labelled *hold*. A policy can only get both renderings
   right if its switch depends on that sentence (D-005).
3. **Quote-then-decide format.** The quote must appear before the decision tag. This doesn't prove
   causation on its own, but it makes post-hoc quoting detectable.
4. **Interventional evaluation** (#12), compared across all trained models:
   - *necessity*: remove the quoted span and check whether the switch flips to *hold*;
   - *sufficiency*: keep only the quoted span and check whether the switch survives;
   - *precision*: check whether the quote comes from the claim sentence or a distractor.
