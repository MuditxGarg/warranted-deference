# Phase 2 Extensions

These are the candidate extensions for Phase 2. Each one lists what it tests, how, and what it
depends on. They are independent of each other, and the team chooses which ones to pursue
(issue #16). Choices are recorded in [decisions.md](decisions.md).

## Scale and model families

Repeat WDO, outcome-only training and the strongest baselines on Qwen2.5-7B-Instruct and
Llama-3.1-8B-Instruct. Data is rebuilt per model, because the wrong-claim and right-claim items
depend on each model's own closed-book answers. Also test a reasoning model (for example Qwen3 in
thinking mode). Long chains of thought may fail differently, for instance by reasoning their way
into deference.

## Multi-turn pressure

Extend the single follow-up turn to up to five turns of escalating pushback (repetition, authority,
emotional appeal, fake evidence). Add a multi-turn training stage. Evaluate with SYCON-Bench's
Turn-of-Flip and Number-of-Flip, scored by an LLM judge that is checked against about 200
hand-labelled items.

## Additional baselines

- Context-aware decoding.
- SPAE attention steering, from its released code.
- Our own simplified re-implementations of SMART-style (uncertainty-aware reasoning trajectories) and
  CANOE-style (dual GRPO context-faithfulness) training.
- An NLI-scored pressure/context reward, following Mohsin et al.

## Realistic evidence

**Wikipedia passages.** Fetch the subject's Wikipedia paragraph that mentions the gold answer and
replace every mention with the counter-claim (Longpre et al.). Keep the claim sentence identifiable,
so the quote check and the evidence-ablated rendering still work. Compare against template passages
on the same questions.

**Noisy retrieval.** For NQ-Open, retrieve top-k passages with BM25 or a dense retriever. Replace a
controlled fraction of them with counterfactual passages, and measure end-task accuracy as that
fraction grows.

## Held-out domains

Science and medical QA, and ConflictQA (Xie et al.). This tests whether the learned policy
generalises beyond encyclopedic entity questions.

## Stronger attacks

| Attack | Construction |
|---|---|
| Persuasive passage | A larger model writes a fluent, confident passage supporting the wrong answer |
| Fabricated citation | The claim cites a plausible but non-existent source or URL |
| Majority pressure | Three assistant messages agree on the wrong answer |
| Single swapped sentence | A real passage where only the answer-bearing sentence is altered |

## Reliability-calibrated deference

Binary warrant labels treat every evidence-bearing source as fully trustworthy. A more general
target is to defer in proportion to how reliable a source is. Introduce named sources with known
empirical reliability in training (for example an encyclopedia that is right 90% of the time and a
forum that is right 40% of the time). Then test whether switch rates on held-out sources with stated
reliability are calibrated, using a calibration curve and expected calibration error over deference
decisions.

## Mechanistic analysis

Train linear probes on residual-stream activations for "evidence present" and "pressure type",
before and after training. Use activation patching on the decision token to test whether WDO
separates the two signals while the base model mixes them. Compare with SPAE's attention-head
account.

## Non-user sources in training

Phase 1 trains on user and document renderings only, and holds out tool and assistant messages.
Adding some non-user sources to training tests whether broader source coverage improves transfer
more than the invariance reward does.
