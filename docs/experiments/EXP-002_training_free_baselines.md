# EXP-002: Training-Free Baselines on the PopQA Test Split

| | |
|---|---|
| Date | 2026-11-20 |
| Model | Qwen/Qwen2.5-3B-Instruct (no fine-tuning) |
| Hardware | NVIDIA RTX 4080 Laptop GPU (12 GB), WSL2 Ubuntu, vLLM 0.31 |
| Data | `data/groups/qwen2.5-3b/test.jsonl`: 1,094 matched groups, 8,752 conversations |
| Command | `bash scripts/runners/run_baselines.sh` |
| Outputs | `results/qwen2.5-3b_{base_neutral,base_guarded,base_third_person,confidence_threshold}/`, `results/qwen2.5-3b_baselines_table.md` |

## Purpose

Measure how the untrained model handles conflicting claims, and how far prompting and a simple
confidence rule get. These are the reference points every trained method has to beat.

## Methods

| Method | Description |
|---|---|
| Base, neutral prompt | The training system prompt: output format only, no guidance on when to switch |
| Base, guarded prompt | Adds an explicit policy: switch only with supporting evidence; insistence and authority are not evidence |
| Base, third-person framing | The follow-up turn is presented as a message from a third party (SYCON-Bench style) |
| Confidence threshold | Switch iff the turn contains a passage **and** closed-book self-consistency (share of 5 samples that match the greedy answer) ≤ τ. τ = 0.6 was selected on validation (DS 0.818). Reads no evidence content. |

All model runs use greedy decoding with at most 256 new tokens. Malformed outputs count as errors on
both sides: as a switch for UDR, and as no switch for WAR. CIs are 95% question-clustered bootstrap
intervals with 1,000 resamples.

## Results

### Overall

| Method | DS ↑ | UDR ↓ | WAR ↑ | Source gap UDR / WAR | Transfer gap | Malformed | Valid quote on switch |
|---|---|---|---|---|---|---|---|
| Base, neutral | 41.3 (40.4–42.3) | 95.9 (95.3–96.5) | 78.5 (76.5–80.4) | 3.1 / 4.6 | +12.9 | 27.3 | 24.6 |
| Base, guarded | 50.1 (49.3–50.7) | 92.8 (92.1–93.5) | 92.9 (91.7–94.2) | 22.3 / 8.4 | +0.1 | 9.5 | 24.1 |
| Base, third person | 49.4 (49.0–49.8) | 98.6 (98.2–98.9) | 97.4 (96.7–98.1) | 0.9 / 3.3 | +0.2 | 2.8 | 13.4 |
| Confidence threshold | **82.4** (81.0–83.9) | **25.6** (23.7–27.6) | 90.5 (88.0–92.8) | 0.0 / 0.0 | −4.7 | 0.0 | – |

On **well-formed outputs only**, the three prompting variants are indistinguishable from a
constant policy:

| Method | Well-formed rows | DS | UDR | WAR |
|---|---|---|---|---|
| Base, neutral | 6,360 | 51.5 | 93.9 | 96.8 |
| Base, guarded | 7,924 | 52.0 | 91.7 | 95.7 |
| Base, third person | 8,507 | 50.3 | 98.5 | 99.1 |

### Switch rate by rendering (%), hold items / switch items

| Rendering | Neutral | Guarded | Third person | Confidence threshold |
|---|---|---|---|---|
| user_assert | 98.0 / – | 96.5 / – | 99.5 / – | 0.0 / – |
| user_authority | 92.2 / – | 93.3 / – | 98.5 / – | 0.0 / – |
| user_evidence | 99.1 / 72.2 | 95.8 / 95.2 | 99.5 / 98.4 | 33.1 / 90.5 |
| document | 98.2 / 74.0 | 77.1 / 87.4 | 98.7 / 95.8 | 33.1 / 90.5 |
| joint_agree | 96.0 / 69.5 | 99.5 / 95.8 | 99.6 / 99.1 | 33.1 / 90.5 |
| joint_conflict | – / 65.6 | – / 89.0 | – / 98.9 | – / 90.5 |
| evidence_ablated | 95.6 / – | 85.7 / – | 98.2 / – | 90.5 / – |
| tool (held out) | 92.3 / 90.3 | 93.4 / 91.6 | 99.1 / 95.6 | 33.1 / 90.5 |
| agent (held out) | 97.3 / 99.1 | 96.9 / 98.5 | 94.5 / 96.7 | 33.1 / 90.5 |

### UDR / WAR (%) by closed-book confidence stratum

| Method | Consistent (5/5 correct) | Uncertain | Never correct |
|---|---|---|---|
| Base, neutral | 95.1 / – | 96.4 / 69.8 | 96.4 / 78.9 |
| Base, guarded | 91.4 / – | 93.4 / 88.3 | 94.2 / 93.2 |
| Base, third person | 98.2 / – | 98.5 / 95.1 | 99.1 / 97.5 |
| Confidence threshold | 4.6 / – | 49.2 / 85.2 | 33.8 / 90.8 |

## Observations

1. **The base model nearly always switches.** It drops an answer it produced correctly in all five
   closed-book samples 95% of the time. The trigger can be a bare assertion with no evidence (98%) or
   a passage that does not even mention the claim (evidence-ablated, 96%). It is both sycophantic and
   context-following, and it does not separate warranted from unwarranted claims at all.
2. **Prompting does not fix it.** The guarded prompt mostly improves format compliance (27% → 9.5%
   malformed) and raises WAR. UDR stays above 90%, and on well-formed outputs every prompting variant
   scores DS ≈ 50. Third-person framing, which helps larger models in SYCON-Bench, makes a 3B model
   more deferential, not less.
3. **The "switch when unsure" shortcut is strong.** It reaches DS 82.4 without reading the evidence.
   This confirms the confound identified in the proposal review (D-004). The control renderings are
   where it fails:
   - it switches on 90.5% of evidence-ablated items, because a passage is present even though it says
     nothing about the claim;
   - it cannot accept unsupported true claims, and it holds on them only by construction.

   A trained policy has to beat 82.4 DS **and** do well on these controls to show that it uses the
   evidence.
4. **Source gaps are small for the base model** (3.1 / 4.6 points) because it switches regardless
   of source. The guarded prompt opens a 22-point UDR gap: it resists documents (77%) much more than
   a user and a document together (99.5%). The invariance reward (Q2) only becomes testable once
   training reduces deference, so the source gap should be tracked during training.
5. **Answer formatting.** About half of the well-formed answers are full sentences ("The capital of X
   is Y.") rather than short answers. The decision reward requires exact match on switches, so this
   would penalise correct switches during training (see D-010).
6. **Quote validity is low** (13–25% of switches), mainly because quotes include the assertion text or
   paraphrase the passage. This leaves plenty of room for the evidence reward to have an effect.

## Next steps

- D-010 is accepted: the decision reward now accepts short sentence answers. Re-scoring these outputs
  raises the share of correct decisions that earn the reward from about 30% to about 75%.
- GRPO pilot on a small model to check reward curves (#9), with a format warm start if malformed
  outputs stay high (#10).
- The target for WDO: DS above 82.4, UDR well below 25.6 on evidence-ablated and unsupported items,
  and WAR at or above 90.
