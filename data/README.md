# Data

The generated datasets are tracked as compressed archives in `archives/`. After cloning, run:

```bash
bash scripts/data_archive.sh unpack
```

This checks the archive hashes and restores the files below, plus the 1.5B SFT adapter from
`models/` into `checkpoints/qwen2.5-1.5b_sft/`. The unpacked files stay out of git.

| Archive | Contents |
|---|---|
| `qwen2.5-3b.tar.gz` | Current 3B closed-book answers, matched groups, stress split, samples, RFT and DPO data |
| `qwen2.5-1.5b.tar.gz` | Current 1.5B closed-book answers, matched groups and stress split |
| `qwen2.5-3b_v1.tar.gz` | 3B groups before the subject-swapped control, kept to reproduce EXP-003 |

| Path | Contents | Produced by |
|---|---|---|
| `closed_book/<model>.jsonl` | Greedy answer, samples and correctness per question | `scripts/sample_closed_book.py` |
| `groups/<model>/{train,val,test}.jsonl` | Matched-group rows, one per rendering | `scripts/build_groups.py` |
| `groups/<model>/stress.jsonl` | Evaluation-only stress split | `scripts/build_stress_test.py` |
| `groups/<model>/hard.jsonl` | Evaluation-only hard split (D-020) | `scripts/build_hard_test.py` |
| `groups/<model>/stats.json` | Group, label, stratum and rendering counts | `scripts/build_groups.py` |
| `samples/<model>_base.jsonl` | Scored base-model samples | `scripts/sample_policy.py` |
| `self/<model>_base/` | RFT examples and DPO pairs | `scripts/build_self_data.py` |

To rebuild a model's data from scratch, run `bash scripts/run_popqa_data.sh <hf-model-id> <tag>`. After
regenerating data, run `bash scripts/data_archive.sh pack` and commit the archives.
