# Data

Generated datasets. Not tracked in git.

| Path | Contents | Produced by |
|---|---|---|
| `closed_book/<model>.jsonl` | Greedy answer, samples and correctness per question | `scripts/sample_closed_book.py` |
| `groups/<model>/{train,val,test}.jsonl` | Matched-group rows, one per rendering | `scripts/build_groups.py` |
| `groups/<model>/stats.json` | Group, label, stratum and rendering counts | `scripts/build_groups.py` |

To rebuild everything for a model, run `bash scripts/run_popqa_data.sh <hf-model-id> <tag>`.
