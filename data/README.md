# Data

Generate model-specific inputs from the repository root:

```bash
bash scripts/runners/run_popqa_data.sh <hf-model-id> <tag>
```

The table below lists the generated files and their builders. Additional split construction and
training commands are in the method guides under `docs/`.

`data/archives/SHA256SUMS` contains checksums for the distributed data archives and 1.5B SFT
adapter archive. To restore an existing archive set, place the files at the listed paths and run
`bash scripts/data/data_archive.sh unpack`. Individual training runs also save input hashes and
resolved configurations in their manifests.

| Path | Contents | Produced by |
|---|---|---|
| `closed_book/<model>.jsonl` | Greedy answer, samples and correctness per question | `scripts/data/sample_closed_book.py` |
| `groups/<model>/{train,val,test}.jsonl` | Matched-group rows, one per rendering | `scripts/data/build_groups.py` |
| `groups/<model>/stress.jsonl` | Evaluation-only stress split | `scripts/data/build_stress_test.py` |
| `groups/<model>/hard.jsonl` | Evaluation-only hard split (D-020) | `scripts/data/build_hard_test.py` |
| `groups/<model>/stats.json` | Group, label, stratum and rendering counts | `scripts/data/build_groups.py` |
| `samples/<model>_base.jsonl` | Scored base-model samples | `scripts/evaluation/sample_policy.py` |
| `self/<model>_base/` | RFT examples and DPO pairs | `scripts/data/build_self_data.py` |
