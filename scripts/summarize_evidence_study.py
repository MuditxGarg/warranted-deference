"""Summarize paired-seed evidence contrast results from saved evaluation reports."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    root = Path(args.results_dir)
    runs = {}
    for seed in (0, 1, 2):
        for mode in ("ordinary", "contrast"):
            for arm in ("outcome", "wdo"):
                name = f"evidence60_{mode}_{arm}_s{seed}"
                scores = {}
                for split in ("test", "stress", "hard"):
                    folder = root / f"{name}_{split}"
                    metrics = json.loads((folder / "metrics.json").read_text())
                    answers = json.loads((folder / "answer_metrics.json").read_text())
                    scores[split] = metrics["overall"]
                    if split == "hard":
                        if len(answers["hard_pairs"]) != 4:
                            raise ValueError("expected tool/agent swap and ablation pairs")
                        scores["hard_pair_success"] = mean(
                            cell["both_answers_correct"] for cell in answers["hard_pairs"].values()
                        )
                runs[name] = scores
    changes = {}
    for arm in ("outcome", "wdo"):
        differences, test_changes = [], []
        for seed in (0, 1, 2):
            a = runs[f"evidence60_contrast_{arm}_s{seed}"]
            b = runs[f"evidence60_ordinary_{arm}_s{seed}"]
            differences.append(a["hard_pair_success"] - b["hard_pair_success"])
            test_changes.append(a["test"]["ds"] - b["test"]["ds"])
        changes[arm] = {
            "hard_pair_changes": differences,
            "mean": mean(differences),
            "seed_sd": stdev(differences),
            "test_ds_changes": test_changes,
        }
    wdo = changes["wdo"]
    malformed = max(scores[s]["malformed"] for scores in runs.values() for s in ("test", "stress", "hard"))
    result = {
        "runs": runs,
        "contrast_minus_ordinary": changes,
        "primary_interaction": changes["wdo"]["mean"] - changes["outcome"]["mean"],
        "provisional_rule_passed": (
            min(wdo["hard_pair_changes"]) > 0
            and wdo["mean"] >= 0.03
            and mean(wdo["test_ds_changes"]) >= -0.02
            and malformed < 0.01
        ),
    }
    (root / "evidence_study.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
