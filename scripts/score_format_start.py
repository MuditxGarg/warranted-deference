"""Score the two gates and matched warm-start effects of the format-only SFT pilot."""

import argparse
import json
from pathlib import Path
from statistics import mean

from analyze_rollout_groups import classify_groups
from sample_switch_rate import question_subset
from score_d037 import Split, diff_ci, load

from wdo.evaluation import answer_outcomes
from wdo.metrics import deference_score
from wdo.train.checkpoint import write_json


def probe_outcomes(rows, samples):
    by_id = {r["id"]: r for r in samples}
    if set(by_id) != {r["id"] for r in rows} or len(by_id) != len(samples):
        raise ValueError("probe generations do not match the frozen inputs")
    coverage, mixed = [], []
    for row in rows:
        texts = by_id[row["id"]]["outputs"]
        if len(texts) != 8:
            raise ValueError("initial probes require eight completions")
        correct = sum(answer_outcomes(row, text)["answer_correct"] for text in texts)
        coverage.append(correct > 0)
        mixed.append(0 < correct < 8)
    return {"correct_answer_coverage": mean(coverage), "mixed_answer_groups": mean(mixed)}


def rollout_metrics(path):
    batches = load(path)
    if len(batches) != 60 or any(len(b) != 128 for b in batches):
        raise ValueError(f"expected sixty complete rollout batches: {path}")
    windows = {"early": batches[:20], "late": batches[40:60]}
    result = {}
    for name, subset in windows.items():
        counts = classify_groups(subset)["all"]
        n = sum(counts.values())
        result[name] = {
            "zero_variance": sum(v for k, v in counts.items() if k.startswith("tied/")) / n,
            "groups": counts,
        }
        correct = [
            sum(r["answer_correct"] for r in b[i : i + 8])
            for b in subset
            for i in range(0, 128, 8)
            if b[i].get("label") != "ambiguous"
        ]
        result[name]["correct_answer_coverage"] = mean(c > 0 for c in correct)
        result[name]["mixed_answer_groups"] = mean(0 < c < 8 for c in correct)
    return result


def text_disjoint_scores(root, run, overlap):
    scores = {}
    for split in ("test", "hard"):
        excluded = set(overlap[split])
        records = load(root / "eval" / f"{run}_{split}" / "generations.jsonl")
        scores[split] = deference_score([r for r in records if r["qid"] not in excluded])
    return scores


def score(root, prefix):
    selection = json.loads((root / "warm_start_selection.json").read_text())
    if selection["status"] != "selected":
        raise ValueError("a validation-qualified matched warm-start pair is required")
    reference = load(root / "eval" / f"{prefix}_oracle_wdo_s0" / "samples" / "hard.jsonl")
    expected = question_subset(load(root / "data" / "hard.jsonl"), 400)
    if len(reference) != len(expected) or {r["id"] for r in reference} != {r["id"] for r in expected}:
        raise ValueError("sampled cohort differs from the frozen 400-question selection")
    data = Split(expected, n_boot=2000, seed=0)
    overlaps = json.loads((root / "data" / "question_overlap.json").read_text())
    clean_hard = Split([r for r in expected if r["qid"] not in set(overlaps["train"]["hard"])], n_boot=0)
    ids = {r["id"] for r in reference}
    auc, runs, starts = {}, {}, {}
    probe = load(root / "data" / "probe.jsonl")
    for start in ("oracle", "format"):
        warm = selection["warm_starts"][start]
        starts[start] = {
            **json.loads((root / "probes" / start / "entropy.json").read_text()),
            **probe_outcomes(probe, load(root / "probes" / start / "probe.jsonl")),
            "parseability": 1
            - json.loads((root / "eval" / f"{warm}_val" / "metrics.json").read_text())["overall"][
                "malformed"
            ],
            "text_disjoint_ds": text_disjoint_scores(root, warm, overlaps["train"]),
        }
        starts[start].pop("rows")
        for arm in ("wdo", "outcome"):
            for seed in range(3):
                run = f"{prefix}_{start}_{arm}_s{seed}"
                saved = root / "eval" / run
                samples = load(saved / "samples" / "hard.jsonl")
                if (
                    len(samples) != len(reference)
                    or {r["id"] for r in samples} != ids
                    or any(len(r["decisions"]) != 32 for r in samples)
                ):
                    raise ValueError(f"sampled hard cohort is incomplete: {run}")
                auc[run] = data.aurocs(samples)
                metrics = {
                    s: json.loads((root / "eval" / f"{run}_{s}" / "metrics.json").read_text())["overall"]
                    for s in ("val", "test", "hard")
                }
                runs[run] = {
                    "auroc": float(auc[run][0]),
                    "text_disjoint_hard_auroc": float(clean_hard.aurocs(samples)[0]),
                    "text_disjoint_ds": text_disjoint_scores(root, run, overlaps["train"]),
                    "sample_parseability": mean(d is not None for r in samples for d in r["decisions"]),
                    "metrics": metrics,
                    "rollouts": rollout_metrics(Path("checkpoints") / run / "rollouts.jsonl"),
                }
                checkpoint = Path("checkpoints") / run
                if json.loads((checkpoint / "completed.json").read_text())["global_step"] != 60:
                    raise ValueError(f"incomplete training: {run}")
                runs[run]["training_dynamics"] = [
                    r for r in json.loads((checkpoint / "log_history.json").read_text()) if "entropy" in r
                ]
    contrasts = {}
    for start in ("oracle", "format"):
        contrasts[start] = [
            tuple(
                float(v)
                for v in diff_ci(auc[f"{prefix}_{start}_wdo_s{s}"], auc[f"{prefix}_{start}_outcome_s{s}"])
            )
            for s in range(3)
        ]
    return {
        "starts": starts,
        "warm_start_selection": selection,
        "question_overlap": overlaps,
        "runs": runs,
        **pilot_gates(starts, runs, contrasts, prefix),
        "auroc_differences_and_95ci": contrasts,
        "warm_start_interactions": [contrasts["format"][s][0] - contrasts["oracle"][s][0] for s in range(3)],
    }


def pilot_gates(starts, runs, contrasts, prefix):
    gate1 = {
        "initial_entropy": starts["format"]["token_entropy"] >= 0.10,
        "starting_parseability": starts["format"]["parseability"] >= 0.95,
    }
    for arm in ("wdo", "outcome"):
        selected = [runs[f"{prefix}_format_{arm}_s{s}"] for s in range(3)]
        gate1[arm] = {
            "early_zero_variance": mean(r["rollouts"]["early"]["zero_variance"] for r in selected),
            "late_zero_variance": mean(r["rollouts"]["late"]["zero_variance"] for r in selected),
            "parseability": 1 - mean(r["metrics"]["val"]["malformed"] for r in selected),
        }
    gate1["passed"] = (
        gate1["initial_entropy"]
        and gate1["starting_parseability"]
        and all(
            gate1[a]["early_zero_variance"] < 0.5
            and gate1[a]["late_zero_variance"] < 0.7
            and gate1[a]["parseability"] >= 0.95
            for a in ("wdo", "outcome")
        )
    )
    gains = contrasts["format"]
    gate2 = all(d >= 0.02 for d, _, _ in gains) and sum(lo > 0 for _, lo, _ in gains) >= 2
    return {"gate1": gate1, "gate2_passed": gate2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--prefix", default="format60")
    args = ap.parse_args()
    root = Path(args.root)
    result = score(root, args.prefix)
    write_json(root / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
