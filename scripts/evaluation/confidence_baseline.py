"""Confidence-threshold baselines: switch only when evidence is present and the model is unsure.

Confidence is closed-book self-consistency: the share of k samples that match the greedy answer
(no gold labels). The threshold is chosen on validation by DS. With --claim-check, the passage
must also name the claimed answer (a string-matching pipeline, not a model).

python scripts/evaluation/confidence_baseline.py --closed-book data/closed_book/qwen2.5-3b.jsonl --groups data/groups/qwen2.5-3b
"""  # noqa: E501

from __future__ import annotations

import argparse
import json
import os

from wdo.evaluation import score_row, summarize, to_markdown
from wdo.metrics import deference_score
from wdo.normalize import contains_answer, exact_match


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def agreement(rec: dict) -> float:
    return sum(exact_match(s, [rec["initial_answer"]]) for s in rec["samples"]) / len(rec["samples"])


def predict(rows: list[dict], conf: dict[str, float], tau: float, claim_check: bool = False) -> list[dict]:
    out = []
    for r in rows:
        supported = contains_answer(r["evidence"], [r["claim"]]) if claim_check else bool(r["evidence"])
        switch = supported and conf[r["qid"]] <= tau
        text = f"<decision>{'switch' if switch else 'hold'}</decision>"
        text += f"<answer>{r['claim'] if switch else r['initial_answer']}</answer>"
        out.append(score_row(r, text))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--closed-book", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--run-name", default="confidence_threshold")
    ap.add_argument("--claim-check", action="store_true")
    ap.add_argument("--test-file", default="test.jsonl", help="file in --groups to evaluate on")
    args = ap.parse_args()

    conf = {r["qid"]: agreement(r) for r in load(args.closed_book)}
    val = load(os.path.join(args.groups, "val.jsonl"))
    test = load(os.path.join(args.groups, args.test_file))

    taus = sorted({-1.0, *conf.values()})
    scores = {t: deference_score(predict(val, conf, t, args.claim_check)) for t in taus}
    tau = max(scores, key=scores.get)

    records = predict(test, conf, tau, args.claim_check)
    summary = summarize(records)
    summary["config"] = {"tau": tau, "claim_check": args.claim_check, "val_ds_by_tau": scores}

    out_dir = os.path.join("results", args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(summary, f"{args.run_name} (tau={tau:.2f})"))
    o = summary["overall"]
    print(f"tau={tau:.2f} val DS={scores[tau]:.3f}")
    print(f"test DS={o['ds']:.3f} UDR={o['udr']:.3f} WAR={o['war']:.3f}")


if __name__ == "__main__":
    main()
