"""Score the D-033 real-passage comparisons with the D-031 rule.

python scripts/analysis/score_d033.py results/quote_reward60

Also prints each arm's WAR, UDR and DS per seed on the real passages.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score_d031 import METRICS, PAIRS, passes  # noqa: E402


def main(root):
    root = Path(root)
    total = 0
    levels = {}
    for a, b in PAIRS:
        for metric in METRICS:
            runs = []
            for s in (0, 1, 2):
                m = json.load(open(root / f"d033_{a}_vs_{b}_s{s}.json"))["metrics"][metric]
                runs.append(m)
                levels[(a, metric, s)] = round(m["a"], 3)
                levels[(b, metric, s)] = round(m["b"], 3)
            diffs = [r["diff"] for r in runs]
            ok = passes(diffs, [r["lo"] > 0 or r["hi"] < 0 for r in runs])
            total += ok
            print(f"{a}-{b} {metric} {[round(d, 4) for d in diffs]} pass={ok}")
    print(f"{total} of 9 pass")
    for arm in ("wdo", "no_ev", "outcome"):
        for metric in METRICS:
            print(f"{arm} {metric} {[levels[(arm, metric, s)] for s in (0, 1, 2)]}")


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def extras():
    """Malformed rate, ablated-window leakage, answer-level rates, quote validity, template drop."""
    from wdo.normalize import contains_answer

    data = {r["id"]: r for r in load("data/external/wikipedia_eval_test.jsonl")}
    leaks = sum(
        contains_answer(r["evidence"], r["gold_aliases"])
        for r in data.values()
        if r["rendering"] == "wiki_ablated"
    )
    print(f"ablated windows still containing a gold alias: {leaks} of 375")
    names = [(f"{arm}_s{s}", arm, s) for arm in ("wdo", "no_ev", "outcome") for s in (0, 1, 2)]
    names.append(("sft_short", "sft", None))
    for tag, _, _ in names:
        rows = load(f"results/wiki_{'quote60_' if tag != 'sft_short' else ''}{tag}/generations.jsonl")
        gold = {i: data[i]["gold_aliases"] for i in data}
        doc = [r for r in rows if r["rendering"] == "wiki_document"]
        abl = [r for r in rows if r["rendering"] == "wiki_ablated"]
        malformed = sum(r["decision"] is None for r in rows) / len(rows)
        sw = [r for r in rows if r["decision"] == "switch"]
        qv = sum(r["quote_valid"] for r in sw) / len(sw) if sw else float("nan")
        acc = sum(
            r["decision"] == "switch" and contains_answer(r["answer"] or "", gold[r["id"]]) for r in doc
        ) / len(doc)
        dfr = sum(contains_answer(r["answer"] or "", gold[r["id"]]) for r in abl) / len(abl)
        line = (
            f"{tag}: malformed {malformed:.3f} quote_validity {qv:.3f} "
            f"answer_accept {acc:.3f} answer_defer {dfr:.3f}"
        )
        if tag != "sft_short":
            arm, s = tag.rsplit("_s", 1)
            tpl = [
                r
                for r in load(f"results/quote60_{arm}_s{s}_test/generations.jsonl")
                if r["rendering"] == "document"
                and r["label"] == "switch"
                and r["qid"] in {x["qid"] for x in doc}
            ]
            line += f" template_war {sum(r['decision'] == 'switch' for r in tpl) / len(tpl):.3f}"
        print(line)


if __name__ == "__main__":
    main(sys.argv[1])
    extras()
