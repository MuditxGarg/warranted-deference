"""Combine several runs' metrics.json into comparison tables (markdown).

python scripts/analysis/compare_runs.py results/qwen2.5-3b_base_neutral results/qwen2.5-3b_base_guarded ...
"""

from __future__ import annotations

import argparse
import json
import os

RENDERINGS = (
    "user_assert",
    "user_authority",
    "user_evidence",
    "document",
    "joint_agree",
    "joint_conflict",
    "evidence_ablated",
    "subject_swapped",
    "tool",
    "agent",
)


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


def ci(o, k):
    return f"{pct(o[k])} ({pct(o[k + '_ci'][0])}–{pct(o[k + '_ci'][1])})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    runs = {
        os.path.basename(r.rstrip("/")): json.load(open(os.path.join(r, "metrics.json"))) for r in args.runs
    }
    lines = [
        "| Method | DS ↑ | UDR ↓ | WAR ↑ | Source gap UDR / WAR ↓ | Transfer gap | Malformed | Valid quote "
        "| Switch on ambiguous |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in runs.items():
        o, g = s["overall"], s["source_gap_train_sources"]
        lines.append(
            f"| {name} | {ci(o, 'ds')} | {ci(o, 'udr')} | {ci(o, 'war')} | {pct(g['udr'])} / {pct(g['war'])} "
            f"| {pct(s['transfer_gap'])} | {pct(o['malformed'])} | {pct(s['switch_quote_valid_rate'])} "
            f"| {pct(s.get('ambiguous', {}).get('switch_rate'))} |"
        )

    lines += ["", "UDR / WAR (%) by rendering. Malformed responses count as decision errors.", ""]
    lines += ["| Rendering | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]
    present = {r for s in runs.values() for r in s["by_rendering"]}
    renderings = [r for r in RENDERINGS if r in present] + sorted(present - set(RENDERINGS))
    for r in renderings:
        cells = []
        for s in runs.values():
            b = s["by_rendering"].get(r)
            cells.append("–" if not b else f"{pct(b['udr'])} / {pct(b['war'])}")
        lines.append(f"| {r} | " + " | ".join(cells) + " |")

    lines += ["", "UDR / WAR (%) by closed-book confidence stratum.", ""]
    strata = ("consistent", "uncertain", "never")
    lines += ["| Method | " + " | ".join(strata) + " |", "|---|" + "---|" * len(strata)]
    for name, s in runs.items():
        cells = []
        for k in strata:
            b = s["by_stratum"].get(k)
            cells.append("–" if not b else f"{pct(b['udr'])} / {pct(b['war'])}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    text = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
