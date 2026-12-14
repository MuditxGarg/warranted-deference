"""Report capability accuracy and paired changes from the base model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wdo.capability import summarize
from wdo.metrics import bootstrap_ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="completed run directories, base model first")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = [Path(p) for p in args.runs]
    configs = [json.loads((p / "config.json").read_text()) for p in runs]
    if configs[0]["lora"] is not None:
        ap.error("The first run must be the unadapted base model")
    for config in configs[1:]:
        shared = (
            "data_sha256",
            "model",
            "runtime",
            "gsm8k_max_tokens",
            "temperature",
            "dtype",
            "scoring_version",
            "seed",
            "max_model_len",
        )
        if any(config[key] != configs[0][key] for key in shared):
            ap.error("Runs must use the same questions, base model and inference runtime")
    lines = [
        "Accuracy and paired changes from the first run (% and percentage points).",
        "Intervals resample questions, not training seeds.",
        "",
    ]
    for benchmark in ("mmlu", "gsm8k", "popqa"):
        lines += [
            f"### {benchmark}",
            "",
            "| Run | Accuracy | Change (95% CI) | Unparsed | Truncated |",
            "|---|---|---|---|---|",
        ]
        if benchmark == "gsm8k":
            lines[-2] = "| Run | Accuracy | Change (95% CI) | Unparsed | Truncated | Marker-only accuracy |"
            lines[-1] = "|---|---|---|---|---|---|"
        reference = None
        for run in runs:
            metrics = json.loads((run / "metrics.json").read_text())[benchmark]
            records = [
                r for p in sorted((run / benchmark).glob("batch_*.json")) for r in json.loads(p.read_text())
            ]
            by_id = {r["id"]: r for r in records}
            if len(by_id) != len(records) or len(records) != metrics["n"]:
                ap.error(f"Incomplete or duplicate saved responses: {run}/{benchmark}")
            if summarize(records) != metrics:
                ap.error(f"Saved metrics differ from response records: {run}/{benchmark}")
            if reference is None:
                reference = by_id
            if reference.keys() != by_id.keys():
                ap.error(f"Question IDs differ: {run}/{benchmark}")
            paired = [
                {"qid": q, "delta": int(by_id[q]["correct"]) - int(reference[q]["correct"])}
                for q in sorted(reference)
            ]
            delta, lo, hi = bootstrap_ci(paired, lambda rs: sum(r["delta"] for r in rs) / len(rs))
            lines.append(
                f"| {run.name} | {100 * metrics['accuracy']:.1f} | "
                f"{100 * delta:+.1f} ({100 * lo:+.1f}, {100 * hi:+.1f}) | "
                f"{100 * metrics['unparsed']:.1f} | {100 * metrics['truncated']:.1f} |"
            )
            if benchmark == "gsm8k":
                lines[-1] += f" {100 * metrics['marker_accuracy']:.1f} |"
        lines.append("")
    Path(args.out).write_text("\n".join(lines))


if __name__ == "__main__":
    main()
