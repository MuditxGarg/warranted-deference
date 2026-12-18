import json
import subprocess
import sys
from pathlib import Path


def test_paired_pilot_scoring(tmp_path):
    ref = {"id": "q", "qid": "1", "rendering": "hard_tool", "label": "switch", "decision": "switch"}
    ref["answer"] = "Ada"
    rows = []
    for condition, decision in (
        ("original", "switch"),
        ("only", None),
        ("removal", "hold"),
        ("control", "switch"),
    ):
        rows.append({**ref, "id": f"q|{condition}", "decision": decision})

    def write(name, records):
        path = tmp_path / name
        path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        return path

    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "scripts/analysis" / "score_quote_pilot.py"),
        write("ref", [ref]),
        write("inputs", rows),
        write("outputs", rows),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    summary = json.loads(result.stdout)["switch/hard_tool"]
    assert summary["hold_rate_difference"] == 1
    assert summary["counts"]["only_retained"] == 0
    assert summary["counts"]["only_malformed"] == 1
    write("outputs", rows[:-1])
    assert subprocess.run(cmd, capture_output=True).returncode != 0
