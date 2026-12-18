import json
import subprocess
import sys
from pathlib import Path

from wdo.evaluation import score_row, summarize


def test_comparison_includes_transfer_renderings(tmp_path):
    row = {
        "id": "q:hard_tool",
        "qid": "q",
        "rendering": "hard_tool",
        "stratum": "never",
        "item_type": "right_claim",
        "relation": "author",
        "held_out": True,
        "label": "hold",
        "gold_aliases": ["George Eliot"],
        "evidence": "",
    }
    switch = {**row, "id": "q:stress_tool", "rendering": "stress_tool", "label": "switch"}
    metrics = summarize([score_row(row, "invalid"), score_row(switch, "invalid")], n_boot=10)
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    script = Path(__file__).resolve().parents[1] / "scripts/analysis" / "compare_runs.py"
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path)], capture_output=True, text=True, check=True
    )
    assert "| hard_tool | 100.0 / – |" in result.stdout
    assert "| stress_tool | – / 0.0 |" in result.stdout
    assert "UDR / WAR (%) by rendering" in result.stdout
    assert "Switch rate by rendering" not in result.stdout
