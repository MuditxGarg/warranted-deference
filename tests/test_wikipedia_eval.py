from pathlib import Path
from runpy import run_path

mod = run_path(str(Path(__file__).resolve().parents[1] / "scripts/data/build_wikipedia_eval.py"))


def test_window_and_ablation_remove_answer_sentences():
    text = "Intro sentence. The film was directed by Jane Roe. It came out in 1999. Filmed in Ohio."
    window, ablated = mod["windows"](text, ["Jane Roe"])
    assert "Jane Roe" in window and "Jane Roe" not in ablated


def test_no_answer_gives_no_window():
    assert mod["windows"]("Nothing relevant here.", ["Jane Roe"]) == (None, None)


def test_rebuild_replaces_only_the_document():
    row = {"id": "x", "messages": [{"role": "user", "content": "A:\n<document>\nold\n</document>\n\nTail"}]}
    out = mod["rebuild"](row, "new text", "wiki_document", "switch")
    assert "<document>\nnew text\n</document>" in out["messages"][-1]["content"]
    assert out["label"] == "switch" and out["id"] == "x:wiki_document"
