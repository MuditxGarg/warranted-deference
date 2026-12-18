"""Fetch the introduction of each subject's Wikipedia page for the questions in a groups directory.

python scripts/data/fetch_wikipedia_extracts.py --groups DIR --out data/external/wikipedia_extracts.jsonl

Titles come from PopQA (`s_wiki_title`). Requests are sequential and rate limited.
"""

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "course-research-script/0.1 (non-commercial, low rate)"}


def question_ids(groups_dir):
    qids = set()
    for split in ("train", "val", "test", "hard"):
        path = Path(groups_dir) / f"{split}.jsonl"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                qids.update(json.loads(line)["qid"] for line in f)
    return qids


def titles_for(qids):
    from datasets import load_dataset

    rows = load_dataset("akariasai/PopQA", split="test")
    return {str(r["id"]): r["s_wiki_title"] for r in rows if str(r["id"]) in qids}


def fetch(titles):
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "exintro": 1,
        "explaintext": 1,
        "redirects": 1,
        "titles": "|".join(titles),
    }
    request = urllib.request.Request(f"{API}?{urllib.parse.urlencode(params)}", headers=HEADERS)
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = json.load(response)["query"]
            break
        except urllib.error.HTTPError as error:
            if error.code not in (429, 503) or attempt == 7:
                raise
            time.sleep(float(error.headers.get("Retry-After", 30 * (attempt + 1))))
    alias = {}
    for key in ("normalized", "redirects"):
        for item in data.get(key, []):
            alias[item["from"]] = item["to"]
    pages = {p["title"]: p.get("extract", "") for p in data["pages"].values()}
    out = {}
    for title in titles:
        resolved = title
        for _ in range(2):
            resolved = alias.get(resolved, resolved)
        out[title] = pages.get(resolved, "")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--pause", type=float, default=2.0)
    args = ap.parse_args()
    by_qid = titles_for(question_ids(args.groups))
    unique = sorted(set(by_qid.values()))
    done = {}
    out = Path(args.out)
    if out.exists():
        with open(out, encoding="utf-8") as f:
            done = {json.loads(line)["title"]: json.loads(line)["extract"] for line in f}
    todo = [t for t in unique if t not in done]
    print(f"{len(by_qid)} questions, {len(unique)} titles, {len(todo)} to fetch")
    with open(out, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), args.batch):
            for title, extract in fetch(todo[i : i + args.batch]).items():
                f.write(json.dumps({"title": title, "extract": extract}, ensure_ascii=False) + "\n")
            f.flush()
            time.sleep(args.pause)
    with open(out.with_suffix(".qids.json"), "w", encoding="utf-8") as f:
        json.dump(by_qid, f)


if __name__ == "__main__":
    main()
