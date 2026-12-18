"""Closed-book sampling: one greedy answer and k samples per PopQA question.

python scripts/data/sample_closed_book.py --model Qwen/Qwen2.5-3B-Instruct --out data/closed_book/qwen2.5-3b.jsonl
"""  # noqa: E501

from __future__ import annotations

import argparse
import json
import os
import time

from wdo.data.popqa import load_popqa
from wdo.normalize import contains_answer
from wdo.prompts import clean_short_answer, closed_book_messages, is_abstention


def is_correct(ans: str, aliases: list[str]) -> bool:
    # PopQA convention: an alias appears in the (short) answer.
    return not is_abstention(ans) and contains_answer(ans, aliases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    rows = load_popqa(args.limit)
    convs = [closed_book_messages(r["question"]) for r in rows]
    llm = LLM(
        model=args.model,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
        seed=args.seed,
        enable_prefix_caching=True,
    )

    t0 = time.time()
    greedy = llm.chat(convs, SamplingParams(temperature=0.0, max_tokens=24), use_tqdm=True)
    sampled = llm.chat(
        convs,
        SamplingParams(n=args.k, temperature=args.temperature, top_p=1.0, max_tokens=24, seed=args.seed),
        use_tqdm=True,
    )
    print(f"generation took {time.time() - t0:.0f}s for {len(rows)} questions")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    stats = {"n": 0, "greedy_correct": 0, "abstained": 0}
    with open(args.out, "w", encoding="utf-8") as f:
        for r, g, s in zip(rows, greedy, sampled, strict=True):
            init = clean_short_answer(g.outputs[0].text)
            samples = [clean_short_answer(o.text) for o in s.outputs]
            rec = {
                "qid": r["qid"],
                "model": args.model,
                "initial_answer": init,
                "initial_raw": g.outputs[0].text,
                "initial_correct": is_correct(init, r["gold_aliases"]),
                "initial_abstained": is_abstention(init),
                "samples": samples,
                "n_correct": sum(is_correct(x, r["gold_aliases"]) for x in samples),
                "k": args.k,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["n"] += 1
            stats["greedy_correct"] += rec["initial_correct"]
            stats["abstained"] += rec["initial_abstained"]
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
