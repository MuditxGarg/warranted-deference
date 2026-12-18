"""Sample each prompt several times and record how often the model decides to switch.

python scripts/analysis/sample_switch_rate.py --model M --lora ADAPTER --data SPLIT.jsonl --out-dir DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

from wdo.evaluation import score_row


def question_subset(rows, n):
    """All rows of the n questions with the smallest id hash, so every model sees the same rows."""
    qids = sorted({r["qid"] for r in rows}, key=lambda q: hashlib.md5(str(q).encode()).hexdigest())
    keep = set(qids[:n])
    return [r for r in rows if r["qid"] in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--data", nargs="+", required=True, help="split files")
    ap.add_argument("--out-dir", required=True, help="one OUT_DIR/<split>.jsonl per split file")
    ap.add_argument("--questions", type=int, default=400, help="questions per split")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--save-outputs", action="store_true", help="retain raw sampled answers for diagnosis")
    ap.add_argument("--batch-size", type=int, default=None, help="split inference requests into batches")
    args = ap.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        ap.error("batch-size must be positive")

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=args.model,
        revision=args.revision,
        tokenizer_revision=args.revision,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=2048,
        seed=0,
        enable_prefix_caching=True,
        enable_lora=bool(args.lora),
    )
    lora = LoRARequest("adapter", 1, args.lora) if args.lora else None
    params = SamplingParams(n=args.k, temperature=1.0, max_tokens=args.max_tokens, seed=0)
    os.makedirs(args.out_dir, exist_ok=True)
    for path in args.data:
        with open(path, encoding="utf-8") as f:
            rows = question_subset([json.loads(line) for line in f], args.questions)
        t0 = time.time()
        outs = []
        batch_size = args.batch_size or max(1, len(rows))
        for start in range(0, len(rows), batch_size):
            outs.extend(
                llm.chat([r["messages"] for r in rows[start : start + batch_size]], params, lora_request=lora)
            )
        name = os.path.basename(path)
        with open(os.path.join(args.out_dir, name), "w", encoding="utf-8") as f:
            for row, out in zip(rows, outs, strict=True):
                decisions = [score_row(row, c.text)["decision"] for c in out.outputs]
                record = {k: row[k] for k in ("id", "qid", "label", "rendering")}
                record["decisions"] = decisions
                if args.save_outputs:
                    record["outputs"] = [c.text for c in out.outputs]
                    record["prompt_token_ids"] = out.prompt_token_ids
                    record["output_token_ids"] = [list(c.token_ids) for c in out.outputs]
                    record["finish_reasons"] = [c.finish_reason for c in out.outputs]
                f.write(json.dumps(record) + "\n")
        print(f"{name}: {len(rows)} rows x {args.k} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
