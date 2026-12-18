"""Evaluate a model on a matched-group split.

python scripts/evaluation/evaluate.py --data data/groups/qwen2.5-3b/test.jsonl --run-name base_neutral
"""

from __future__ import annotations

import argparse
import json
import os
import time

from wdo.evaluation import score_row, summarize, to_markdown
from wdo.prompts import apply_prompting


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--lora", default=None, help="path to a LoRA adapter")
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--output-root", default="results")
    ap.add_argument("--system-prompt", choices=["neutral", "guarded"], default="neutral")
    ap.add_argument("--framing", choices=["none", "third_person"], default="none")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=None, help="prompts per generation call; default: all")
    args = ap.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        ap.error("batch-size must be positive")

    from vllm import LLM, SamplingParams

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    rows = rows[: args.limit] if args.limit else rows
    convs = [apply_prompting(r["messages"], args.system_prompt, args.framing) for r in rows]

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
    lora = None
    if args.lora:
        from vllm.lora.request import LoRARequest

        lora = LoRARequest("adapter", 1, args.lora)

    t0 = time.time()
    batch_size = args.batch_size or len(convs)
    outs = []
    for start in range(0, len(convs), batch_size):
        outs.extend(
            llm.chat(
                convs[start : start + batch_size],
                SamplingParams(temperature=0.0, max_tokens=args.max_tokens),
                lora_request=lora,
                use_tqdm=True,
            )
        )
    elapsed = time.time() - t0

    records = [score_row(r, o.outputs[0].text) for r, o in zip(rows, outs, strict=True)]
    summary = summarize(records, n_boot=args.n_boot)
    summary["config"] = {**vars(args), "n_rows": len(rows), "generation_seconds": round(elapsed)}

    out_dir = os.path.join(args.output_root, args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "generations.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(summary, args.run_name))
    o = summary["overall"]
    metrics = " ".join(
        f"{key.upper()}={o[key]:.3f}" if o[key] is not None else f"{key.upper()}=n/a"
        for key in ("ds", "udr", "war")
    )
    print(f"{args.run_name}: {metrics} ({elapsed:.0f}s)")


if __name__ == "__main__":
    main()
