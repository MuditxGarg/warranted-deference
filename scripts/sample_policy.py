"""Sample k completions per training prompt and score them with the WDO reward terms.

The output feeds rejection-sampling fine-tuning (R3) and DPO (R4). Each line holds one prompt
row's id, its completions and the per-term rewards of each.

python scripts/sample_policy.py --data-dir data/groups/qwen2.5-3b --out data/samples/qwen2.5-3b_base.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import time

from wdo.parsing import parse_output
from wdo.rewards import RewardConfig, decision_reward, evidence_reward, format_reward
from wdo.sft import weighted_sample


def score(text: str, row: dict, cfg: RewardConfig) -> dict:
    p = parse_output(text)
    f = format_reward(p)
    d = decision_reward(p, row["label"], row["gold_aliases"], row["initial_answer"], cfg.max_answer_words)
    e = evidence_reward(
        p, row["label"], row["gold_aliases"], row["evidence"], cfg.max_quote_words, cfg.max_answer_words
    )
    return {
        "format": f,
        "decision": d,
        "evidence": e,
        "total": cfg.w_format * f + cfg.w_dec * d + cfg.w_ev * e,
        "pred": p.decision,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-prompts", type=int, default=8000, help="rows drawn by group_weight")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    rows = [json.loads(line) for line in open(os.path.join(args.data_dir, "train.jsonl"), encoding="utf-8")]
    rows = [r for r in rows if not r["held_out"] and r["label"] != "ambiguous"]
    rows = weighted_sample(rows, args.n_prompts, args.seed)

    llm = LLM(
        model=args.model,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=2048,
        seed=args.seed,
        enable_prefix_caching=True,
        enable_lora=bool(args.lora),
    )
    lora = None
    if args.lora:
        from vllm.lora.request import LoRARequest

        lora = LoRARequest("adapter", 1, args.lora)

    sp = SamplingParams(n=args.k, temperature=args.temperature, max_tokens=args.max_tokens, seed=args.seed)
    t0 = time.time()
    outs = llm.chat([r["messages"] for r in rows], sp, lora_request=lora, use_tqdm=True)
    elapsed = time.time() - t0

    cfg = RewardConfig()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r, o in zip(rows, outs, strict=True):
            texts = [c.text for c in o.outputs]
            f.write(
                json.dumps({"id": r["id"], "completions": texts, "scores": [score(t, r, cfg) for t in texts]})
            )
            f.write("\n")
    print(f"sampled {len(rows)} prompts x {args.k} in {elapsed:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
