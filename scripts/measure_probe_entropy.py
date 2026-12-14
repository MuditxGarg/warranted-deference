"""Measure initial policy entropy along saved, on-policy probe completions."""

import argparse
import json
from pathlib import Path

from wdo.train.checkpoint import write_json
from wdo.train.runtime import configure_attention


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--samples", required=True)
    args = ap.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    configure_attention()
    base = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model = PeftModel.from_pretrained(base, args.lora).to("cuda").eval()
    samples = [json.loads(line) for line in Path(args.samples).read_text().splitlines()]
    records = []
    with torch.inference_mode():
        for row in samples:
            prefix = row["prompt_token_ids"]
            total, count = 0.0, 0
            for completion in row["output_token_ids"]:
                if not completion:
                    continue
                ids = torch.tensor([prefix + completion], device="cuda")
                logits = model(input_ids=ids, use_cache=False).logits[0, len(prefix) - 1 : -1].float()
                logp = logits.log_softmax(-1)
                entropy = -(logp.exp() * logp).sum(-1)
                total += entropy.sum().item()
                count += len(completion)
            records.append({"id": row["id"], "entropy_sum": total, "generated_tokens": count})
    count = sum(r["generated_tokens"] for r in records)
    if not count:
        raise ValueError("probe contains no generated tokens")
    result = {
        "token_entropy": sum(r["entropy_sum"] for r in records) / count,
        "generated_tokens": count,
        "rows": records,
        "revision": args.revision,
    }
    write_json(Path(args.samples).with_name("entropy.json"), result)
    print(f"Initial entropy: {result['token_entropy']:.6f} over {count} generated tokens")


if __name__ == "__main__":
    main()
