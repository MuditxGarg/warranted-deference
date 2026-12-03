"""LoRA DPO on pairs of the model's own completions (R4).

python scripts/train_dpo.py --pairs data/self/qwen2.5-3b_base/dpo.jsonl --run-name qwen2.5-3b_dpo
"""

from __future__ import annotations

import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer

    pairs = [json.loads(line) for line in open(args.pairs, encoding="utf-8")]
    out_dir = os.path.join("checkpoints", args.run_name)
    cfg = DPOConfig(
        output_dir=out_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        beta=args.beta,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        bf16=True,
        max_length=1024,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        model_init_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
    )
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    trainer = DPOTrainer(
        model=args.model,
        args=cfg,
        train_dataset=Dataset.from_list(pairs).remove_columns("id"),
        peft_config=lora,
    )
    trainer.train()
    adapter_dir = os.path.join(out_dir, "adapter")
    trainer.save_model(adapter_dir)
    with open(os.path.join(out_dir, "train_config.json"), "w") as f:
        json.dump({**vars(args), "n_pairs": len(pairs)}, f, indent=2)
    with open(os.path.join(out_dir, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    print(f"saved adapter to {adapter_dir}")


if __name__ == "__main__":
    main()
