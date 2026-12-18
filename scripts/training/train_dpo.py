"""Train a LoRA adapter on chosen and rejected responses using DPO.

python scripts/training/train_dpo.py --pairs data/self/qwen2.5-3b_base/dpo.jsonl --run-name qwen2.5-3b_dpo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wdo.train.checkpoint import add_checkpoint_args, check_lengths, finish_run, prepare_run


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
    add_checkpoint_args(ap)
    args = ap.parse_args()
    if args.save_steps < 1 or args.save_total_limit < 2 or args.batch_size < 1 or args.grad_accum < 1:
        ap.error("save-steps/batch-size/grad-accum must be positive; save-total-limit must be at least 2")

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, set_seed
    from trl import DPOConfig, DPOTrainer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("this configuration requires a CUDA GPU with native BF16 support")
    set_seed(args.seed)
    out_dir = Path("checkpoints") / args.run_name
    resume, complete = prepare_run(out_dir, vars(args), [Path(args.pairs)])
    if complete:
        print(f"already complete: {out_dir}")
        return
    pairs = [json.loads(line) for line in open(args.pairs, encoding="utf-8")]
    if not pairs:
        raise ValueError("preference data must be nonempty")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    check_lengths(pairs, tokenizer)
    cfg = DPOConfig(
        output_dir=str(out_dir),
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
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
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
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=resume)
    finish_run(trainer, out_dir, vars(args), {"n_pairs": len(pairs)})
    print(f"saved adapter to {out_dir / 'adapter'}")


if __name__ == "__main__":
    main()
