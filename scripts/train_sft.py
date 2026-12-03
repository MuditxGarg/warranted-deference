"""LoRA SFT on oracle targets (R2), or on prebuilt examples such as RFT data (R3).

python scripts/train_sft.py --data-dir data/groups/qwen2.5-3b --run-name qwen2.5-3b_sft --n-train 16000
python scripts/train_sft.py --data-dir data/groups/qwen2.5-3b --run-name qwen2.5-3b_rft \
    --examples data/self/qwen2.5-3b_base/rft.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from wdo.sft import label_balanced_sample, sft_examples, weighted_sample
from wdo.train.checkpoint import add_checkpoint_args, check_lengths, finish_run, prepare_run


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--n-train", type=int, default=16000, help="rows drawn by group_weight")
    ap.add_argument("--balance-labels", action="store_true", help="equal hold and switch rows")
    ap.add_argument("--examples", default=None, help="prebuilt prompt/completion jsonl")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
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
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("this configuration requires a CUDA GPU with native BF16 support")
    set_seed(args.seed)
    inputs = [
        Path(args.data_dir) / "val.jsonl",
        Path(args.examples) if args.examples else Path(args.data_dir) / "train.jsonl",
    ]
    out_dir = Path("checkpoints") / args.run_name
    resume, complete = prepare_run(out_dir, vars(args), inputs)
    if complete:
        print(f"already complete: {out_dir}")
        return
    if args.examples:
        train = load(args.examples)
    else:
        train_rows = [r for r in load(os.path.join(args.data_dir, "train.jsonl")) if not r["held_out"]]
        train_rows = [r for r in train_rows if r["label"] != "ambiguous"]
        sampler = label_balanced_sample if args.balance_labels else weighted_sample
        train = sft_examples(sampler(train_rows, args.n_train, args.seed))
    val = sft_examples(load(os.path.join(args.data_dir, "val.jsonl")))
    if not train or not val:
        raise ValueError("training and validation data must be nonempty")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    check_lengths(train + val, tokenizer)
    cfg = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        bf16=True,
        max_length=1024,
        completion_only_loss=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=200,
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
    trainer = SFTTrainer(
        model=args.model,
        args=cfg,
        train_dataset=Dataset.from_list(train).remove_columns("id"),
        eval_dataset=Dataset.from_list(val).remove_columns("id"),
        peft_config=lora,
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=resume)
    finish_run(trainer, out_dir, vars(args), {"n_train_examples": len(train), "n_val_examples": len(val)})
    print(f"saved adapter to {out_dir / 'adapter'}")


if __name__ == "__main__":
    main()
