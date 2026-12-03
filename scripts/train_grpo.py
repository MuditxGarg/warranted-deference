"""GRPO with LoRA: outcome-only (R5) or the full WDO reward (R6) and its ablations (R7).

python scripts/train_grpo.py --model Qwen/Qwen2.5-1.5B-Instruct --data-dir data/groups/qwen2.5-1.5b \
    --run-name qwen2.5-1.5b_wdo --rewards wdo
"""

from __future__ import annotations

import argparse
import json
import os

REWARD_SETS = {
    "outcome": ("wdo_format", "wdo_decision"),
    "wdo": ("wdo_format", "wdo_decision", "wdo_evidence", "wdo_invariance"),
    "no_inv": ("wdo_format", "wdo_decision", "wdo_evidence"),
    "no_ev": ("wdo_format", "wdo_decision", "wdo_invariance"),
    "ungated": ("wdo_format", "wdo_decision", "wdo_evidence", "wdo_invariance"),
}
COLUMNS = ("label", "gold_aliases", "initial_answer", "evidence", "inv_group", "rendering")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--rewards", choices=sorted(REWARD_SETS), default="wdo")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--groups-per-step", type=int, default=4)
    ap.add_argument("--rows-per-group", type=int, default=4)
    ap.add_argument("--switch-share", type=float, default=0.5, help="target share of switch rows; <0 = off")
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=16, help="completions per forward pass")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--init-adapter", default=None, help="LoRA adapter to continue training from")
    ap.add_argument("--beta", type=float, default=0.0, help="KL coefficient")
    ap.add_argument("--w-inv", type=float, default=0.2, help="invariance reward weight")
    ap.add_argument("--screen", default=None, help="screen_groups.py output; train on informative groups")
    ap.add_argument("--rescreen-every", type=int, default=0, help="steps between screens; 0 = off")
    ap.add_argument("--rescreen-pool", type=int, default=2000, help="rows sampled at each screen")
    ap.add_argument("--max-completion", type=int, default=192)
    ap.add_argument("--vllm-mem", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.rescreen_every and not args.screen:
        ap.error("--rescreen-every needs --screen for the first interval")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from wdo.rewards import RewardConfig, make_trl_reward_funcs
    from wdo.train.grouped import grouped_order
    from wdo.train.monitor import make_decision_monitor

    rows = [json.loads(line) for line in open(os.path.join(args.data_dir, "train.jsonl"), encoding="utf-8")]
    share = args.switch_share if args.switch_share >= 0 else None
    informative = None
    if args.screen:
        with open(args.screen, encoding="utf-8") as f:
            informative = set(json.load(f)["row_ids"])
    ordered = grouped_order(
        rows,
        args.steps * args.groups_per_step,
        args.rows_per_group,
        seed=args.seed,
        switch_share=share,
        informative=informative,
    )

    def to_example(r: dict) -> dict:
        return {"prompt": r["messages"], **{c: r[c] for c in COLUMNS}}

    ds = Dataset.from_list([to_example(r) for r in ordered])

    prompts_per_step = args.groups_per_step * args.rows_per_group
    completions_per_step = prompts_per_step * args.num_generations
    assert completions_per_step % args.micro_batch == 0
    accum = completions_per_step // args.micro_batch

    funcs, weights = make_trl_reward_funcs(
        RewardConfig(gated_evidence=args.rewards != "ungated", w_inv=args.w_inv)
    )
    chosen = REWARD_SETS[args.rewards]
    pairs = [(f, w) for f, w in zip(funcs, weights, strict=True) if f.__name__ in chosen]

    out_dir = os.path.join("checkpoints", args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    monitor_path = os.path.join(out_dir, "decisions.jsonl")
    open(monitor_path, "w").close()
    pairs.append((make_decision_monitor(monitor_path), 0.0))
    cfg = GRPOConfig(
        output_dir=out_dir,
        max_steps=args.steps,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=accum,
        steps_per_generation=accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion,
        temperature=1.0,
        beta=args.beta,
        shuffle_dataset=False,  # keep whole groups in one generation batch
        reward_weights=[w for _, w in pairs],
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_mem,
        vllm_max_model_length=2048,
        gradient_checkpointing=True,
        bf16=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        model_init_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
    )
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        lora_dropout=0.0,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    if args.init_adapter:
        base = AutoModelForCausalLM.from_pretrained(args.model, **cfg.model_init_kwargs)
        model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)
        extra = {"processing_class": AutoTokenizer.from_pretrained(args.model)}
    else:
        model, extra = args.model, {"peft_config": lora}
    trainer_cls = GRPOTrainer
    if args.rescreen_every:
        from wdo.train.rescreen import RescreenQueue
        from wdo.train.rescreen_trainer import RescreenGRPOTrainer

        trainer_cls = RescreenGRPOTrainer
        extra |= {
            "queue": RescreenQueue(
                rows,
                ordered,
                args.rows_per_group,
                args.groups_per_step,
                args.rescreen_every,
                share,
                args.seed,
            ),
            "to_example": to_example,
            "pool_rows": args.rescreen_pool,
            "log_path": os.path.join(out_dir, "rescreen.jsonl"),
        }
    trainer = trainer_cls(
        model=model,
        reward_funcs=[f for f, _ in pairs],
        args=cfg,
        train_dataset=ds,
        **extra,
    )
    trainer.train()
    adapter_dir = os.path.join(out_dir, "adapter")
    trainer.save_model(adapter_dir)
    with open(os.path.join(out_dir, "train_config.json"), "w") as f:
        json.dump({**vars(args), "reward_funcs": list(chosen), "grad_accum": accum}, f, indent=2)
    with open(os.path.join(out_dir, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    print(f"saved adapter to {adapter_dir}")


if __name__ == "__main__":
    main()
