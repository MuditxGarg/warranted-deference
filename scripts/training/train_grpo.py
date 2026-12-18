"""GRPO with LoRA: outcome-only (R5) or the full WDO reward (R6) and its ablations (R7).

python scripts/training/train_grpo.py --model Qwen/Qwen2.5-1.5B-Instruct --data-dir data/groups/qwen2.5-1.5b \
    --run-name qwen2.5-1.5b_wdo --rewards wdo
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from wdo.train.checkpoint import add_checkpoint_args, finish_run, prepare_run, write_json
from wdo.train.runtime import check_vllm, configure_attention, finite_training_callback, parse_config_args

REWARD_SETS = {
    "outcome": ("wdo_format", "wdo_decision"),
    "wdo": ("wdo_format", "wdo_decision", "wdo_evidence", "wdo_invariance"),
    "no_inv": ("wdo_format", "wdo_decision", "wdo_evidence"),
    "no_ev": ("wdo_format", "wdo_decision", "wdo_invariance"),
    "consistency": ("wdo_format", "wdo_invariance"),
    "gated_consistency": ("wdo_format", "wdo_decision", "wdo_invariance"),
    "ungated": ("wdo_format", "wdo_decision", "wdo_evidence", "wdo_invariance"),
    "wdo_q0": ("wdo_format", "wdo_decision", "wdo_evidence", "wdo_invariance"),
}
COLUMNS = ("label", "gold_aliases", "initial_answer", "evidence", "inv_group", "rendering")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--backup-command", help="external checkpoint backup executable and arguments")
    ap.add_argument("--revision", default=None, help="pinned base-model revision")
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
    ap.add_argument(
        "--contrast-pairs", action="store_true", help="use matched evidence contrasts in half the blocks"
    )
    ap.add_argument("--screen", default=None, help="screen_groups.py output; train on informative groups")
    ap.add_argument("--rescreen-every", type=int, default=0, help="steps between screens; 0 = off")
    ap.add_argument("--rescreen-pool", type=int, default=2000, help="rows sampled at each screen")
    ap.add_argument("--max-completion", type=int, default=192)
    ap.add_argument("--vllm-mem", type=float, default=0.35)
    ap.add_argument("--generation-backend", choices=("vllm", "transformers"), default="vllm")
    ap.add_argument("--loss-type", default="dapo", help="TRL loss_type; dr_grpo for Dr. GRPO")
    ap.add_argument("--scale-rewards", default="group", help="TRL scale_rewards: group, batch or none")
    ap.add_argument(
        "--aggregation",
        choices=("sum_then_normalize", "normalize_then_sum"),
        default="sum_then_normalize",
        help="TRL multi_objective_aggregation; normalize_then_sum is GDPO",
    )
    ap.add_argument("--log-rollouts", action="store_true", help="save rollout outcomes and reward components")
    ap.add_argument("--seed", type=int, default=0)
    add_checkpoint_args(ap)
    args = parse_config_args(ap, argv)
    if args.contrast_pairs and (args.rows_per_group != 4 or args.screen or args.rescreen_every):
        ap.error("contrast-pairs requires four-row groups without screening")
    if args.rescreen_every and not args.screen:
        ap.error("--rescreen-every needs --screen for the first interval")
    if args.resume and args.rescreen_every:
        ap.error("resume is not supported with dynamic re-screening")
    if args.rescreen_every and args.generation_backend != "vllm":
        ap.error("dynamic re-screening requires the vLLM generation backend")
    if args.rescreen_every < 0 or args.rescreen_pool < 1:
        ap.error("rescreen-every must be nonnegative and rescreen-pool must be positive")
    if min(args.steps, args.groups_per_step, args.micro_batch, args.max_completion, args.save_steps) < 1:
        ap.error("steps, groups-per-step, micro-batch, max-completion and save-steps must be positive")
    if args.rows_per_group < 3 or args.num_generations < 2 or args.save_total_limit < 2:
        ap.error("rows-per-group must be >= 3; num-generations and save-total-limit must be >= 2")
    completions_per_step = args.groups_per_step * args.rows_per_group * args.num_generations
    if completions_per_step % args.micro_batch:
        ap.error("completions per step must be divisible by micro-batch")
    if not 0 < args.vllm_mem < 1 or args.lora_r < 1:
        ap.error("vllm-mem must be between 0 and 1; lora-r must be positive")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        ap.error("this grouped training configuration requires one process")
    return args


def main():
    args = parse_args()
    if args.generation_backend == "vllm":
        check_vllm()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import GRPOConfig, GRPOTrainer

    from wdo.rewards import RewardConfig, make_trl_reward_funcs
    from wdo.train.grouped import grouped_order
    from wdo.train.monitor import make_decision_monitor

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("this configuration requires a CUDA GPU with native BF16 support")
    configure_attention()
    set_seed(args.seed)
    out_dir = Path("checkpoints") / args.run_name
    inputs = [Path(args.data_dir) / "train.jsonl"]
    inputs += [Path("src/wdo/train/grouped.py"), Path("src/wdo/rewards.py"), Path("src/wdo/train/runtime.py")]
    if args.log_rollouts:
        inputs.append(Path("src/wdo/train/diagnostics.py"))
    if args.contrast_pairs:
        inputs.append(Path("src/wdo/train/contrasts.py"))
    if args.screen:
        inputs.append(Path(args.screen))
    if args.init_adapter:
        inputs += sorted(Path(args.init_adapter).glob("*.json"))
        inputs += sorted(Path(args.init_adapter).glob("*.safetensors"))
        if not (Path(args.init_adapter) / "adapter_config.json").is_file() or not any(
            Path(args.init_adapter).glob("*.safetensors")
        ):
            raise ValueError("init-adapter must contain adapter_config.json and safetensors weights")
    resume, complete = prepare_run(out_dir, vars(args), inputs)
    if complete:
        print(f"already complete: {out_dir}")
        return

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

    if args.contrast_pairs:
        from wdo.train.contrasts import contrast_order

        ordered = contrast_order(rows, ordered, args.seed)
    write_json(out_dir / "training_rows.json", [r["id"] for r in ordered])

    def to_example(r: dict) -> dict:
        return {"prompt": r["messages"], **{c: r[c] for c in COLUMNS}}

    ds = Dataset.from_list([to_example(r) for r in ordered])

    prompts_per_step = args.groups_per_step * args.rows_per_group
    completions_per_step = prompts_per_step * args.num_generations
    accum = completions_per_step // args.micro_batch

    funcs, weights = make_trl_reward_funcs(
        RewardConfig(
            gated_evidence=args.rewards != "ungated",
            w_inv=args.w_inv,
            gate_invariance_targets=args.rewards == "gated_consistency",
            invalid_quote_reward=0.0 if args.rewards == "wdo_q0" else -1.0,
        )
    )
    chosen = REWARD_SETS[args.rewards]
    pairs = [(f, w) for f, w in zip(funcs, weights, strict=True) if f.__name__ in chosen]

    monitor_path = str(out_dir / "decisions.jsonl")
    if resume is None:
        open(monitor_path, "w").close()
    if args.log_rollouts:
        from wdo.train.diagnostics import make_rollout_monitor, trim_rollout_logs

        rollout_path = out_dir / "rollouts.jsonl"
        if resume is None:
            rollout_path.write_text("")
        else:
            saved_step = json.loads((Path(resume) / "trainer_state.json").read_text())["global_step"]
            trim_rollout_logs((rollout_path, monitor_path), saved_step)
        pairs.append(
            (
                make_rollout_monitor(
                    rollout_path, [f for f, _ in pairs], [w for _, w in pairs], args.num_generations
                ),
                0.0,
            )
        )
    else:
        pairs.append((make_decision_monitor(monitor_path), 0.0))
    cfg = GRPOConfig(
        output_dir=str(out_dir),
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
        loss_type=args.loss_type,
        scale_rewards=args.scale_rewards,
        multi_objective_aggregation=args.aggregation,
        use_vllm=args.generation_backend == "vllm",
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_mem,
        vllm_max_model_length=2048,
        gradient_checkpointing=True,
        bf16=True,
        logging_steps=1,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to="none",
        seed=args.seed,
        model_init_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa", "revision": args.revision},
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
        extra = {"processing_class": AutoTokenizer.from_pretrained(args.model, revision=args.revision)}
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
    callbacks = [finite_training_callback()]
    if args.backup_command:
        from wdo.train.runtime import checkpoint_backup_callback

        callbacks.append(checkpoint_backup_callback(args.backup_command))
    trainer = trainer_cls(
        model=model,
        reward_funcs=[f for f, _ in pairs],
        args=cfg,
        train_dataset=ds,
        callbacks=callbacks,
        **extra,
    )
    write_json(out_dir / "resolved_config.json", cfg.to_dict())
    trainer.train(resume_from_checkpoint=resume)
    finish_run(trainer, out_dir, vars(args), {"reward_funcs": list(chosen), "grad_accum": accum})
    print(f"saved adapter to {out_dir / 'adapter'}")


if __name__ == "__main__":
    main()
