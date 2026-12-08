"""Evaluate ordinary QA accuracy with identical prompts for base and adapted models."""

from __future__ import annotations

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

from wdo.capability import SCORING_VERSION, score, summarize
from wdo.train.checkpoint import file_hash, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--lora")
    ap.add_argument("--data-dir", default="tmp/capability/data")
    ap.add_argument("--output-dir", default="tmp/capability/results")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--gsm8k-max-tokens", type=int, default=1024)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    args = ap.parse_args()
    if args.batch_size < 1 or not 1 <= args.gsm8k_max_tokens < 4096:
        ap.error("Use a positive batch size and a GSM8K token limit below 4096")

    data = {name: Path(args.data_dir) / f"{name}.jsonl" for name in ("mmlu", "gsm8k", "popqa")}
    adapter_files = {}
    if args.lora:
        adapter = Path(args.lora)
        if not (adapter / "adapter_config.json").is_file() or not list(adapter.glob("*.safetensors")):
            ap.error(f"Missing adapter configuration or weights: {adapter}")
        adapter_config = json.loads((adapter / "adapter_config.json").read_text())
        if adapter_config.get("base_model_name_or_path") != args.model:
            ap.error("Adapter base model does not match --model; use its original base-model ID")
        adapter_files = {p.name: file_hash(p) for p in sorted(adapter.iterdir()) if p.is_file()}
    code = [Path(__file__)]
    source = Path(__file__).resolve().parents[1] / "src/wdo"
    code.extend(
        source / name for name in ("capability.py", "normalize.py", "prompts.py", "train/checkpoint.py")
    )
    config = {
        **vars(args),
        "data_sha256": {k: file_hash(p) for k, p in data.items()},
        "adapter_sha256": adapter_files,
        "code_sha256": {p.name: file_hash(p) for p in code},
        "temperature": 0,
        "scoring_version": SCORING_VERSION,
        "seed": 0,
        "dtype": "bfloat16",
        "max_model_len": 4096,
        "runtime": {name: version(name) for name in ("vllm", "torch", "transformers", "peft")},
    }
    out = Path(args.output_dir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        ap.error("Saved run has different inputs or settings; choose a new run name")
    write_json(config_path, config)
    if (out / "metrics.json").exists():
        print(f"{args.run_name}: already complete with matching inputs and settings")
        return

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        seed=0,
        max_model_len=4096,
        gpu_memory_utilization=args.gpu_mem,
        enable_prefix_caching=True,
        enable_lora=bool(args.lora),
        max_lora_rank=64,
    )
    lora = LoRARequest("adapter", 1, args.lora) if args.lora else None
    metrics = {}
    for benchmark, path in data.items():
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Empty or duplicate questions in {path}")
        directory = out / benchmark
        directory.mkdir(exist_ok=True)
        max_tokens = {"mmlu": 16, "gsm8k": args.gsm8k_max_tokens, "popqa": 24}[benchmark]
        records = []
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            saved = directory / f"batch_{start:05d}.json"
            if saved.exists():
                scored = json.loads(saved.read_text())
                if [r["id"] for r in scored] != [r["id"] for r in batch]:
                    raise ValueError(f"Saved batch IDs differ: {saved}")
            else:
                t0 = time.monotonic()
                outputs = llm.chat(
                    [r["messages"] for r in batch],
                    SamplingParams(temperature=0, max_tokens=max_tokens),
                    lora_request=lora,
                )
                scored = []
                for row, output in zip(batch, outputs, strict=True):
                    completion = output.outputs[0]
                    scored.append(
                        {
                            **score(row, completion.text),
                            "finish_reason": completion.finish_reason,
                            "output_tokens": len(completion.token_ids),
                        }
                    )
                write_json(saved, scored)
                print(
                    f"{benchmark}: {start + len(batch)}/{len(rows)} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )
            records.extend(scored)
        metrics[benchmark] = summarize(records)
        print(f"{args.run_name} {benchmark}: {metrics[benchmark]}", flush=True)
    write_json(out / "metrics.json", metrics)


if __name__ == "__main__":
    main()
