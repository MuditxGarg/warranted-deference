"""GRPO trainer that re-screens training groups against the current policy."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence

from trl import GRPOTrainer

from wdo.rewards import RewardConfig
from wdo.sft import weighted_sample
from wdo.train.rescreen import RescreenQueue
from wdo.train.screen import score_completion, screen_rows


class RescreenGRPOTrainer(GRPOTrainer):
    """Draws each generation batch from a queue that is refreshed every `queue.every` steps."""

    def __init__(
        self,
        *args,
        queue: RescreenQueue,
        to_example: Callable[[dict], dict],
        pool_rows: int,
        log_path: str,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.queue = queue
        self.to_example = to_example
        self.pool_rows = pool_rows
        self.log_path = log_path
        self.last_screen = 0
        self.candidates: Sequence[dict] = [
            r for r in queue.rows if not r["held_out"] and r["label"] != "ambiguous"
        ]
        open(log_path, "w").close()

    def _rescreen(self, step: int) -> None:
        t0 = time.time()
        if step != self._last_loaded_step:
            self.vllm_generation.sync_weights()
            self._last_loaded_step = step
        pool = weighted_sample(self.candidates, self.pool_rows, self.queue.seed + step)
        tok = self.processing_class
        texts = [
            tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in pool
        ]
        ids = tok(texts, add_special_tokens=False)["input_ids"]
        k = self.num_generations
        repeated = [p for p in ids for _ in range(k)]  # TRL expects each prompt k times
        _, completions, _, _ = self.vllm_generation.generate(prompts=repeated, images=None, num_generations=k)
        if len(completions) != k * len(pool):
            raise RuntimeError(f"expected {k * len(pool)} completions, got {len(completions)}")
        decoded = tok.batch_decode(completions, skip_special_tokens=True)
        cfg = RewardConfig()
        samples = [
            {
                "id": r["id"],
                "scores": [score_completion(t, r, cfg) for t in decoded[i * k : (i + 1) * k]],
            }
            for i, r in enumerate(pool)
        ]
        result = screen_rows(samples)
        replaced = self.queue.refresh(set(result["row_ids"]), step)
        entry = {k: v for k, v in result.items() if k != "row_ids"}
        entry.update(step=step, replaced=replaced, seconds=round(time.time() - t0, 1))
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def _generate_and_score_completions(self, inputs):
        if not self.model.training:
            return super()._generate_and_score_completions(inputs)
        step = self.state.global_step
        if step > 0 and step % self.queue.every == 0 and step != self.last_screen:
            self._rescreen(step)
            self.last_screen = step
        rows = self.queue.take(len(inputs) // self.num_generations)
        batch = [self.to_example(r) for r in rows for _ in range(self.num_generations)]
        return super()._generate_and_score_completions(batch)
