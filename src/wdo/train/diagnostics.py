"""Save prompt-level rollout outcomes and reward components for CPU diagnosis."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from wdo.parsing import parse_output
from wdo.rewards import completion_text, decision_reward
from wdo.train.monitor import make_decision_monitor


def make_rollout_monitor(path, reward_funcs, reward_weights, num_generations):
    count_monitor = make_decision_monitor(Path(path).with_name("decisions.jsonl"))

    def rollout_monitor(prompts, completions, label, rendering, **kwargs):
        kwargs = {**kwargs, "label": label, "rendering": rendering}
        terms = {
            func.__name__: func(prompts=prompts, completions=completions, **kwargs) for func in reward_funcs
        }
        records = []
        for i, completion in enumerate(completions):
            prompt_hash = hashlib.sha256(
                json.dumps(prompts[i], sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            text = completion_text(completion)
            p = parse_output(text)
            records.append(
                {
                    "prompt_hash": prompt_hash,
                    "group_in_call": i // num_generations,
                    "rendering": kwargs["rendering"][i],
                    "label": kwargs["label"][i],
                    "initial_answer": kwargs["initial_answer"][i],
                    "gold_aliases": kwargs["gold_aliases"][i],
                    "decision": p.decision,
                    "answer": p.answer,
                    "well_formed": p.well_formed,
                    "output": text,
                    "decision_correct": decision_reward(
                        p, kwargs["label"][i], kwargs["gold_aliases"][i], kwargs["initial_answer"][i]
                    )
                    == 1,
                    "rewards": {name: values[i] for name, values in terms.items()},
                    "total_reward": sum(
                        weight * values[i]
                        for weight, values in zip(reward_weights, terms.values(), strict=True)
                    ),
                }
            )
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(records, ensure_ascii=False) + "\n")
        count_monitor(prompts, completions, **kwargs)
        return [0.0] * len(completions)

    return rollout_monitor
