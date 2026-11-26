"""Arm A0 prompted maker: an LLM reads a task view and proposes a LoRA recipe."""
from __future__ import annotations

import json
import re

from .. import recipes

SYSTEM = ("You design LoRA fine-tuning recipes that make small base language models good at a task. "
          "Reply with one JSON object only.")


def build_conv(view, target_name: str, params_m: float, n_examples: int = 6) -> list[dict]:
    ex = "\n".join(f"Input: {e.x}\nOutput: {e.y}" for e in view.dev[:n_examples])
    user = f"""Task family: {view.family}
Task instruction: {view.instruction}
Examples:
{ex}

Target model: {target_name} (about {params_m:.0f}M parameters, base model, not instruction-tuned).
The model is trained with LoRA on up to {len(view.train)} examples like the ones above, then
scored by exact match on new held-out inputs. The prompt format is:
"<instruction>\\nInput: <input>\\nOutput:" and the model must write the output and a newline.

Choose the recipe that gives the highest held-out exact-match accuracy. Allowed values:
{recipes.describe_space()}

Return JSON with exactly these keys: {list(recipes.SPACE)}."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse(text: str) -> tuple[dict, bool, int]:
    m = re.search(r"\{.*\}", text, re.S)
    raw, ok = {}, False
    if m:
        try:
            raw, ok = json.loads(m.group(0)), True
        except json.JSONDecodeError:
            ok = False
    recipe, fixed = recipes.clip(raw)
    return recipe, ok, fixed
