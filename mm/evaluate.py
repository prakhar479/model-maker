"""Exact-match evaluation with batched greedy decoding.

Generation stops at the first newline token. Prompts are sorted by length so a
batch carries little left padding. Large batches suit the GB10: decode is
bandwidth-bound, so more rows per weight read is nearly free.
"""
from __future__ import annotations

import torch

_NEWLINE_CACHE: dict = {}


def newline_ids(tok) -> list[int]:
    key = (getattr(tok, "name_or_path", ""), len(tok))
    if key not in _NEWLINE_CACHE:
        texts = tok.batch_decode([[i] for i in range(len(tok))])
        _NEWLINE_CACHE[key] = [i for i, t in enumerate(texts) if "\n" in t]
    return _NEWLINE_CACHE[key]


@torch.inference_mode()
def evaluate(target, task, examples, batch_size: int, max_new_cap: int, device) -> tuple[float, list[str]]:
    from transformers import GenerationConfig

    tok, model = target.tok, target.model
    prompts = [task.prompt(e.x) for e in examples]
    ans_len = max(len(x) for x in tok([" " + e.y for e in examples], add_special_tokens=False)["input_ids"])
    eos = sorted(set(newline_ids(tok) + ([tok.eos_token_id] if tok.eos_token_id is not None else [])))
    gc = GenerationConfig(max_new_tokens=min(max_new_cap, ans_len + 2), do_sample=False,
                          eos_token_id=eos, pad_token_id=tok.pad_token_id)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    preds = [""] * len(prompts)
    for s in range(0, len(order), batch_size):
        chunk = order[s: s + batch_size]
        enc = tok([prompts[i] for i in chunk], return_tensors="pt", padding=True).to(device)
        out = model.generate(**enc, generation_config=gc)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, t in zip(chunk, texts):
            preds[i] = t.split("\n")[0].strip()
    acc = sum(p == e.y.strip() for p, e in zip(preds, examples)) / max(1, len(examples))
    return acc, preds
