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
        ids = list(tok.encode("\n", add_special_tokens=False))
        _NEWLINE_CACHE[key] = sorted(set(ids[-1:])) if ids else []
    return _NEWLINE_CACHE[key]


@torch.no_grad()
def evaluate(target, task, examples, batch_size: int, max_new_cap: int, device) -> tuple[float, list[str]]:
    tok, model = target.tok, target.model
    model.eval()
    prompts = [task.prompt(e.x) for e in examples]
    ans_len = max(len(x) for x in tok([" " + e.y for e in examples], add_special_tokens=False)["input_ids"])
    max_new = min(max_new_cap, ans_len + 2)
    stop_ids = set(newline_ids(tok) + ([tok.eos_token_id] if tok.eos_token_id is not None else []))

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    preds = [""] * len(prompts)
    for s in range(0, len(order), batch_size):
        chunk = order[s: s + batch_size]
        enc = tok([prompts[i] for i in chunk], return_tensors="pt", padding=True).to(device)
        ids = enc["input_ids"]
        mask = enc["attention_mask"]
        finished = [False] * ids.shape[0]
        gen_toks = []
        pkv = None
        for step in range(max_new):
            inp = ids if step == 0 else nxt
            out = model(input_ids=inp, attention_mask=mask, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_toks.append(nxt.cpu())
            if stop_ids:
                nxt_list = gen_toks[-1].squeeze(-1).tolist()
                finished = [f or (t in stop_ids) for f, t in zip(finished, nxt_list)]
                if all(finished):
                    break
            mask = torch.cat([mask, torch.ones_like(nxt)], dim=1)
        gen = torch.cat(gen_toks, dim=1) if gen_toks else ids[:, :0].cpu()
        texts = [tok.decode(row, skip_special_tokens=True) for row in gen.tolist()]
        for i, t in zip(chunk, texts):
            preds[i] = t.split("\n")[0].strip()
    acc = sum(p == e.y.strip() for p, e in zip(preds, examples)) / max(1, len(examples))
    return acc, preds
