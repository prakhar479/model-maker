"""Tokenisation and device-resident training batches.

The selected training subset is padded once and moved to the GPU once per job.
Each step only indexes into it and trims to the batch's longest row, so there is
no per-step host-to-device traffic and almost no padding (prompts are short).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import torch


@dataclass
class EncodedPool:
    ids: list[list[int]]
    n_prompt: list[int]

    @property
    def lengths(self) -> list[int]:
        return [len(x) for x in self.ids]


def encode(tok, task, examples) -> EncodedPool:
    prompts = [task.prompt(e.x) for e in examples]
    answers = [" " + e.y + "\n" for e in examples]
    p_ids = tok(prompts, add_special_tokens=True)["input_ids"]
    a_ids = tok(answers, add_special_tokens=False)["input_ids"]
    return EncodedPool([p + a for p, a in zip(p_ids, a_ids)], [len(p) for p in p_ids])


def select(pool: EncodedPool, n: int, strategy: str, seed: int) -> list[int]:
    N = len(pool.ids)
    n = min(int(n), N)
    if strategy == "random":
        return random.Random(seed).sample(range(N), n)
    order = sorted(range(N), key=lambda i: len(pool.ids[i]), reverse=(strategy == "long"))
    return order[:n]


@dataclass
class DeviceBatchSource:
    ids: torch.Tensor
    mask: torch.Tensor
    labels: torch.Tensor
    lengths: list[int]


def to_device(pool: EncodedPool, idxs: list[int], pad_id: int, device) -> DeviceBatchSource:
    rows = [pool.ids[i] for i in idxs]
    L = max(len(r) for r in rows)
    ids = torch.full((len(rows), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), L), dtype=torch.long)
    labels = torch.full((len(rows), L), -100, dtype=torch.long)
    for j, i in enumerate(idxs):
        r, npr = pool.ids[i], pool.n_prompt[i]
        ids[j, : len(r)] = torch.tensor(r)
        mask[j, : len(r)] = 1
        labels[j, npr: len(r)] = torch.tensor(r[npr:])
    return DeviceBatchSource(ids.to(device), mask.to(device), labels.to(device), [len(r) for r in rows])
