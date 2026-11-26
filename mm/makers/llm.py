"""Maker LLM backend.

backend "hf" (default): plain Transformers batched sampling. Always works on the
Spark. backend "vllm": faster batched decode, but vLLM on sm_121 depends on the
image; any import or start-up error falls back to "hf" and is recorded.
On GB10, decode is memory-bandwidth-bound, so throughput comes from batching many
prompts per weight read: keep batch_size high and outputs short.
"""
from __future__ import annotations

import gc
import re
import time

import torch

from ..hw import get_device
from ..targets import load_causal_lm, load_tokenizer, tiny_mode, _tiny_model

THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_think(s: str) -> str:
    s = THINK_RE.sub("", s)
    return s.split("<think>")[0] if "<think>" in s else s


class Generator:
    def __init__(self, hf_id: str, backend: str = "hf", batch_size: int = 32, vllm_cfg: dict | None = None):
        self.hf_id, self.batch_size = hf_id, batch_size
        self.backend, self.fallback_reason = backend, None
        self.stats = {"gen_tokens": 0, "gen_s": 0.0}
        self.tok = load_tokenizer(hf_id)
        if backend == "vllm" and not tiny_mode():
            try:
                from vllm import LLM

                v = vllm_cfg or {}
                self.llm = LLM(model=hf_id, dtype="bfloat16", quantization=v.get("quantization"),
                               gpu_memory_utilization=v.get("gpu_memory_utilization", 0.35),
                               enforce_eager=True, max_model_len=8192, seed=0)
                return
            except Exception as e:  # noqa: BLE001
                self.backend, self.fallback_reason = "hf", f"{type(e).__name__}: {str(e)[:300]}"
        self.backend = "hf"
        self.model = _tiny_model(hf_id, self.tok) if tiny_mode() else load_causal_lm(hf_id)
        self.model.to(get_device()).eval()

    def _template(self, conv, thinking: bool) -> str:
        try:
            return self.tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=thinking)
        except Exception:  # noqa: BLE001  (no chat template, e.g. tiny mode)
            return "".join(f"{m['role']}: {m['content']}\n" for m in conv) + "assistant:"

    @torch.inference_mode()
    def chat(self, convs, n=1, temperature=0.7, top_p=0.95, max_new_tokens=512, thinking=False, seed=0):
        texts = [self._template(c, thinking) for c in convs]
        t0 = time.perf_counter()
        if self.backend == "vllm":
            from vllm import SamplingParams

            sp = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_new_tokens, seed=seed)
            outs = self.llm.generate(texts, sp, use_tqdm=False)
            res = [[o.text for o in out.outputs] for out in outs]
            self.stats["gen_tokens"] += sum(len(o.token_ids) for out in outs for o in out.outputs)
        else:
            from transformers import GenerationConfig

            torch.manual_seed(seed)
            gc_ = GenerationConfig(do_sample=temperature > 0, temperature=temperature or None,
                                   top_p=top_p if temperature > 0 else None, max_new_tokens=max_new_tokens,
                                   num_return_sequences=n, pad_token_id=self.tok.pad_token_id,
                                   eos_token_id=self.tok.eos_token_id)
            per = max(1, self.batch_size // n)
            order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
            res = [None] * len(texts)
            dev = self.model.device
            for s in range(0, len(order), per):
                chunk = order[s: s + per]
                enc = self.tok([texts[i] for i in chunk], return_tensors="pt", padding=True,
                               add_special_tokens=False).to(dev)
                out = self.model.generate(**enc, generation_config=gc_)
                gen = out[:, enc["input_ids"].shape[1]:]
                self.stats["gen_tokens"] += int((gen != self.tok.pad_token_id).sum())
                dec = self.tok.batch_decode(gen, skip_special_tokens=True)
                for k, i in enumerate(chunk):
                    res[i] = dec[k * n:(k + 1) * n]
        self.stats["gen_s"] += time.perf_counter() - t0
        return [[strip_think(s).strip() for s in r] for r in res]

    def tokens_per_s(self) -> float:
        return round(self.stats["gen_tokens"] / max(self.stats["gen_s"], 1e-9), 1)

    def close(self):
        for a in ("llm", "model"):
            if hasattr(self, a):
                delattr(self, a)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
