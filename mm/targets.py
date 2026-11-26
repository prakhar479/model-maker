"""Target model loading and per-process caching.

MM_TINY=1 swaps every model for a tiny random Llama with a byte-level tokenizer,
so the full pipeline runs on a CPU without downloads (used by tests and CI).
"""
from __future__ import annotations

import functools
import os
import zlib

import torch

from . import lora
from .hw import get_device, model_dtype


def tiny_mode() -> bool:
    return os.environ.get("MM_TINY") == "1"


@functools.lru_cache(maxsize=None)
def _tiny_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=["<|endoftext|>", "<pad>"], show_progress=False)
    tk.train_from_iterator(["abc"], trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>", pad_token="<pad>")
    tok.padding_side = "left"
    return tok


def _tiny_model(name: str, tok):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(zlib.crc32(name.encode()))
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      tie_word_embeddings=True, eos_token_id=tok.eos_token_id,
                      pad_token_id=tok.pad_token_id, bos_token_id=None)
    return LlamaForCausalLM(cfg)


def load_tokenizer(hf_id: str):
    if tiny_mode():
        return _tiny_tokenizer()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_causal_lm(hf_id: str, dtype=None):
    from transformers import AutoModelForCausalLM

    dtype = dtype or model_dtype()
    try:
        return AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype, attn_implementation="sdpa")
    except TypeError:  # older transformers
        return AutoModelForCausalLM.from_pretrained(hf_id, torch_dtype=dtype, attn_implementation="sdpa")


class LoadedTarget:
    def __init__(self, name: str, hf_id: str, r_max: int):
        self.name, self.hf_id = name, hf_id
        self.tok = load_tokenizer(hf_id)
        model = _tiny_model(name, self.tok) if tiny_mode() else load_causal_lm(hf_id)
        model.to(get_device())
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.handles = lora.inject(model, r_max)
        self.model = model
        self.n_params = sum(p.numel() for n, p in model.named_parameters() if not n.endswith((".A", ".B")))


class ModelCache:
    """One copy of each target per worker process. 128 GB unified memory holds all
    loop-0 targets (0.1-0.6B, bf16) many times over, so nothing is ever evicted."""

    def __init__(self, registry: dict[str, str], r_max: int):
        self.registry, self.r_max = registry, r_max
        self._m: dict[str, LoadedTarget] = {}

    def get(self, name: str) -> LoadedTarget:
        if name not in self._m:
            if name not in self.registry:
                raise KeyError(f"unknown target {name}; add it under `targets:` in the batch file")
            self._m[name] = LoadedTarget(name, self.registry[name], self.r_max)
        return self._m[name]


def prefetch(hf_ids) -> dict:
    """Download weights once in the parent so workers never race on the HF cache."""
    if tiny_mode():
        return {}
    from huggingface_hub import snapshot_download

    out = {}
    for h in sorted(set(hf_ids)):
        try:
            snapshot_download(h, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
            out[h] = "ok"
        except Exception as e:  # noqa: BLE001
            out[h] = f"fail: {type(e).__name__}: {str(e)[:200]}"
    return out
