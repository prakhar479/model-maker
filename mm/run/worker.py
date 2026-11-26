"""GPU worker process. Holds a model cache, a task cache and encoded data pools,
so consecutive jobs on the same target or task pay no load cost."""
from __future__ import annotations

import os
import time
import traceback

from .. import SCHEMA


class WorkerContext:
    def __init__(self, cfg: dict):
        import torch

        from ..hw import get_device, git_commit
        from ..targets import ModelCache

        self.torch = torch
        self.cfg = cfg
        self.device = get_device()
        self.commit = git_commit()
        self.models = ModelCache({k: v["hf"] for k, v in cfg["targets"].items()}, cfg["lora_r_max"])
        self.tasks: dict = {}
        self.pools: dict = {}

    def task(self, tid):
        from ..tasks.suite import build_task

        if tid not in self.tasks:
            d = self.cfg["data"]
            self.tasks[tid] = build_task(tid, d["train_pool"], d["dev_n"], d["test_n"], d["seed"])
        return self.tasks[tid]

    def pool(self, tid, target):
        from .. import data

        key = (tid, target.name)
        if key not in self.pools:
            t = self.task(tid)
            self.pools[key] = data.encode(target.tok, t, t.train)
        return self.pools[key]

    def run(self, job: dict) -> dict:
        from .. import lora
        from ..evaluate import evaluate
        from ..executors.recipe_lora import train

        torch, dev = self.torch, self.device
        t_load = time.perf_counter()
        target = self.models.get(job["target"])
        task = self.task(job["task"])
        load_s = time.perf_counter() - t_load
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        row = {k: job[k] for k in ("id", "kind", "task", "target", "recipe", "recipe_tag", "seed",
                                   "budget_mult", "exps")}
        row.update({"schema": SCHEMA, "family": task.family, "commit": self.commit,
                    "target_params_m": round(target.n_params / 1e6, 1), "load_s": round(load_s, 2)})
        try:
            if job["kind"] == "train_eval":
                row.update(train(target, self.pool(job["task"], target), job["recipe"], job["seed"],
                                 job["budget_mult"], self.cfg["time_cap_s"], dev))
            else:
                lora.disable(target.handles)
            ev = self.cfg["eval"]
            t = time.perf_counter()
            acc_test, preds = evaluate(target, task, task.test, ev["batch_size"], ev["max_new_tokens_cap"], dev)
            acc_dev, _ = evaluate(target, task, task.dev, ev["batch_size"], ev["max_new_tokens_cap"], dev)
            row.update({"score_test": round(acc_test, 4), "score_dev": round(acc_dev, 4),
                        "eval_s": round(time.perf_counter() - t, 2),
                        "samples": [[e.x, e.y, p] for e, p in zip(task.test[:3], preds[:3])]})
            if dev.type == "cuda":
                row["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        finally:
            lora.disable(target.handles)
        return row


def worker_main(wid: int, cfg: dict, task_q, res_q, threads: int, tiny: bool):
    if tiny:
        os.environ["MM_TINY"] = "1"
    from ..hw import setup_runtime

    setup_runtime(threads)
    ctx = WorkerContext(cfg)
    while True:
        job = task_q.get()
        if job is None:
            break
        res_q.put(("start", wid, job["id"], time.time()))
        t0 = time.time()
        try:
            row = ctx.run(job)
            row["status"] = "ok"
        except Exception as e:  # noqa: BLE001
            row = {k: job.get(k) for k in ("id", "kind", "task", "target", "recipe_tag", "seed",
                                           "budget_mult", "exps")}
            row.update({"status": "failed", "error": f"{type(e).__name__}: {e}"[:500],
                        "traceback": traceback.format_exc()[-3000:]})
            if "out of memory" in str(e).lower():
                ctx.torch.cuda.empty_cache()
        row.update({"worker": wid, "wall_s": round(time.time() - t0, 2), "ts": time.time()})
        res_q.put(("done", wid, row))
