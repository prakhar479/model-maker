"""Phase 1 of a batch: every step that needs a maker LLM (E09, prompted makers).

It runs in its own process, one maker model at a time, so the LLM's memory is fully
released before the training workers start. Output files are written per
(experiment, maker); finished pairs are skipped on resume.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
import traceback


def _done_keys(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _requests(cfg):
    by_maker: dict[str, list[dict]] = {}
    for e in cfg.get("experiments", []):
        if e["kind"] == "weight_write":
            for m in e["makers"]:
                by_maker.setdefault(m, []).append(e)
        elif e["kind"] == "prompted_recipe":
            by_maker.setdefault(e["maker"], []).append(e)
    return by_maker


def needs_llm(cfg) -> bool:
    return bool(_requests(cfg))


def _main(cfg, tiny):
    if tiny:
        os.environ["MM_TINY"] = "1"
    from .hw import setup_runtime

    setup_runtime()
    from .makers import prompted_recipe
    from .makers.llm import Generator
    from .tasks.suite import build_task, select_tasks
    from .weightspace import tiny as ws

    out_dir = os.path.join(cfg["results_dir"], cfg["name"])
    os.makedirs(os.path.join(out_dir, "artifacts"), exist_ok=True)
    state_path = os.path.join(out_dir, "llm_phase.json")
    state = _done_keys(state_path)
    llm_cfg = cfg["llm"]
    for maker, exps in _requests(cfg).items():
        todo = [e for e in exps if f"{e['id']}|{maker}" not in state]
        if not todo:
            continue
        hf_id = cfg["makers"][maker]["hf"]
        t0 = time.time()
        try:
            gen = Generator(hf_id, llm_cfg["backend"], llm_cfg["batch_size"], llm_cfg.get("vllm"))
        except Exception as e:  # noqa: BLE001
            for x in todo:
                state[f"{x['id']}|{maker}"] = {"status": "failed", "error": f"load: {type(e).__name__}: {e}"[:500],
                                               "traceback": traceback.format_exc()[-2000:]}
            json.dump(state, open(state_path, "w"), indent=2)
            continue
        for e in todo:
            key = f"{e['id']}|{maker}"
            t1 = time.time()
            try:
                if e["kind"] == "weight_write":
                    rows = []
                    for thinking in e.get("thinking", [False]):
                        fids = e.get("functions", list(ws.FUNCS))
                        convs = [ws.build_conv(f, seed=7) for f in fids]
                        outs = gen.chat(convs, n=e.get("samples", 8), temperature=e.get("temperature", 0.7),
                                        max_new_tokens=e.get("max_new_tokens", 700) * (4 if thinking else 1),
                                        thinking=thinking)
                        for f, samples in zip(fids, outs):
                            base = ws.Baselines(f, sgd_steps=e.get("sgd_steps", 2000))
                            for i, s in enumerate(samples):
                                r = ws.score(f, s, base)
                                r.update({"exp": e["id"], "maker": maker, "thinking": thinking, "sample": i,
                                          "raw": s[:1500]})
                                rows.append(r)
                    with open(os.path.join(out_dir, f"ww_{e['id']}_{maker}.jsonl"), "w") as fh:
                        for r in rows:
                            fh.write(json.dumps(r, default=str) + "\n")
                else:  # prompted_recipe
                    d = cfg["data"]
                    convs, meta = [], []
                    for tid in select_tasks(e.get("tasks", "all")):
                        view = build_task(tid, d["train_pool"], d["dev_n"], d["test_n"], d["seed"]).view()
                        for tg in e["targets"]:
                            convs.append(prompted_recipe.build_conv(view, tg, cfg["targets"][tg].get("params_m", 0)))
                            meta.append((tid, tg))
                    outs = gen.chat(convs, n=e.get("samples", 4), temperature=e.get("temperature", 0.8),
                                    max_new_tokens=e.get("max_new_tokens", 400), thinking=e.get("thinking", False))
                    path = os.path.join(out_dir, "artifacts", f"{e['id']}.jsonl")
                    with open(path, "w") as fh:
                        for (tid, tg), samples in zip(meta, outs):
                            for i, s in enumerate(samples):
                                rec, ok, fixed = prompted_recipe.parse(s)
                                fh.write(json.dumps({"exp": e["id"], "maker": maker, "task": tid, "target": tg,
                                                     "sample": i, "recipe": rec, "parse_ok": ok,
                                                     "n_fixed": fixed, "raw": s[:1500]}) + "\n")
                state[key] = {"status": "ok", "backend": gen.backend, "fallback_reason": gen.fallback_reason,
                              "tokens_per_s": gen.tokens_per_s(), "seconds": round(time.time() - t1, 1)}
            except Exception as ex:  # noqa: BLE001
                state[key] = {"status": "failed", "error": f"{type(ex).__name__}: {ex}"[:500],
                              "traceback": traceback.format_exc()[-2000:]}
            json.dump(state, open(state_path, "w"), indent=2)
        gen.close()
        print(f"[llm] {maker}: {time.time() - t0:.0f}s, backend={gen.backend}, {gen.tokens_per_s()} tok/s")


def run_llm_phase(cfg, tiny=False) -> int:
    p = mp.get_context("spawn").Process(target=_main, args=(cfg, tiny))
    p.start()
    p.join()
    return p.exitcode
