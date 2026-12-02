"""mm: command-line entry point.

  python -m mm env                         # versions, GPU, kernels for sm_121
  python -m mm bench  batches/b00.yaml     # E00: speed, worker count, maker tok/s
  python -m mm smoke  batches/b00.yaml     # every job at tiny size (~10-20 min)
  python -m mm run    batches/b00.yaml     # the real batch (resumable)
  python -m mm report batches/b00.yaml     # rebuild summary.md from the ledger
  python -m mm bundle batches/b00.yaml     # zip to upload back into the chat

Add --profile azure-h100 (or azure-a100, spark) for hardware settings and the cost guard,
and --shard i/n to split one batch across GPUs or VMs (one process per GPU).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile


def _out_dir(cfg):
    return os.path.join(cfg["results_dir"], cfg["name"])


def _resolve_workers(cfg, override):
    if override:
        return int(override)
    if cfg.get("workers", "auto") != "auto":
        return int(cfg["workers"])
    from .analysis.report import bench_path

    p = bench_path(cfg)
    if os.path.exists(p):
        return int(json.load(open(p)).get("recommended_workers", 2))
    print(f"[mm] no {p} yet: using 2 workers (run `mm bench` to tune this)")
    return 2


def _used_targets(cfg):
    used = set()
    for e in cfg.get("experiments", []):
        used |= set(e.get("targets", []))
    return sorted(used)


def _used_makers(cfg):
    used = set()
    for e in cfg.get("experiments", []):
        used |= set(e.get("makers", [])) | ({e["maker"]} if "maker" in e else set())
    return sorted(used)


# ------------------------------------------------------------------ commands
def cmd_env(cfg, args):
    from .hw import env_report, setup_runtime

    setup_runtime()
    r = env_report()
    print(json.dumps(r, indent=2))
    if r.get("cuda_available") and not r.get("native_kernels_for_this_gpu"):
        print("\nWARNING: this PyTorch build has no native kernels for this GPU. Use a newer NVIDIA "
              "PyTorch container (see scripts/setup_spark.sh).")


def _cost_guard(cfg, out, t0):
    """Track GPU time for this shard across restarts; return (deadline cap, writer thread stop fn)."""
    import threading

    from .config import shard_suffix

    price = float(cfg["cloud"].get("price_per_gpu_hour") or 0)
    cap = cfg["cloud"].get("max_cost_usd")
    path = os.path.join(out, f"cost{shard_suffix(cfg)}.json")
    prev = json.load(open(path)).get("gpu_s", 0.0) if os.path.exists(path) else 0.0
    limit = float("inf")
    if price > 0 and cap:
        share_s = cap / cfg["shard"]["n"] / price * 3600
        limit = t0 + max(0.0, share_s - prev)
        print(f"[mm] cost guard: ${price}/GPU-h, shard budget ${cap / cfg['shard']['n']:.0f}, "
              f"already used ${prev / 3600 * price:.0f}, stops new jobs in {(limit - t0) / 3600:.1f} h")
    stop = threading.Event()

    def write():
        s = prev + time.time() - t0
        with open(path, "w") as f:
            json.dump({"gpu_s": round(s), "usd": round(s / 3600 * price, 2), "price_per_gpu_hour": price}, f)

    def loop():
        while not stop.wait(60):
            write()

    threading.Thread(target=loop, daemon=True).start()

    def finish():
        stop.set()
        write()

    return limit, finish


def cmd_run(cfg, args, smoke=False):
    from .analysis import report
    from .config import shard_suffix
    from .hw import env_report, setup_runtime, write_json
    from .llm_phase import needs_llm, run_llm_phase
    from .run.jobs import expand, shard_of
    from .run.ledger import Ledger
    from .run.scheduler import run_pool
    from .targets import prefetch

    setup_runtime()
    out = _out_dir(cfg)
    if smoke and os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    sh, sfx = cfg["shard"], shard_suffix(cfg)
    t0 = time.time()
    budget_stop, finish_cost = _cost_guard(cfg, out, t0)
    deadline = min(t0 + cfg["deadline_hours"] * 3600, budget_stop)
    write_json(os.path.join(out, f"env{sfx}.json"), env_report())
    write_json(os.path.join(out, "config.json"), cfg)
    try:
        hf = [cfg["targets"][t]["hf"] for t in _used_targets(cfg)]
        if sh["i"] == 0:
            hf += [cfg["makers"][m]["hf"] for m in _used_makers(cfg)]
        pf = prefetch(hf)
        if any(v != "ok" for v in pf.values()):
            print(f"[mm] download problems: {pf}")

        if sh["i"] == 0 and needs_llm(cfg) and time.time() < deadline:
            print("[mm] phase 1: maker LLM steps")
            code = run_llm_phase(cfg, tiny=args.tiny)
            if code != 0:
                print(f"[mm] LLM phase exited with code {code}; continuing with training jobs")

        jobs = [j for j in expand(cfg) if shard_of(j, sh["n"]) == sh["i"]]
        ledger = Ledger(os.path.join(out, f"runs{sfx}.jsonl"))
        done = ledger.done_ids(cfg["max_attempts"])
        todo = [j for j in jobs if j["id"] not in done]
        workers = _resolve_workers(cfg, args.workers)
        print(f"[mm] phase 2 (shard {sh['i']}/{sh['n']}): {len(todo)} jobs to run "
              f"({len(jobs) - len(todo)} already done), {workers} workers, "
              f"stops new jobs in {(deadline - time.time()) / 3600:.1f} h")
        stats = run_pool(cfg, todo, ledger, workers, deadline, tiny=args.tiny)
        stats["remaining"] = len([j for j in jobs if j["id"] not in ledger.done_ids(cfg["max_attempts"])])
    finally:
        finish_cost()
    print(f"[mm] pool finished: {stats}")
    path = report.build(cfg, out)
    print(f"[mm] report: {path}")
    if args.status_file:
        write_json(args.status_file, {**stats, "shard": sh, "time": time.time()})
    return stats


def cmd_smoke(cfg, args):
    from .analysis.report import _load_rows
    from .config import smoke_overrides

    scfg = smoke_overrides(cfg)
    stats = cmd_run(scfg, args, smoke=True)
    rows = _load_rows(_out_dir(scfg))
    ok_exps = {e for r in rows if r.get("status") == "ok" for e in r.get("exps", [])}
    problems = []
    lp = os.path.join(_out_dir(scfg), "llm_phase.json")
    llm = json.load(open(lp)) if os.path.exists(lp) else {}
    for e in scfg["experiments"]:
        if e["kind"] == "weight_write":
            if not any(k.startswith(e["id"] + "|") and v.get("status") == "ok" for k, v in llm.items()):
                problems.append(f"{e['id']}: LLM phase did not finish")
        elif e["id"] not in ok_exps:
            problems.append(f"{e['id']}: no successful job")
    if stats["failed"]:
        problems.append(f"{stats['failed']} failed jobs (see {_out_dir(scfg)}/summary.md)")
    print("\nSMOKE " + ("PASS" if not problems else "FAIL:\n  " + "\n  ".join(problems)))
    sys.exit(0 if not problems else 1)


def cmd_report(cfg, args):
    from .analysis import report

    print(report.build(cfg, _out_dir(cfg)))


def cmd_bundle(cfg, args):
    from .analysis import report

    out = _out_dir(cfg)
    report.build(cfg, out)
    zpath = os.path.join(cfg["results_dir"], f"{cfg['name']}_bundle.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(out):
            for f in files:
                p = os.path.join(root, f)
                if f.startswith("runs") and f.endswith(".jsonl"):
                    continue  # tables/runs.csv carries the same rows, smaller
                z.write(p, os.path.relpath(p, cfg["results_dir"]))
        from .analysis.report import bench_path

        bp = bench_path(cfg)
        if os.path.exists(bp):
            z.write(bp, os.path.basename(bp))
        # a small sample of predictions for qualitative checks
        from .analysis.report import _load_rows

        samples = [{"task": r["task"], "target": r["target"], "recipe": r["recipe_tag"], "samples": r["samples"]}
                   for r in _load_rows(out) if r.get("status") == "ok"][:300]
        z.writestr(f"{cfg['name']}/samples.json", json.dumps(samples))
    mb = os.path.getsize(zpath) / 2**20
    print(f"{zpath} ({mb:.2f} MB)" + ("  WARNING: above 5 MB" if mb > 5 else ""))


def cmd_bench(cfg, args):
    """E00: measure the box, pick the worker count, time a maker."""
    import torch

    from . import data, recipes
    from .evaluate import evaluate
    from .executors.recipe_lora import train
    from .hw import env_report, get_device, microbench, setup_runtime, write_json
    from .run.jobs import _job
    from .run.ledger import Ledger
    from .run.scheduler import run_pool
    from .targets import LoadedTarget, prefetch
    from .tasks.suite import build_task

    setup_runtime()
    res = {"env": env_report(), "microbench": microbench(), "targets": {}}
    print(json.dumps(res["microbench"], indent=2))
    targets = _used_targets(cfg)
    prefetch([cfg["targets"][t]["hf"] for t in targets])
    dev = get_device()
    d = cfg["data"]
    task = build_task("math/add", d["train_pool"], d["dev_n"], d["test_n"], d["seed"])
    for name in targets:
        T = LoadedTarget(name, cfg["targets"][name]["hf"], cfg["lora_r_max"])
        pool = data.encode(T.tok, task, task.train)
        r = dict(recipes.DEFAULT, steps=10)
        train(T, pool, r, 0, 1.0, 600, dev)  # warm-up
        info = train(T, pool, dict(recipes.DEFAULT, steps=100), 0, 1.0, 600, dev)
        t = time.perf_counter()
        evaluate(T, task, task.test, cfg["eval"]["batch_size"], cfg["eval"]["max_new_tokens_cap"], dev)
        ev = time.perf_counter() - t
        res["targets"][name] = {"params_m": round(T.n_params / 1e6), "s_per_100_steps": info["train_s"],
                                "train_tok_per_s": info["train_tok_per_s"],
                                f"eval_s_{len(task.test)}_items": round(ev, 2)}
        print(name, res["targets"][name])
        del T, pool
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Throughput vs number of concurrent workers on one GPU.
    tgt = cfg.get("bench", {}).get("target", targets[len(targets) // 2])
    thr = {}
    for w in cfg.get("bench", {}).get("workers", [1, 2, 3, 4]):
        n = max(4, 2 * w)
        jobs = [_job("train_eval", "math/add", tgt, dict(recipes.DEFAULT, steps=100), "bench", s, 1.0, "bench", 0,
                     cfg["targets"][tgt].get("params_m", 500)) for s in range(n)]
        tmp = tempfile.mkdtemp()
        led = Ledger(os.path.join(tmp, "runs.jsonl"))
        run_pool(cfg, jobs, led, w, time.time() + 3600, tiny=args.tiny, log=lambda *_: None)
        rows = [r for r in led.rows() if r.get("status") == "ok"]
        if rows:
            span = max(r["ts"] for r in rows) - min(r["ts"] - r["wall_s"] for r in rows)
            thr[w] = round(len(rows) * 3600 / span, 1)
        print(f"workers={w}: {thr.get(w)} jobs/h")
        shutil.rmtree(tmp, ignore_errors=True)
    res["throughput_jobs_per_h"] = thr
    if thr:
        best = max(thr.values())
        res["recommended_workers"] = min(w for w, v in thr.items() if v >= 0.95 * best)

    # Maker generation speed (bandwidth-bound on GB10).
    mk = cfg.get("bench", {}).get("maker")
    if mk and not args.no_maker:
        import multiprocessing as mp

        q = mp.get_context("spawn").Queue()
        p = mp.get_context("spawn").Process(target=_bench_maker, args=(cfg, mk, args.tiny, q))
        p.start()
        p.join()
        res["maker"] = q.get() if not q.empty() else {"error": f"exit {p.exitcode}"}
        print("maker:", res["maker"])
    from .analysis.report import bench_path

    write_json(bench_path(cfg), res)
    print(f"recommended workers: {res.get('recommended_workers')} -> {bench_path(cfg)}")


def _bench_maker(cfg, mk, tiny, q):
    if tiny:
        os.environ["MM_TINY"] = "1"
    from .hw import setup_runtime
    from .makers.llm import Generator

    setup_runtime()
    out = {}
    for backend in sorted({"hf", cfg["llm"]["backend"]}):
        try:
            g = Generator(cfg["makers"][mk]["hf"], backend, cfg["llm"]["batch_size"], cfg["llm"].get("vllm"))
            convs = [[{"role": "user", "content": f"Write a short poem about the number {i}."}] for i in range(32)]
            g.chat(convs[:2], max_new_tokens=8)  # warm-up
            g.stats = {"gen_tokens": 0, "gen_s": 0.0}
            g.chat(convs, max_new_tokens=128)
            out[backend] = {"tok_per_s": g.tokens_per_s(), "backend_used": g.backend,
                            "fallback_reason": g.fallback_reason}
            g.close()
        except Exception as e:  # noqa: BLE001
            out[backend] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    q.put(out)


def cmd_l0_h1(cfg, args):
    from .framework.experiments import run_level0_h1

    rep = run_level0_h1(args.batch)
    print(json.dumps(rep["summary"], indent=2))


def cmd_l2_rsi(cfg, args):
    import subprocess

    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "run_level2_rsi.py")
    subprocess.run([sys.executable, script], check=True)


def cmd_l1_demo(cfg, args):
    from .framework.level1_llm import run_level1_demo

    rep = run_level1_demo(iterations=4, group_size=2, seed=0)
    print(json.dumps(rep, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["env", "bench", "smoke", "run", "report", "bundle", "l0-h1", "l2-rsi", "l1-demo"])
    ap.add_argument("batch", nargs="?", default="batches/b00.yaml")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--tiny", action="store_true", help="tiny random models on CPU (tests only)")
    ap.add_argument("--no-maker", action="store_true", help="bench: skip the maker LLM timing")
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--smoke", action="store_true", help="report/bundle: use the smoke-test results")
    ap.add_argument("--profile", default=None, help="hardware profile: spark, azure-h100, azure-a100")
    ap.add_argument("--shard", default=None, help="run: i/n, this process runs shard i of n")
    ap.add_argument("--status-file", default=None, help="run: write final stats JSON here")
    args = ap.parse_args(argv)
    if args.tiny:
        os.environ["MM_TINY"] = "1"
    if args.command == "l0-h1":
        if args.batch == "batches/b00.yaml":
            args.batch = "batches/level0_h1.yaml"
        cmd_l0_h1({}, args)
        return
    if args.command == "l2-rsi":
        cmd_l2_rsi({}, args)
        return
    if args.command == "l1-demo":
        cmd_l1_demo({}, args)
        return
    from .config import load_batch, parse_shard

    cfg = load_batch(args.batch, args.profile) if args.command != "env" or os.path.exists(args.batch) else {}
    if cfg:
        cfg["shard"] = parse_shard(args.shard)
    if args.results_dir:
        cfg["results_dir"] = args.results_dir
    if args.smoke and args.command in ("report", "bundle"):
        from .config import smoke_overrides

        cfg = smoke_overrides(cfg)
    {"env": cmd_env, "bench": cmd_bench, "smoke": cmd_smoke, "run": cmd_run,
     "report": cmd_report, "bundle": cmd_bundle}[args.command](cfg, args)


if __name__ == "__main__":
    main()
