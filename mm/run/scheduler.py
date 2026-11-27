"""Run jobs on N worker processes sharing the one GB10 GPU.

Why several workers on one GPU: loop-0 targets are small (0.1-0.6B), so one job
leaves the GPU idle during Python overhead, tokenisation and short decode steps.
`mm bench` measures jobs/hour for 1, 2 and 4 workers and picks the best.

Features: priority order (cheap and broad first, so partial results are useful),
a wall-clock deadline, crash-safe resume (finished ids are skipped), and restart
of a worker that dies (its in-flight job is recorded as failed).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import time
from collections import deque

from .worker import worker_main


def _fmt_h(s):
    return f"{s / 3600:.1f}h" if s > 5400 else f"{s / 60:.0f}m"


def run_pool(cfg: dict, jobs: list[dict], ledger, workers: int, deadline_ts: float, tiny: bool = False,
             log=print) -> dict:
    ctx = mp.get_context("spawn")
    task_q, res_q = ctx.Queue(), ctx.Queue()
    cpus = int(os.environ.get("MM_CPUS", os.cpu_count() or 8))  # CPUs for this shard
    threads = max(2, cpus // max(1, workers) - 1)
    procs: dict[int, mp.Process] = {}

    def start(wid):
        p = ctx.Process(target=worker_main, args=(wid, cfg, task_q, res_q, threads, tiny), daemon=True)
        p.start()
        procs[wid] = p

    for w in range(workers):
        start(w)
    pending = deque(jobs)
    by_id = {j["id"]: j for j in jobs}
    inflight: dict[int, tuple[str, float]] = {}
    queued, done, failed, t_start = 0, 0, 0, time.time()
    durations: list[float] = []
    total = len(jobs)

    while True:
        while pending and queued < workers and time.time() < deadline_ts:
            task_q.put(pending.popleft())
            queued += 1
        if not inflight and queued == 0 and (not pending or time.time() >= deadline_ts):
            break
        try:
            msg = res_q.get(timeout=5)
        except queue.Empty:
            msg = None
        if msg and msg[0] == "start":
            _, wid, jid, ts = msg
            inflight[wid] = (jid, ts)
            queued -= 1
        elif msg and msg[0] == "done":
            _, wid, row = msg
            inflight.pop(wid, None)
            ledger.append(row)
            done += 1
            failed += row["status"] != "ok"
            durations.append(row.get("wall_s", 0))
            avg = sum(durations[-50:]) / len(durations[-50:])
            eta = avg * (len(pending) + queued + len(inflight)) / workers
            score = f"test={row['score_test']:.3f}" if row["status"] == "ok" else f"FAILED {row['error'][:80]}"
            log(f"[{done}/{total}] {','.join(row['exps'] or [])} {row['task']} {row['target']} "
                f"{row['recipe_tag']} s{row['seed']} b{row['budget_mult']:g} {score} "
                f"({row['wall_s']:.0f}s) | elapsed {_fmt_h(time.time() - t_start)} ETA {_fmt_h(eta)}")
        for wid, p in list(procs.items()):
            if not p.is_alive():
                if wid in inflight:
                    jid, _ = inflight.pop(wid)
                    j = by_id[jid]
                    ledger.append({**{k: j.get(k) for k in ("id", "kind", "task", "target", "recipe_tag",
                                                            "seed", "budget_mult", "exps")},
                                   "status": "failed", "error": f"worker died (exit code {p.exitcode})",
                                   "worker": wid, "ts": time.time()})
                    done += 1
                    failed += 1
                    log(f"worker {wid} died (exit {p.exitcode}) on {j['task']} {j['target']}; restarting")
                if pending or queued:
                    start(wid)
                else:
                    procs.pop(wid)

    for _ in procs:
        task_q.put(None)
    for p in procs.values():
        p.join(timeout=60)
        if p.is_alive():
            p.terminate()
    return {"done": done, "failed": failed, "skipped_by_deadline": len(pending),
            "wall_s": round(time.time() - t_start, 1)}
