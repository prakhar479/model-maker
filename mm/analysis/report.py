"""Build results/<batch>/summary.md and tables/*.csv from the ledger.

Each section ends with the decision rule we agreed before the run, and whether
the data passes it. Only numpy and the standard library are needed.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np

MIN_HEADROOM = 0.10


# ------------------------------------------------------------------ helpers
def _load_rows(out_dir):
    """Merge every shard's ledger (runs*.jsonl); keep the latest ok row per job."""
    from ..run.ledger import read_rows

    latest: dict[str, dict] = {}
    for r in read_rows(sorted(glob.glob(os.path.join(out_dir, "runs*.jsonl")))):
        if r.get("status") == "ok" or latest.get(r["id"], {}).get("status") != "ok":
            latest[r["id"]] = r
    return list(latest.values())


def _md(headers, rows, max_rows=60):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows[:max_rows]:
        out.append("| " + " | ".join(_f(x) for x in r) + " |")
    if len(rows) > max_rows:
        out.append(f"| ... {len(rows) - max_rows} more rows in the CSV | " + " |" * (len(headers) - 1))
    return "\n".join(out)


def _f(x):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.3f}" if abs(x) < 1000 else f"{x:.0f}"
    return str(x)


def _csv(out_dir, name, headers, rows):
    os.makedirs(os.path.join(out_dir, "tables"), exist_ok=True)
    with open(os.path.join(out_dir, "tables", name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def _rank(a):
    a = np.asarray(a, dtype=float)
    order = a.argsort(kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    for v in np.unique(a):  # average ties
        idx = a == v
        r[idx] = r[idx].mean()
    return r


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = _rank(a), _rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def expected_best_of_k(values, k):
    """E[max] of k draws without replacement from `values`."""
    v = sorted(values)
    n = len(v)
    if k > n or n == 0:
        return None
    tot = math.comb(n, k)
    return sum(v[i] * math.comb(i, k - 1) / tot for i in range(k - 1, n))


def bench_path(cfg):
    return os.path.join(cfg["results_dir"], f"bench_{cfg.get('profile_name', 'default')}.json")


def _spent(out_dir):
    tot = 0.0
    for p in glob.glob(os.path.join(out_dir, "cost*.json")):
        try:
            tot += json.load(open(p)).get("usd", 0.0)
        except (OSError, json.JSONDecodeError):
            pass
    return tot


def _exp_kinds(cfg):
    return {e["id"]: e["kind"] for e in cfg.get("experiments", [])}


# ------------------------------------------------------------------- report
def build(cfg: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    rows = _load_rows(out_dir)
    ok = [r for r in rows if r.get("status") == "ok"]
    bad = [r for r in rows if r.get("status") != "ok"]
    kinds = _exp_kinds(cfg)
    S: list[str] = [f"# Results: {cfg['name']}", ""]
    gates: list[tuple[str, str, str]] = []

    envs = sorted(glob.glob(os.path.join(out_dir, "env*.json")))
    env = json.load(open(envs[0])) if envs else {}
    bench_p = bench_path(cfg)
    bench = json.load(open(bench_p)) if os.path.exists(bench_p) else {}
    ts = [r["ts"] for r in rows if "ts" in r]
    S += ["## Overview", "",
          f"- Jobs: {len(ok)} ok, {len(bad)} failed. Worker-hours: {sum(r.get('wall_s', 0) for r in rows) / 3600:.2f}. "
          f"Wall clock: {((max(ts) - min(ts)) / 3600 if ts else 0):.2f} h.",
          f"- Commits: {sorted({r.get('commit', '?') for r in ok})}",
          f"- Shards: {len(glob.glob(os.path.join(out_dir, 'runs*.jsonl')))} ledger file(s). "
          f"Estimated run cost: ${_spent(out_dir):.0f} "
          f"(GPU-hours while `mm run` was active x price per GPU-hour; check Azure Cost Management).",
          f"- GPU: {env.get('gpu_name', '?')} (cc {env.get('capability', '?')}), torch {env.get('torch', '?')}, "
          f"CUDA {env.get('torch_cuda', '?')}, native kernels for this GPU: {env.get('native_kernels_for_this_gpu', '?')}",
          ""]
    if bench:
        mb = bench.get("microbench", {})
        S += ["## E00 environment and speed", "",
              f"- bf16 matmul: {mb.get('matmul_tflops')} TFLOPS; copy bandwidth: {mb.get('copy_bandwidth_gbs')} GB/s; "
              f"SDPA: {mb.get('sdpa')}; torch.compile: {mb.get('torch_compile')}",
              f"- Recommended workers: {bench.get('recommended_workers')} "
              f"(jobs/hour by workers: {bench.get('throughput_jobs_per_h')})"]
        for k, v in bench.get("targets", {}).items():
            S.append(f"- {k}: {v}")
        if bench.get("maker"):
            S.append(f"- Maker generation: {bench['maker']}")
        S.append("")

    # ---------------------------------------------------------------- costs
    by = defaultdict(list)
    for r in ok:
        if r["kind"] == "train_eval":
            by[r["target"]].append(r)
    crow = []
    for tg, rs in sorted(by.items()):
        per100 = [100 * r["train_s"] / max(1, r["steps_done"]) for r in rs]
        crow.append([tg, len(rs), float(np.median([r["wall_s"] for r in rs])), float(np.median(per100)),
                     float(np.median([r["eval_s"] for r in rs])), float(np.median([r["train_tok_per_s"] for r in rs])),
                     max(r.get("peak_mem_gb", 0) for r in rs)])
    if crow:
        H = ["target", "jobs", "median job s", "train s / 100 steps", "eval s", "train tok/s", "max peak GB"]
        S += ["## Costs per job", "", _md(H, crow), ""]
        _csv(out_dir, "costs.csv", H, crow)

    # ------------------------------------------------------- base & oracle
    base = {(r["task"], r["target"]): r["score_test"] for r in ok if r["kind"] == "base_eval"}
    default = {}
    for r in sorted((r for r in ok if r["kind"] == "train_eval" and r["recipe_tag"] == "default" and r["seed"] == 0),
                    key=lambda r: r["budget_mult"]):
        default[(r["task"], r["target"])] = r["score_test"]  # keeps the full-budget run
    sweep_ids = [k for k, v in kinds.items() if v == "sweep"]
    sweep = defaultdict(dict)  # (task,target) -> tag -> score
    for r in ok:
        if r["kind"] == "train_eval" and (set(r["exps"]) & set(sweep_ids)) and r["seed"] == 0:
            sweep[(r["task"], r["target"])][r["recipe_tag"]] = r["score_test"]
    allbest = defaultdict(float)
    for r in ok:
        if r["kind"] == "train_eval":
            k = (r["task"], r["target"])
            allbest[k] = max(allbest[k], r["score_test"])
    oracle = {k: max(max(v.values()), default.get(k, 0)) for k, v in sweep.items()}
    for k, v in allbest.items():
        oracle.setdefault(k, v)
    approx = {k for k in oracle if k not in sweep}

    def g(score, k):
        if k not in base or k not in oracle or score is None:
            return None
        h = oracle[k] - base[k]
        return (score - base[k]) / h if h >= MIN_HEADROOM else None

    keys = sorted(set(base) | set(default))
    if keys:
        H = ["task", "target", "base", "default recipe", "oracle", "headroom", "default g"]
        trows = [[t, tg, base.get((t, tg)), default.get((t, tg)), oracle.get((t, tg)),
                  (oracle[(t, tg)] - base[(t, tg)]) if (t, tg) in oracle and (t, tg) in base else None,
                  g(default.get((t, tg)), (t, tg))] for t, tg in keys]
        S += ["## E01/E04 base, default and oracle scores (hidden test, exact match)", "",
              "Oracle = best score over the E04 sweep (marked * if no sweep ran for that pair; then it is the best "
              "of any run). It is picked on the test set, so it is an optimistic ceiling.", "",
              _md(H, [[f"{t}{'*' if (t, tg) in approx else ''}", *rest] for t, *rest in trows]), ""]
        _csv(out_dir, "base_default_oracle.csv", H, trows)
        heads = [r[5] for r in trows if r[5] is not None]
        n_ok = sum(h >= MIN_HEADROOM for h in heads)
        room = sum(1 for r in trows if r[4] is not None and r[3] is not None and r[4] - r[3] >= 0.05)
        verdict = "PASS" if n_ok >= 12 and room >= 6 else "FAIL"
        gates.append(("Headroom", f"{n_ok} pairs with oracle - base >= {MIN_HEADROOM}; {room} pairs where the "
                                  f"oracle beats the default by >= 0.05 (need 12 and 6)", verdict))

    # random search baseline from the sweep (free by-product of E04)
    if sweep:
        H = ["task", "target", "n recipes", "g default", "E[g] best of 1", "best of 4", "best of 16"]
        srows = []
        for k, v in sorted(sweep.items()):
            rand = [s for tag, s in v.items() if tag.startswith("rand")]
            srows.append([k[0], k[1], len(rand), g(default.get(k), k)] +
                         [g(expected_best_of_k(rand, kk), k) for kk in (1, 4, 16)])
        S += ["## E04 random-search baseline (normalised gain g)", "",
              "This is the bar a maker must beat in loop 1 at the same number of inner runs.", "",
              _md(H, srows), ""]
        _csv(out_dir, "random_search_g.csv", H, srows)
        for i, name in ((3, "default"), (4, "best of 1"), (5, "best of 4"), (6, "best of 16")):
            vals = [r[i] for r in srows if r[i] is not None]
            if vals:
                S.append(f"- Mean g, {name}: {np.mean(vals):.3f} over {len(vals)} pairs")
        S.append("")

    # ----------------------------------------------------------------- E02
    noise_ids = [k for k, v in kinds.items() if v == "noise"]
    grp = defaultdict(list)
    for r in ok:
        if r["kind"] == "train_eval" and set(r["exps"]) & set(noise_ids):
            grp[(r["task"], r["target"], r["recipe_tag"], r["budget_mult"])].append(r["score_test"])
    grp = {k: v for k, v in grp.items() if len(v) >= 2}
    if grp:
        var = [np.var(v, ddof=1) for v in grp.values()]
        pooled = float(math.sqrt(np.mean(var)))
        per_pair = defaultdict(list)
        for (t, tg, tag, b), v in grp.items():
            per_pair[(t, tg)].append(np.mean(v))
        between = float(np.mean([np.std(m, ddof=1) for m in per_pair.values() if len(m) >= 2] or [float("nan")]))
        H = ["task", "target", "recipe", "n seeds", "mean", "std"]
        nrows = [[t, tg, tag, len(v), float(np.mean(v)), float(np.std(v, ddof=1))] for (t, tg, tag, b), v in sorted(grp.items())]
        heads = [oracle[k] - base[k] for k in per_pair if k in oracle and k in base]
        ref = float(np.median(heads)) if heads else float("nan")
        S += ["## E02 reward noise", "",
              f"- Seed noise (pooled std over seeds): **{pooled:.3f}**. Spread between recipes (std of recipe means): "
              f"{between:.3f}. Ratio between/seed: {between / max(pooled, 1e-9):.1f}.",
              f"- Median headroom on these pairs: {ref:.3f}.", "", _md(H, nrows), ""]
        _csv(out_dir, "noise.csv", H, nrows)
        verdict = "PASS" if heads and pooled <= 0.25 * ref else ("FAIL" if heads else "NO DATA (needs E01+E04 on same pairs)")
        gates.append(("Reward noise", f"seed std {pooled:.3f} vs 0.25 x median headroom {0.25 * ref:.3f}", verdict))

    # ----------------------------------------------------------------- E03
    proxy_ids = [k for k, v in kinds.items() if v == "proxy"]
    pg = defaultdict(lambda: defaultdict(dict))
    for r in ok:
        if r["kind"] == "train_eval" and set(r["exps"]) & set(proxy_ids):
            pg[(r["task"], r["target"])][r["budget_mult"]][r["recipe_tag"]] = r["score_test"]
    prow = []
    for k, bud in sorted(pg.items()):
        if len(bud) < 2:
            continue
        lo, hi = min(bud), max(bud)
        tags = sorted(set(bud[lo]) & set(bud[hi]))
        if len(tags) < 4:
            continue
        a, b = [bud[lo][t] for t in tags], [bud[hi][t] for t in tags]
        top1 = max(tags, key=lambda t: bud[lo][t]) == max(tags, key=lambda t: bud[hi][t])
        top3 = len(set(sorted(tags, key=lambda t: -bud[lo][t])[:3]) & set(sorted(tags, key=lambda t: -bud[hi][t])[:3]))
        prow.append([k[0], k[1], len(tags), lo, hi, spearman(a, b), top1, top3])
    if prow:
        H = ["task", "target", "recipes", "short budget", "long budget", "spearman", "same top-1", "top-3 overlap"]
        rhos = [r[5] for r in prow if r[5] is not None]
        mr = float(np.mean(rhos)) if rhos else float("nan")
        S += ["## E03 proxy fidelity (short vs long inner runs)", "",
              f"- Mean Spearman rho: **{mr:.3f}** over {len(rhos)} pairs; same best recipe in "
              f"{sum(r[6] for r in prow)}/{len(prow)}.", "", _md(H, prow), ""]
        _csv(out_dir, "proxy.csv", H, prow)
        gates.append(("Proxy budget", f"mean rho {mr:.3f} (>= 0.7: use the short budget for inner runs in loop 1)",
                      "PASS" if mr >= 0.7 else "FAIL"))

    # ----------------------------------------------------------------- E09
    e9 = []
    for p in glob.glob(os.path.join(out_dir, "ww_*.jsonl")):
        e9 += [json.loads(line) for line in open(p) if line.strip()]
    e9 = [r for r in e9 if "func" in r]
    if e9:
        g9 = defaultdict(list)
        for r in e9:
            g9[(r["maker"], r["thinking"])].append(r)
        H = ["maker", "thinking", "samples", "parse ok", "median R2", "beats zero", "beats random init",
             "median SGD-equiv steps", "warm start helps"]
        erows = []
        for (m, th), rs in sorted(g9.items()):
            pr = [r for r in rs if r["parse"] == "ok"]
            erows.append([m, th, len(rs), len(pr) / len(rs),
                          float(np.median([r["r2"] for r in pr])) if pr else None,
                          np.mean([r["beats_zero"] for r in pr]) if pr else None,
                          np.mean([r["beats_rand_init"] for r in pr]) if pr else None,
                          float(np.median([r["sgd_equiv_steps"] for r in pr])) if pr else None,
                          np.mean([r["warm_start_helps"] for r in pr]) if pr else None])
        fr = defaultdict(list)
        for r in e9:
            if r["parse"] == "ok":
                fr[(r["maker"], r["func"])].append(r["r2"])
        frows = [[m, f, len(v), float(np.median(v)), float(np.max(v))] for (m, f), v in sorted(fr.items())]
        S += ["## E09 weights written as text (tiny MLPs)", "",
              "SGD-equiv steps: full-batch Adam steps from random init needed to match the maker's training MSE "
              "(2001 = never within 2000).", "", _md(H, erows), "",
              _md(["maker", "function", "parsed", "median R2", "best R2"], frows), ""]
        _csv(out_dir, "e09_summary.csv", H, erows)
        best = max((r[6] or 0) for r in erows)
        gates.append(("Weights as text", f"best maker beats random init in {best:.0%} of parsed samples "
                                         f"(>= 50%: keep text output in loop 1; else move to the weight head)",
                      "PASS" if best >= 0.5 else "FAIL"))
        reasons = Counter(r["parse"] for r in e9 if r["parse"] != "ok")
        if reasons:
            S += [f"- Parse failures: {dict(reasons.most_common(6))}", ""]

    # ----------------------------------------------------- prompted makers
    pr_rows = [r for r in ok if r["kind"] == "train_eval" and r["recipe_tag"].startswith("maker:")]
    if pr_rows:
        H = ["task", "target", "maker recipe", "test", "g", "g default", "E[g] random 1"]
        rows_ = []
        for r in sorted(pr_rows, key=lambda r: (r["task"], r["recipe_tag"])):
            k = (r["task"], r["target"])
            rand = [s for tag, s in sweep.get(k, {}).items() if tag.startswith("rand")]
            rows_.append([r["task"], r["target"], r["recipe_tag"], r["score_test"], g(r["score_test"], k),
                          g(default.get(k), k), g(expected_best_of_k(rand, 1), k) if rand else None])
        gm = [x[4] for x in rows_ if x[4] is not None]
        S += ["## Prompted maker preview (one-shot recipes)", "",
              f"- Mean g of prompted recipes: {np.mean(gm) if gm else float('nan'):.3f} over {len(gm)} runs.", "",
              _md(H, rows_), ""]
        _csv(out_dir, "prompted_preview.csv", H, rows_)
    art = []
    for p in glob.glob(os.path.join(out_dir, "artifacts", "*.jsonl")):
        art += [json.loads(line) for line in open(p) if line.strip()]
    if art:
        S += [f"- Maker recipe parse rate: {np.mean([a['parse_ok'] for a in art]):.0%}; "
              f"mean fields fixed or defaulted: {np.mean([a['n_fixed'] for a in art]):.1f}", ""]

    # -------------------------------------------------------- dev vs test
    dt = [(r["score_dev"], r["score_test"]) for r in ok if r["kind"] == "train_eval"]
    if len(dt) >= 10:
        a, b = zip(*dt)
        if np.std(a) > 0 and np.std(b) > 0:
            S += ["## Dev vs hidden test", "",
                  f"- Pearson r between dev ({cfg['data']['dev_n']} items) and test scores: "
                  f"{np.corrcoef(a, b)[0, 1]:.3f} over {len(dt)} runs. A maker that reads dev scores sees "
                  "this much of the true signal.", ""]

    # --------------------------------------------------------------- LLM
    lp = os.path.join(out_dir, "llm_phase.json")
    if os.path.exists(lp):
        st = json.load(open(lp))
        S += ["## LLM phase", ""] + [f"- {k}: {json.dumps({x: y for x, y in v.items() if x != 'traceback'})}"
                                     for k, v in st.items()] + [""]

    # ----------------------------------------------------------- failures
    if bad:
        c = Counter(r.get("error", "?")[:120] for r in bad)
        S += ["## Failures", ""] + [f"- {n} x `{e}`" for e, n in c.most_common(10)] + [""]
        H = ["id", "task", "target", "recipe", "error"]
        _csv(out_dir, "failures.csv", H, [[r["id"], r.get("task"), r.get("target"), r.get("recipe_tag"),
                                            r.get("error")] for r in bad])

    # -------------------------------------------------------------- gates
    G = ["## Gate 0 checks", "", _md(["check", "measure", "verdict"], gates) if gates else "No gate data yet.", ""]
    S = S[:2] + G + S[2:]

    # flat CSV of all rows
    H = ["id", "status", "exps", "kind", "task", "family", "target", "recipe_tag", "seed", "budget_mult",
         "score_test", "score_dev", "steps_done", "train_s", "eval_s", "wall_s", "loss_first", "loss_last",
         "peak_mem_gb", "worker", "commit", "recipe", "error"]
    _csv(out_dir, "runs.csv", H, [[("|".join(r.get(h) or []) if h == "exps" else
                                    json.dumps(r.get(h)) if h == "recipe" else r.get(h)) for h in H] for r in rows])
    path = os.path.join(out_dir, "summary.md")
    with open(path, "w") as f:
        f.write("\n".join(S))
    return path
