"""CPU tests with tiny random models. Run: MM_TINY=1 pytest -q  (takes ~1-2 min)."""
import json
import os
import subprocess
import sys

os.environ["MM_TINY"] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pytest  # noqa: E402
import torch  # noqa: E402

from mm import data, lora, recipes  # noqa: E402
from mm.analysis.report import expected_best_of_k, spearman  # noqa: E402
from mm.config import load_batch, smoke_overrides  # noqa: E402
from mm.evaluate import evaluate  # noqa: E402
from mm.executors.recipe_lora import train  # noqa: E402
from mm.makers import prompted_recipe  # noqa: E402
from mm.run.jobs import expand  # noqa: E402
from mm.run.ledger import Ledger  # noqa: E402
from mm.targets import LoadedTarget  # noqa: E402
from mm.tasks.suite import all_task_ids, build_task, select_tasks  # noqa: E402
from mm.weightspace import tiny as ws  # noqa: E402

DEV = torch.device("cpu")


def test_tasks_disjoint_and_deterministic():
    for tid in all_task_ids():
        a = build_task(tid, 300, 16, 32, 7)
        b = build_task(tid, 300, 16, 32, 7)
        assert [e.x for e in a.test] == [e.x for e in b.test]
        held = {e.x for e in a.test} | {e.x for e in a.dev}
        assert not held & {e.x for e in a.train}
        assert len(a.test) == 32 and len(a.dev) == 16 and len(a.train) == 300
        assert not hasattr(a.view(), "test")
    assert len(select_tasks({"per_family": 2})) == 12
    assert len(select_tasks({"spread": 2})) == 2


def test_lora_identity_train_and_disable():
    T = LoadedTarget("t", "x", recipes.R_MAX)
    task = build_task("alg/reverse_word", 128, 8, 16, 1)
    x = T.tok([task.prompt("abc")], return_tensors="pt")
    with torch.no_grad():
        base = T.model(**x).logits
    lora.configure(T.handles, 8, 16, "attn", 0)
    with torch.no_grad():
        assert torch.allclose(base, T.model(**x).logits)  # B = 0 at init
    pool = data.encode(T.tok, task, task.train)
    info = train(T, pool, dict(recipes.DEFAULT, steps=40, lr=3e-3, n_train=128), 0, 1.0, 60, DEV)
    assert info["steps_done"] == 40 and info["loss_last"] < info["loss_first"]
    acc, preds = evaluate(T, task, task.test, 8, 16, DEV)
    assert 0.0 <= acc <= 1.0 and len(preds) == 16
    lora.disable(T.handles)
    with torch.no_grad():
        assert torch.allclose(base, T.model(**x).logits)


def test_recipe_clip_and_sampling():
    import random

    r = recipes.sample(random.Random(0))
    assert recipes.clip(r) == (r, 0)
    c, fixed = recipes.clip({"lr": 1.0, "steps": 333, "modules": "nope"})
    assert c["lr"] == 3e-3 and c["steps"] == 400 and c["modules"] == "all" and fixed > 0
    rec, ok, _ = prompted_recipe.parse('sure: {"lr": 0.001, "steps": 100, "rank": 8}')
    assert ok and rec["lr"] == 0.001 and rec["rank"] == 8


def test_weight_parse_and_score():
    base = ws.Baselines("linear", sgd_steps=200, n_seeds=2)
    W1 = [[0.0]] * 8
    W1[0] = [1.0]
    txt = json.dumps({"W1": W1, "b1": [0.0] * 8, "W2": [0.5] + [0.0] * 7, "b2": 1.0})
    row = ws.score("linear", txt, base)
    assert row["parse"] == "ok" and row["r2"] > 0.5
    assert ws.score("linear", "no json here", base)["parse"] == "no_json"
    assert ws.score("linear", '{"W1": [[1]], "b1": [0], "W2": [0], "b2": 0}', base)["parse"].startswith("bad_shape")


def test_stats_helpers():
    assert expected_best_of_k([0.1, 0.2, 0.3], 3) == pytest.approx(0.3)
    assert expected_best_of_k([0.1, 0.2, 0.3], 1) == pytest.approx(0.2)
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)


def test_expand_dedupes_and_ledger_resume(tmp_path):
    cfg = load_batch(os.path.join(ROOT, "batches", "b00.yaml"))
    cfg["results_dir"] = str(tmp_path)
    jobs = expand(cfg)
    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids))
    # E02 and E04 share default-recipe runs on smollm2-360m seed 0; E01 too.
    shared = [j for j in jobs if j["recipe_tag"] == "default" and j["seed"] == 0 and j["target"] == "smollm2-360m"
              and j["task"] == "alg/reverse_word"]
    assert len(shared) == 1 and {"E01", "E02", "E04"} <= set(shared[0]["exps"])
    led = Ledger(str(tmp_path / "runs.jsonl"))
    led.append({"id": ids[0], "status": "ok"})
    led.append({"id": ids[1], "status": "failed"})
    assert led.done_ids(2) == {ids[0]}
    led.append({"id": ids[1], "status": "failed"})
    assert led.done_ids(2) == {ids[0], ids[1]}


def test_smoke_end_to_end(tmp_path):
    """Whole pipeline through the CLI: LLM phase, 2 workers, report, bundle."""
    cmd = [sys.executable, "-m", "mm", "smoke", os.path.join(ROOT, "batches", "b00.yaml"), "--tiny",
           "--workers", "2", "--results-dir", str(tmp_path)]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert "SMOKE PASS" in p.stdout, p.stdout[-3000:] + p.stderr[-3000:]
    summary = open(tmp_path / "b00_smoke" / "summary.md").read()
    assert "Gate 0 checks" in summary and "E09" in summary
    cfg = smoke_overrides(load_batch(os.path.join(ROOT, "batches", "b00.yaml")))
    cfg["results_dir"] = str(tmp_path)
    b = subprocess.run([sys.executable, "-m", "mm", "bundle", os.path.join(ROOT, "batches", "b00.yaml"), "--tiny",
                        "--smoke", "--results-dir", str(tmp_path)], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert b.returncode == 0, b.stderr[-2000:]
    assert (tmp_path / "b00_smoke_bundle.zip").exists()


def test_shards_partition_and_merge(tmp_path):
    from mm.analysis.report import _load_rows
    from mm.run.jobs import shard_of

    batch = os.path.join(ROOT, "tests", "fixtures", "tiny_batch.yaml")
    base = [sys.executable, "-m", "mm", "run", batch, "--tiny", "--workers", "1", "--results-dir", str(tmp_path)]
    for i in (0, 1):
        p = subprocess.run(base + ["--shard", f"{i}/2"], cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    out = tmp_path / "tiny"
    ledgers = sorted(f.name for f in out.glob("runs*.jsonl"))
    assert ledgers == ["runs.s0of2.jsonl", "runs.s1of2.jsonl"]
    cfg = load_batch(batch)
    cfg["results_dir"] = str(tmp_path)
    jobs = expand(cfg)  # artifacts now exist, so E06p jobs expand too
    rows = _load_rows(str(out))
    assert {r["id"] for r in rows if r["status"] == "ok"} == {j["id"] for j in jobs}
    s0 = [json.loads(x) for x in open(out / "runs.s0of2.jsonl")]
    assert any(r["recipe_tag"].startswith("maker:") for r in s0)  # maker jobs live on shard 0
    assert all(shard_of(j, 2) == 0 for j in jobs if "origin" in j)
    # Re-running a shard does nothing: every job is already done somewhere.
    p = subprocess.run(base + ["--shard", "1/2"], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert "0 jobs to run" in p.stdout
    assert (out / "cost.s0of2.json").exists()


def test_cost_guard_stops_new_jobs(tmp_path):
    batch = os.path.join(ROOT, "tests", "fixtures", "tiny_batch.yaml")
    prof = os.path.join(ROOT, "tests", "fixtures", "pricey.yaml")
    status = tmp_path / "status.json"
    p = subprocess.run([sys.executable, "-m", "mm", "run", batch, "--tiny", "--workers", "1", "--profile", prof,
                        "--results-dir", str(tmp_path), "--status-file", str(status)],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    st = json.load(open(status))
    assert st["done"] == 0 and st["remaining"] > 0
