"""Append-only, crash-safe results ledger (JSON lines, fsync per row)."""
from __future__ import annotations

import glob
import json
import os


def read_rows(paths) -> list[dict]:
    out = []
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # a torn last line after a hard crash or a sync mid-write
    return out


class Ledger:
    """Writes to its own file (one per shard). `done_ids` reads every runs*.jsonl in the
    folder, so a job finished by any shard, on any machine, is never run twice."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def all_paths(self) -> list[str]:
        d = os.path.dirname(self.path)
        return sorted(glob.glob(os.path.join(d, "runs*.jsonl")))

    def rows(self) -> list[dict]:
        return read_rows([self.path])

    def append(self, row: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def done_ids(self, max_attempts: int) -> set[str]:
        ok, fails = set(), {}
        for r in read_rows(self.all_paths()):
            if r.get("status") == "ok":
                ok.add(r["id"])
            else:
                fails[r["id"]] = fails.get(r["id"], 0) + 1
        return ok | {i for i, n in fails.items() if n >= max_attempts}
