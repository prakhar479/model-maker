"""Append-only, crash-safe results ledger (JSON lines, fsync per row)."""
from __future__ import annotations

import json
import os


class Ledger:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def rows(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        out = []
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # a torn last line after a hard crash
        return out

    def append(self, row: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def done_ids(self, max_attempts: int) -> set[str]:
        ok, fails = set(), {}
        for r in self.rows():
            if r.get("status") == "ok":
                ok.add(r["id"])
            else:
                fails[r["id"]] = fails.get(r["id"], 0) + 1
        return ok | {i for i, n in fails.items() if n >= max_attempts}
