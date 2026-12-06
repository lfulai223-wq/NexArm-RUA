"""观测表：locate 的每个结果存一行，任务层只拿到句柄（obs_0007），拿不到坐标。"""

from __future__ import annotations

import json
import time
from pathlib import Path


class ObsTable:
    def __init__(self, run_dir: Path) -> None:
        self.path = Path(run_dir) / "observations.jsonl"

    def _rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def add(self, row: dict) -> str:
        rows = self._rows()
        handle = f"obs_{len(rows) + 1:04d}"
        row = dict(handle=handle, t_mono_ns=time.monotonic_ns(), t_wall=time.time(), **row)
        with self.path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return handle

    def get(self, handle: str) -> dict | None:
        return next((r for r in self._rows() if r["handle"] == handle), None)

    def latest(self) -> dict | None:
        rows = self._rows()
        return rows[-1] if rows else None

    @staticmethod
    def public(row: dict) -> dict:
        """给任务层看的那部分：不含坐标。"""
        return {k: row[k] for k in ("handle", "object", "region", "reachable", "image") if k in row}
