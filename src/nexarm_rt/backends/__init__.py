"""选后端。真机后端要同时满足：RT_BACKEND 指明、RT_ALLOW_HARDWARE=1。"""

from __future__ import annotations

from pathlib import Path

from .. import config
from .base import Backend


def get_backend(name: str, run_dir: Path, scene: dict) -> Backend:
    if name == "mock":
        from .mock import MockBackend

        return MockBackend(run_dir, scene)
    if name in ("p2", "p2fake"):
        if name == "p2" and not config.hardware_allowed():
            raise SystemExit("真机后端 p2 需要本人在终端里设 RT_ALLOW_HARDWARE=1。没有设，拒绝启动。")
        from .p2 import P2Backend

        return P2Backend(run_dir, scene, fake=(name == "p2fake"))
    raise SystemExit(f"未知后端 {name!r}")
