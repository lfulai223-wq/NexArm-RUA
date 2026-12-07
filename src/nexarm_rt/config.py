"""路径和后端选择。import 这个模块不会打开任何设备。"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
REAL_BACKENDS = ("p2",)          # 会碰真机的后端
BACKENDS = ("mock", "p2", "p2fake")


def runs_dir() -> Path:
    return Path(os.environ.get("RT_RUNS_DIR", REPO / "runs"))


def lib_dir() -> Path:
    return Path(os.environ.get("RT_LIB_DIR", REPO / "libraries"))


def records_dir() -> Path:
    """抓取记录（规则的证据）。不放在 libraries/ 里：那里的内容哈希记进每次运行，记录一追加哈希就变。"""
    return Path(os.environ.get("RT_RECORDS_DIR", REPO / "records"))


def machine() -> dict:
    return yaml.safe_load((REPO / "machine.yaml").read_text())


def backend_name() -> str:
    name = os.environ.get("RT_BACKEND") or machine()["backend"]["default"]
    if name not in BACKENDS:
        raise SystemExit(f"未知后端 {name!r}，可选：{', '.join(BACKENDS)}")
    return name


def is_real(name: str) -> bool:
    return name in REAL_BACKENDS


def hardware_allowed() -> bool:
    """真机后端的总开关。只认环境变量，由人在自己的终端里设；代码里任何地方都不设它。"""
    return os.environ.get("RT_ALLOW_HARDWARE") == "1"
