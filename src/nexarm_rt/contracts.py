"""技能契约、五值状态、结果信封。契约内容在 skills/contracts.yaml。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import yaml

CONTRACTS = Path(__file__).parent / "skills" / "contracts.yaml"
OBS_RE = re.compile(r"^obs_\d{4}$")
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")     # 库里的名字：字母开头，装不下数字坐标
TYPES = ("ObsRef", "ObjectId", "SlotId", "RegionId")


class Status(str, Enum):
    succeeded = "succeeded"     # 走完且自查通过；物理效果要验证器确认
    failed = "failed"           # 走了但没达到效果
    refused = "refused"         # 安全门或前置条件没过，机械臂没动
    cancelled = "cancelled"     # 被停止请求中断
    unknown = "unknown"         # 结果不确定：超时、掉线、故障。不许直接重试


@dataclass
class Outcome:
    """后端做完一件事的说法。claims 只是说法，验证器不读。"""

    status: Status
    reason: str | None = None
    retryable: bool = False
    claims: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    motion: dict = field(default_factory=dict)
    detail: dict = field(default_factory=dict)

    @classmethod
    def ok(cls, **kw) -> "Outcome":
        return cls(Status.succeeded, **kw)

    @classmethod
    def fail(cls, reason: str, retryable: bool = True, **kw) -> "Outcome":
        return cls(Status.failed, reason, retryable, **kw)

    @classmethod
    def refuse(cls, reason: str, **kw) -> "Outcome":
        return cls(Status.refused, reason, False, **kw)

    @classmethod
    def unknown(cls, reason: str, **kw) -> "Outcome":
        return cls(Status.unknown, reason, False, **kw)


def load_specs(path: Path = CONTRACTS) -> dict[str, dict]:
    from . import gate  # 只为核对前置条件的名字；gate 不 import skills

    doc = yaml.safe_load(path.read_text())
    specs = doc["skills"]
    for name, s in specs.items():
        s["name"] = name
        s.setdefault("preconditions", [])
        s.setdefault("failure_codes", [])
        s.setdefault("inputs", {})
        s.setdefault("params", {})
        for k, v in s["inputs"].items():
            if v.get("type") not in TYPES:
                raise ValueError(f"技能 {name} 的输入 {k} 类型 {v.get('type')!r} 不认识")
        for p in s["preconditions"]:
            if p not in gate.CHECKS:
                raise ValueError(f"技能 {name} 的前置条件 {p!r} 在 gate.py 里没有实现")
    return specs


def validate_inputs(spec: dict, args: dict) -> list[str]:
    """只查形状：缺没缺、多没多、是不是句柄或名字。名字在库里存不存在由 gate 查。"""
    errs = []
    for k, v in spec["inputs"].items():
        if k not in args and v.get("required", True):
            errs.append(f"缺少输入 {k}")
    for k, v in args.items():
        if k not in spec["inputs"]:
            errs.append(f"不认识的输入 {k}")
            continue
        t = spec["inputs"][k]["type"]
        if not isinstance(v, str):
            errs.append(f"{k} 必须是字符串（{t}），收到 {type(v).__name__}")
        elif t == "ObsRef" and not OBS_RE.match(v):
            errs.append(f"{k} 必须是观测句柄（例如 obs_0007），收到 {v!r}")
        elif t != "ObsRef" and not NAME_RE.match(v):
            errs.append(f"{k} 必须是库里的名字（{t}），收到 {v!r}")
    return errs


def envelope(spec: dict, call_id: str, out: Outcome, observations: list[str], t_start: str, t_end: str) -> dict:
    return dict(skill=spec["name"], version=spec["version"], call_id=call_id, status=out.status.value, reason=out.reason,
                retryable=out.retryable, claims=out.claims, observations=observations, evidence=out.evidence,
                motion=out.motion, detail=out.detail, t_start=t_start, t_end=t_end)
