"""安全门（L1）：每个技能执行前逐条检查契约里的前置条件。全部在代码里强制，不靠提示词。

没过就是 refused，机械臂不动。每次检查都记一条 gate 事件。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from . import config
from .backends.base import Backend
from .obs import ObsTable
from .runlog import RunLog

DEFAULT_MAX_MOTIONS = 40


@dataclass
class Ctx:
    log: RunLog
    backend: Backend
    scene: dict
    specs: dict
    obs: ObsTable
    allow_motion: bool = False


def stop_files(ctx: Ctx) -> list[Path]:
    return [p for p in (config.runs_dir() / "STOP", ctx.log.dir / "STOP") if p.exists()]


class _Lazy:
    """一次门检查里机械臂状态只读一次（真机上每读一次都要开串口）。"""

    def __init__(self, ctx: Ctx) -> None:
        self.ctx, self._arm = ctx, None

    @property
    def arm(self) -> dict:
        if self._arm is None:
            self._arm = self.ctx.backend.arm_state()
        return self._arm


def _target(ctx: Ctx, args: dict) -> dict | None:
    return ctx.obs.get(args.get("target", ""))


def no_pending_unknown(ctx, spec, args, lazy):
    return "pending_unknown" if ctx.log.state().get("pending_unknown") else None


def not_stopped(ctx, spec, args, lazy):
    return "stop_requested" if stop_files(ctx) else None


def within_budget(ctx, spec, args, lazy):
    s = ctx.log.state()
    return "budget_exceeded" if s.get("motions", 0) >= s.get("max_motions", DEFAULT_MAX_MOTIONS) else None


def _unreadable(lazy) -> str | None:
    """读不到机械臂（串口不在、命令没返回读数）就是读不到，不能当成"夹爪没张开""姿态不对"：
    真机 12-07 22:51、22:55 从臂的 USB 串口不在，四件都报 gripper_not_open 被跳过，看不出是线的问题。"""
    return None if lazy.arm.get("ok") else "arm_unreadable"


def gripper_open(ctx, spec, args, lazy):
    return _unreadable(lazy) or (None if lazy.arm.get("gripper") == "open" else "gripper_not_open")


def gripper_not_holding(ctx, spec, args, lazy):
    return gripper_open(ctx, spec, args, lazy)


def gripper_holding(ctx, spec, args, lazy):
    # 读不到负载，量得到的只有"夹爪是合着的"；真夹住没有，要等放下以后验证器看。
    return _unreadable(lazy) or (None if lazy.arm.get("gripper") == "closed" else "not_holding")


def region_visible(ctx, spec, args, lazy):
    want = ctx.scene["regions"][args["region"]]["view_pose"]
    return _unreadable(lazy) or (None if lazy.arm.get("pose") == want else "view_blocked")


def target_fresh(ctx, spec, args, lazy):
    row = _target(ctx, args)
    if row is None:
        return "unknown_observation"
    age_s = (time.monotonic_ns() - row["t_mono_ns"]) / 1e9
    return None if 0 <= age_s <= spec["params"].get("target_fresh_s", 60) else "stale_observation"


def target_is_latest(ctx, spec, args, lazy):
    row, last = _target(ctx, args), ctx.obs.latest()
    return None if row and last and row["handle"] == last["handle"] else "stale_observation"


def target_reachable(ctx, spec, args, lazy):
    row = _target(ctx, args)
    return None if row and row.get("reachable") else "out_of_coverage"


CHECKS = {f.__name__: f for f in (no_pending_unknown, not_stopped, within_budget, gripper_open, gripper_not_holding,
                                  gripper_holding, region_visible, target_fresh, target_is_latest, target_reachable)}


def check(ctx: Ctx, spec: dict, args: dict, call_id: str) -> str | None:
    """返回第一条没过的原因；全过返回 None。"""
    results, refusal = [], None
    if spec["motion"] and ctx.backend.real and not ctx.allow_motion:
        refusal = "motion_not_allowed"          # L2：真机上会动的命令必须显式带 --allow-motion
        results.append({"check": "allow_motion", "passed": False})
    lazy = _Lazy(ctx)
    for name in spec["preconditions"]:
        if refusal:
            break
        why = CHECKS[name](ctx, spec, args, lazy)
        results.append({"check": name, "passed": why is None})
        refusal = why
    ctx.log.event("gate", {"skill": spec["name"], "passed": refusal is None, "refusal": refusal, "checks": results}, call_id)
    return refusal
