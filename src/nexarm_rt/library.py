"""物体库、场景库、配方库的读取和检查。配方的批准状态存在旁边的 .status.json 里，和内容哈希绑定。"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import yaml

from . import config

GOAL_TYPES = ("object_at_slot",)
ACTIONS = ("restart", "ask_task_layer", "ask_operator", "abort")
VERIFY_REASONS = ("object_missing", "placement_off", "view_blocked", "arm_unreadable", "camera_moved", "camera_error",
                  "unsupported_object")
FORCED_OPERATOR = ("motion_fault", "timeout", "no_result", "stop_requested", "backend_refused", "camera_error",
                   "arm_unreadable")   # 这些原因配方不许改成自动处理


class Missing(Exception):
    """库里没有要找的东西。"""


def _load(path: Path) -> dict:
    if not path.exists():
        raise Missing(f"库里没有 {path.relative_to(config.lib_dir())}")
    return yaml.safe_load(path.read_text())


def scene(scene_id: str) -> dict:
    return _load(config.lib_dir() / "scenes" / scene_id / "scene.yaml")


# 物体的材质（本人 2026-12-06 定：技能库里除了名字还要标材质）。只有 soft 影响抓法：rt capture fit 给它写限力合爪（grip.mode: limited）；其余只是标签。
MATERIALS = {"plastic": "塑料", "paper_box": "纸盒", "metal": "金属", "soft": "软材质"}       # soft：毛绒这类会被夹扁的（本人 2026-12-06 加）


def obj(object_id: str) -> dict:
    return _load(config.lib_dir() / "objects" / object_id / "object.yaml")


def recipe_path(recipe_id: str) -> Path:
    return config.lib_dir() / "recipes" / f"{recipe_id}.yaml"


def recipe(recipe_id: str) -> dict:
    return _load(recipe_path(recipe_id))


def list_ids(kind: str) -> list[str]:
    d = config.lib_dir() / kind
    if kind == "recipes":
        return sorted(p.stem for p in d.glob("*.yaml"))
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def recipe_hash(r: dict) -> str:
    return hashlib.sha256(json.dumps(r, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def check_recipe(r: dict, specs: dict) -> list[str]:
    """静态检查：技能存在、输入合法、名字在库里、变量先绑定后使用、重试规则只用允许的动作。返回问题列表，空表示通过。"""
    from .contracts import validate_inputs

    errs: list[str] = []
    try:
        sc = scene(r.get("scene", ""))
    except Missing as e:
        return [str(e)]
    bound: set[str] = set()
    reasons = set(VERIFY_REASONS)
    if not r.get("steps"):
        errs.append("steps 为空")
    for i, step in enumerate(r.get("steps", []), 1):
        step = dict(step)
        name, alias = step.pop("skill", None), step.pop("as", None)
        if name not in specs:
            errs.append(f"第 {i} 步：没有技能 {name!r}")
            continue
        spec = specs[name]
        reasons.update(spec["failure_codes"])
        args = {}
        for k, v in step.items():
            if isinstance(v, str) and v.startswith("$"):
                if v[1:] not in bound:
                    errs.append(f"第 {i} 步：变量 {v} 还没有绑定")
                if spec["inputs"].get(k, {}).get("type") != "ObsRef":
                    errs.append(f"第 {i} 步：{k} 不是观测句柄类型，不能用变量")
                args[k] = "obs_0000"
            else:
                args[k] = v
        errs += [f"第 {i} 步（{name}）：{e}" for e in validate_inputs(spec, args)]
        for k, v in args.items():
            t = spec["inputs"].get(k, {}).get("type")
            if t == "RegionId" and v not in sc["regions"]:
                errs.append(f"第 {i} 步：场景 {sc['id']} 里没有区域 {v!r}")
            if t == "SlotId" and v not in sc["slots"]:
                errs.append(f"第 {i} 步：场景 {sc['id']} 里没有槽位 {v!r}")
            if t == "ObjectId":
                try:
                    obj(v)
                except Missing:
                    errs.append(f"第 {i} 步：物体库里没有 {v!r}")
        if alias:
            if "observation" not in spec.get("effects", []):
                errs.append(f"第 {i} 步：{name} 不产生观测，不能用 as")
            bound.add(alias)
    g = r.get("goal") or {}
    if g.get("type") not in GOAL_TYPES:
        errs.append(f"goal.type 必须是 {GOAL_TYPES} 之一")
    else:
        if g.get("slot") not in sc["slots"]:
            errs.append(f"goal：没有槽位 {g.get('slot')!r}")
        try:
            obj(g.get("object", ""))
        except Missing:
            errs.append(f"goal：物体库里没有 {g.get('object')!r}")
    rt = r.get("retry") or {}
    if not isinstance(rt.get("max_attempts"), int) or not 1 <= rt["max_attempts"] <= 5:
        errs.append("retry.max_attempts 必须是 1–5 的整数")
    for reason, action in (rt.get("on_failure") or {}).items():
        if reason not in reasons:
            errs.append(f"retry.on_failure：这份配方里没有哪一步会报 {reason!r}")
        if action not in ACTIONS:
            errs.append(f"retry.on_failure.{reason}：动作必须是 {ACTIONS} 之一")
        if reason in FORCED_OPERATOR and action != "ask_operator":
            errs.append(f"retry.on_failure.{reason}：这个原因只能 ask_operator")
    for o in rt.get("task_layer_options", ["restart", "abort"]):
        if o not in ("restart", "abort"):
            errs.append(f"retry.task_layer_options：只能是 restart / abort，收到 {o!r}")
    return errs


# ---- 批准状态：draft → dry_run_passed → approved，和内容哈希绑定；配方一改，状态自动退回 draft ----
def _status_path(recipe_id: str) -> Path:
    return recipe_path(recipe_id).with_suffix(".status.json")


def recipe_status(recipe_id: str) -> dict:
    h = recipe_hash(recipe(recipe_id))
    p = _status_path(recipe_id)
    st = json.loads(p.read_text()) if p.exists() else {}
    dry = st.get("dry_run") if (st.get("dry_run") or {}).get("hash") == h else None
    appr = st.get("approved") if (st.get("approved") or {}).get("hash") == h else None
    status = "approved" if (dry and appr) else "dry_run_passed" if dry else "draft"
    return dict(id=recipe_id, hash=h, status=status, dry_run=dry, approved=appr)


def _write_status(recipe_id: str, key: str, value: dict) -> None:
    p = _status_path(recipe_id)
    st = json.loads(p.read_text()) if p.exists() else {}
    st[key] = value
    p.write_text(json.dumps(st, ensure_ascii=False, indent=1) + "\n")


def mark_dry_run(recipe_id: str, run_id: str, scenarios: list[str]) -> None:
    _write_status(recipe_id, "dry_run", dict(hash=recipe_hash(recipe(recipe_id)), run_id=run_id, scenarios=scenarios,
                                             at=datetime.now().isoformat(timespec="seconds")))


def approve(recipe_id: str, by: str) -> dict:
    st = recipe_status(recipe_id)
    if st["status"] == "draft":
        raise SystemExit("这份配方还没有通过空跑（rt recipe dry-run），不能批准")
    _write_status(recipe_id, "approved", dict(hash=st["hash"], by=by, at=datetime.now().isoformat(timespec="seconds")))
    return recipe_status(recipe_id)
