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
                  "unsupported_object", "empty_photo_stale")
FORCED_OPERATOR = ("motion_fault", "timeout", "no_result", "stop_requested", "backend_refused", "camera_error",
                   "arm_unreadable", "empty_photo_stale")   # 这些原因配方不许改成自动处理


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


# object.yaml 里认识的键（2026-12-18，架构审计 3.2：原来读的人各读各的，拼错的键悄悄被忽略）。
# 来历：库里现有的物体、RT-New 试点的两件、rt capture 建条目和 fit 会写的、适配器和规则会读的。加新键时在这里登记。
_METHOD_KEYS = {"hover", "hover_extra_k", "aim", "aim_correct", "align", "grasp", "grip", "place"}        # 抓法：顶层和每个摆法里都能写
OBJECT_KEYS = {
    "": {"schema_version", "id", "names", "material", "material_source", "registered", "detect", "shape", "poses", "size_mm", "stats",
         "grip_max", "grip_max_source", "hover_rule", "aim_correct_rule", "fit_decision", "unusable"} | _METHOD_KEYS,
    "registered": {"scene", "date", "by", "demo", "demo_pose", "pose_note", "demo_grip_max", "photo_rule"},
    "detect": {"method"},
    "align": {"mode", "act", "wrist_rel", "wrist_rel_source", "tol_ref_px", "step_max_ref_px", "total_max_ref_px", "calls_max", "min_score",
              "probe_ref_px"},
    "grip": {"mode", "cap", "judge", "source", "pin", "demo_command"},
    "grasp": {"mode", "k_up", "fit_k_up", "hold_reading", "source", "note", "residual_counts", "res_counts", "start_k", "clearance_k",
              "wrist_photo"},
    "place": {"k_up", "rule", "source", "note", "required_pose", "demo_release_k", "demo_release_residual", "at"},
    "shape": {"yaw_free"},
    "size_mm": {"length", "width", "height"},
    "stats": {"attempts", "successes", "last_failure"},
}


def check_object(od, object_id: str | None = None) -> list[str]:
    """一份 object.yaml 里不认识的键和几样明显不对的值。返回问题列表，空表示没看出问题。**只报不拦**：值合不合法仍由用它的地方各自检查。"""
    import difflib

    if not isinstance(od, dict):
        return ["不是一个映射"]
    errs: list[str] = []

    def keys(d: dict, where: str, allowed: set) -> None:
        for k in d:
            if k not in allowed:
                near = difflib.get_close_matches(str(k), sorted(allowed), n=1)
                errs.append(f"{where}不认识的键 {k!r}" + (f"（是不是 {near[0]!r}）" if near else ""))

    def sections(d: dict, where: str) -> None:
        for name, allowed in OBJECT_KEYS.items():
            if name and name in d and d[name] is not None:
                if isinstance(d[name], dict):
                    keys(d[name], f"{where}{name}.", allowed)
                else:
                    errs.append(f"{where}{name} 应该是一个映射")

    keys(od, "", OBJECT_KEYS[""])
    sections(od, "")
    poses = od.get("poses")
    if poses is not None and not isinstance(poses, dict):
        errs.append("poses 应该是一个映射")
    for pose, var in (poses or {}).items() if isinstance(poses, dict) else ():
        if not isinstance(var, dict):
            errs.append(f"poses.{pose} 应该是一个映射")
            continue
        keys(var, f"poses.{pose}.", _METHOD_KEYS)
        sections(var, f"poses.{pose}.")
    if object_id is not None and od.get("id") != object_id:
        errs.append(f"id 是 {od.get('id')!r}，目录名是 {object_id!r}")
    names = od.get("names")
    if not (isinstance(names, list) and names and all(isinstance(n, str) and n for n in names)):
        errs.append("names 应该是非空的名字列表")
    if od.get("material") is not None and od["material"] not in MATERIALS:
        errs.append(f"material 只认 {sorted(MATERIALS)}，现在是 {od['material']!r}")
    demo_pose = (od.get("registered") or {}).get("demo_pose") if isinstance(od.get("registered"), dict) else None
    if demo_pose is not None and isinstance(poses, dict) and demo_pose not in poses:
        errs.append(f"registered.demo_pose 是 {demo_pose!r}，poses 里没有这个摆法")
    return errs


def object_warnings(object_id: str) -> list[str]:
    try:
        return check_object(obj(object_id), object_id)
    except (Missing, yaml.YAMLError) as e:
        return [f"读不了：{e}"]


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


# ---- 空桌面照片的记录 ----
# 空桌面照片（scenes/<场景>/empty_<区域>.png）不进 git（会拍到房间），被换掉了 git 看不出来。所以拍的时候在旁边写一份记录 empty_<区域>.json（进 git）：
# 照片的哈希、拍的时候机械臂在哪个拍照姿态、读到的关节、停靠姿态的设置。用之前核对，对不上就不用（本人 2026-12-08 提的）。
# 起因：12-08 00:38–00:39 两次没找到瓶子。停靠姿态换回去了，空桌面照片还是在另一个停靠姿态拍的，照片里机械臂和它的影子在别处，做差多出一大块。


def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _park_setting() -> dict | None:
    park = (config.machine().get("p2") or {}).get("park")
    return None if not park else {"joints": [int(v) for v in park["joints"]], "base_min": park.get("base_min")}


def empty_photo_paths(scene_id: str, region: str) -> tuple[Path, Path]:
    d = config.lib_dir() / "scenes" / scene_id
    return d / f"empty_{region}.png", d / f"empty_{region}.json"


def record_empty_photo(sc: dict, region: str, arm_joints: list[int] | None, by: str = "rt capture empty", **extra) -> dict:
    """照片已经装进库之后调用：写它的记录。arm_joints 是拍之前读到的关节（拍照本身不开串口）。"""
    img, meta_p = empty_photo_paths(sc["id"], region)
    view = sc["regions"][region]["view_pose"]
    meta = dict(image=img.name, sha256=_sha256(img), recorded=datetime.now().isoformat(timespec="seconds"), region=region, view_pose=view,
                arm_joints=None if arm_joints is None else [int(v) for v in arm_joints], park=_park_setting() if view == "park" else None, by=by, **extra)
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    return meta


def empty_photo_problem(sc: dict, region: str) -> str | None:
    """这个区域的空桌面照片现在能不能用来做差：None = 能用，否则是给人看的原因（要重拍）。只读文件，不碰硬件。"""
    img, meta_p = empty_photo_paths(sc["id"], region)
    redo = f"重拍：rt capture empty --region {region} --replace"
    if not img.exists():
        return f"没有 {img.name}：先拍空桌面（rt capture empty --region {region}）"
    if not meta_p.exists():
        return f"{img.name} 没有记录（{meta_p.name}）：不知道它是在哪个姿态拍的。{redo}"
    meta = json.loads(meta_p.read_text())
    if meta.get("sha256") != _sha256(img):
        return (f"{img.name} 和记录里的不是同一张（记录是 {meta.get('recorded')} 写的）：照片被换过，但不是用 rt capture empty 换的。"
                f"确认现在这张是在当前拍照姿态拍的，就{redo}；要换回记录里那张，按记录找回原图")
    view = sc["regions"][region]["view_pose"]
    if meta.get("view_pose") != view:
        return f"{img.name} 是机械臂在 {meta.get('view_pose')} 时拍的，场景库现在拍这个区域用 {view}。{redo}"
    if view == "park":
        now, then = _park_setting(), meta.get("park")
        if (now or {}).get("joints") != (then or {}).get("joints"):
            return (f"{img.name} 拍的时候停靠姿态是 {(then or {}).get('joints')}，machine.yaml 现在是 {(now or {}).get('joints')}："
                    f"照片里机械臂和它的影子不在现在的位置，做差会多出一块。{redo}")
    return None
