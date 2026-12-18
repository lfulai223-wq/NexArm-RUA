"""一次评测试验（rt trial）：按预先生成的规格摆物体、下一句指令、按顺序抓放并验证、到点提示人做干扰、每次验证之前请人给现场打标、
最后复查一轮，写一条试验记录。设计和判定标准见 docs/eval-plan.md 和预先登记文件（evals/<规格>/prereg.md）。

这里不做新的决定，只是把已有的东西按试验的规矩串起来：
- 指令 → 配方顺序：任务层（tasklayer.plan），用规格里写的规划器（planner，默认 keyword）。
- 一件失败、配方说交给任务层时谁来选：规格里的 recovery（policy = 队列的固定规矩，默认；model = 规划器，和 rt ask --recovery model 同一条路）。
- 每条记录带 conditions（实际用的规划器及配置、恢复方式、验证、次数、验证器和定位器的版本，加出处）和 condition_id。
  记录的身份是（试验编号，condition_id）：同一份规格名下不同条件的记录，进度和汇总都分开算，不合并。
- 每一件：队列里的同一套（queue.run：同一个执行器、同一道安全门、同一个验证器），验证打开，按指令的顺序做、不挪到队尾。
- 最后复查：把指令里的每一件再过一遍，起点区里找不到 = 已经搬走，找得到就再做一次。只复查一轮。
- 人只在机械臂停着的时候动手：验证之前打标（先打标、后验证，标的时候看不到验证器的结论）、验证之后把垫子上的东西拿走、做规格里写的那一种干扰。
- 预算：机器时间（不算等人的时间）和技能调用次数，到了就在下一件开始之前停下，记成 budget_exhausted。

判定（summarize）只用记录里的事实：人打的标、人最后说起点区还剩什么、系统自己每一件的结果。它和分析脚本用的是同一个函数。
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import config, library, procs, queue, register, tasklayer, verify
from .runlog import RunLog, tree_hash

SPEC_VERSION = 2            # 2（2026-12-18）：规格带规划器和恢复方式（planner、recovery）；不再写第 1 版那四个没人读的字段（LEGACY_KNOBS）
SPEC_VERSIONS = (1, 2)      # 第 1 版照旧能读、照旧跑（evals/ 里冻结的那几份）：planner 照用，没有 recovery = 固定规矩
RECORD_VERSION = 2          # 2（2026-12-18）：记录带 conditions 和 condition_id；没有的是这之前写的，条件按 record_conditions 推
RECOVERIES = ("policy", "model")
# 试验里固定的做法，不是规格里的开关：代码里只有这一种，记进每条记录的 conditions。要让哪一项可调，先在 _body 里接上，再写进规格。
VERIFY = True               # 每一件放下以后都验证（打标的钩子就挂在验证那一步上）
KEEP_ORDER = True           # 按指令的顺序做，没找到的不挪到队尾
SWEEP_ROUNDS = 1            # 最后复查一轮（_body 里就是一个 if；这个数只是照实记）
LEGACY_KNOBS = ("verify", "keep_order", "attempts_per_item", "sweep_rounds")     # 第 1 版规格里写着、没有人读的四个字段
GENERATOR = "trial-spec-v1"
D_TYPES = ("D0", "D1", "D2", "D3", "D4")
D_SUMMARY = {
    "D0": "不干扰",
    "D1": "轮到它之前把它换一种摆法（立着的放倒 / 躺着的扶起来）",
    "D2": "定位到它之后、去抓之前把它挪走（机械臂按旧位置去抓）",
    "D3": "它放好、被拿走以后，又被放回起点区",
    "D4": "它放下以后、验证拍照之前，从垫子上拿走",
}
POSE_ZH = {"upright": "立着", "lying": "躺着"}
LABELS = {"1": "on_slot", "2": "on_pad_off", "3": "not_on_pad"}
LABEL_TEXT = "1 = 在垫子上，位置看着对；2 = 在垫子上，但明显偏了或者倒了；3 = 不在垫子上"
DEFAULT_BUDGET = {"machine_s": 600, "skill_calls": 80}     # Claude 定的：四件各做一遍约 3 分钟（真机 12-10 03:58，170.5 秒），留出每件重来和最后复查
PAD_RECHECKS = 1            # 相机看垫子上还有东西时再请人看一次；之后不管看到什么都往下走，照实记（人说了算，相机只是提醒）


# ---------- 规格 ----------

def _fresh(d: Path, stem: str) -> Path:
    """d 里一个还没有的文件名：同一秒里的第二条记录不盖掉第一条（后面加 _2、_3，按名字排仍在它后面）。"""
    n = 1
    while (d / (stem + ("" if n == 1 else f"_{n}") + ".json")).exists():
        n += 1
    return d / (stem + ("" if n == 1 else f"_{n}") + ".json")


def _name(oid: str) -> str:
    return (library.obj(oid).get("names") or [oid])[0]


def instruction_for(order: list[str]) -> str:
    """指令的句子：物体用物体库里的第一个叫法，顺序就是句子里出现的先后。"""
    names = [_name(o) for o in order]
    if len(names) == 1:
        return f"把{names[0]}放到垫子上"
    words = ["先放"] + ["再放" if i % 2 == 0 else "然后放" for i in range(len(names) - 2)] + ["最后放"]
    return "，".join(w + n for w, n in zip(words, names))


def make_spec(spec_id: str, seed: int, objects: list[str], cells: list[str], types: list[str], pose_object: str | None = None,
              poses: tuple = ("upright", "lying"), budget: dict | None = None, task: str = "T1", runner: dict | None = None,
              planner: str = "keyword", recovery: str = "policy") -> dict:
    """由种子生成全部试验的规格：每次的指令顺序、每件物体放在哪一格、会换摆法的那件怎么摆、哪一种干扰落在哪一件上。

    types：每次试验的干扰类型（例如每种 2 次），顺序由种子打乱。同一个种子、同样的参数，生成的规格逐字相同。
    约束（不满足就重抽顺序）：D1 的物体（pose_object）不能排第一——它要在前一件做完以后才被动；D2 的物体不能排第一——挪去的格子是第一件空出来的那格；
    D3 的物体不能排最后——它在后面一件做完时被放回来。
    planner / recovery：这一组用哪个规划器、一件失败时谁来选怎么办（policy = 固定规矩，model = 规划器）。它们不进随机数：
    同一个种子、换一个规划器，试验卡逐字相同，两组比的是同样的摆法。外部运行器（A 组）不走任务层，规格里没有这两项。
    """
    if runner and (planner, recovery) != ("keyword", "policy"):
        raise ValueError("外部运行器不走任务层，planner / recovery 对它不起作用，不能一起给")
    bad = arm_problems(planner, recovery)
    if bad:
        raise ValueError("；".join(bad))
    if len(cells) < len(objects):
        raise ValueError(f"格子（{len(cells)}）比物体（{len(objects)}）少")
    bad = [t for t in types if t not in D_TYPES]
    if bad:
        raise ValueError(f"不认识的干扰类型 {bad}")
    if "D1" in types and pose_object not in objects:
        raise ValueError("D1 要给一件会换摆法的物体（pose_object）")
    if len(objects) < 2 and any(t in ("D1", "D2", "D3") for t in types):
        raise ValueError("D1 / D2 / D3 至少要两件物体")
    rng = random.Random(seed)
    types = list(types)
    rng.shuffle(types)
    trials = []
    for n, dt in enumerate(types, 1):
        while True:
            order = list(objects)
            rng.shuffle(order)
            if dt == "D1" and order[0] == pose_object:
                continue
            break
        start = dict(zip(sorted(objects), rng.sample(sorted(cells), len(objects))))
        pose = {pose_object: rng.choice(list(poses))} if pose_object else {}
        d: dict = {"type": dt}
        if dt == "D1":
            d.update(object=pose_object, hook="after_item", pos=order.index(pose_object), to_pose=next(p for p in poses if p != pose[pose_object]))
        elif dt == "D2":
            obj = rng.choice(order[1:])
            d.update(object=obj, hook="after_locate", pos=order.index(obj) + 1, to_cell=start[order[0]])
        elif dt == "D3":
            obj = rng.choice(order[:-1])
            d.update(object=obj, hook="after_item", pos=order.index(obj) + 2, to_cell=start[obj])
        elif dt == "D4":
            obj = rng.choice(order)
            d.update(object=obj, hook="before_verify", pos=order.index(obj) + 1)
        trials.append(dict(id=f"t{n:02d}", order=order, instruction=instruction_for(order), start=start, poses=pose, disturbance=d,
                           expect={o: ("reported_not_placed" if dt == "D4" and o == d["object"] else "placed") for o in sorted(objects)}))
    return dict(spec_version=SPEC_VERSION, id=spec_id, task=task, generator=GENERATOR, seed=seed, scene="desk_v1",
                objects=sorted(objects), cells=sorted(cells), pose_object=pose_object, poses=list(poses), types=sorted(types),
                **({} if runner else dict(planner=planner, recovery=recovery)),
                budget=dict(budget or DEFAULT_BUDGET), trials=trials, **({"runner": runner} if runner else {}))


def spec_arm(spec: dict) -> tuple[str, str]:
    """规格要的规划器和恢复方式。第 1 版规格没有 recovery：那时试验里只有固定规矩。"""
    return spec.get("planner", "keyword"), spec.get("recovery", "policy")


def arm_problems(planner: str, recovery: str) -> list[str]:
    errs = []
    if planner not in tasklayer.PLANNERS:
        errs.append(f"没有规划器 {planner!r}，可选 {sorted(tasklayer.PLANNERS)}")
    if recovery not in RECOVERIES:
        errs.append(f"recovery 只能是 {' / '.join(RECOVERIES)}，不是 {recovery!r}")
    elif recovery == "model" and planner == "keyword":
        # keyword 的"恢复"就是那条固定规矩：写成 model，记录里多出一组名字不同、做法一样的条件
        errs.append("recovery=model 要配一个模型规划器；keyword 规划器选恢复办法用的就是固定规矩，和 policy 没有区别")
    return errs


def fixed_knobs() -> dict:
    return dict(verify=VERIFY, keep_order=KEEP_ORDER, attempts_per_item=queue.MAX_ATTEMPTS, sweep_rounds=SWEEP_ROUNDS)


def knob_problems(spec: dict) -> list[str]:
    """规格里写着、代码里没接上的开关（第 1 版的四个字段，或者手加的）：值和代码实际做的不一样就不能跑——
    不然规格说"不验证"，试验照样验证，记录还挂在这份规格名下。只在跑之前查；读规格做汇总不查（旧数据永远要读得出来）。"""
    real = fixed_knobs()
    return [f"规格里 {k} = {spec[k]!r}，但试验里这一项是固定的 {real[k]!r}（这个字段没有接上，改它不起作用）" for k in LEGACY_KNOBS
            if k in spec and spec[k] != real[k]]


def check_spec(spec: dict) -> list[str]:
    errs = []
    if spec.get("spec_version") not in SPEC_VERSIONS:
        errs.append(f"spec_version 是 {spec.get('spec_version')}，这里认 {' / '.join(str(v) for v in SPEC_VERSIONS)}")
    if not spec.get("runner"):
        errs += arm_problems(*spec_arm(spec))
    elif spec.get("spec_version") != 1 and ("planner" in spec or "recovery" in spec):
        errs.append("外部运行器的规格不该有 planner / recovery（它不走任务层，这两项不起作用）")
    ids = [t["id"] for t in spec.get("trials", [])]
    if len(set(ids)) != len(ids):
        errs.append("试验编号有重复")
    for t in spec.get("trials", []):
        if sorted(t["order"]) != sorted(spec["objects"]) or sorted(t["start"]) != sorted(spec["objects"]):
            errs.append(f"{t['id']}：顺序或起点里的物体和规格的物体清单不一样")
        if len(set(t["start"].values())) != len(t["start"]) or not set(t["start"].values()) <= set(spec["cells"]):
            errs.append(f"{t['id']}：起点的格子重复了，或者不在格子清单里")
        if t["disturbance"]["type"] not in D_TYPES:
            errs.append(f"{t['id']}：不认识的干扰 {t['disturbance']['type']}")
    for o in spec.get("objects", []):
        try:
            library.obj(o)
        except library.Missing:
            errs.append(f"物体库里没有 {o}")
    run = spec.get("runner")
    if run is not None:
        if run.get("kind") != "external" or not run.get("command") or not run.get("cwd"):
            errs.append("runner 只认 external，要有 command（一个列表）和 cwd")
        if len(spec.get("objects", [])) != 1 or any(t["disturbance"]["type"] != "D0" for t in spec.get("trials", [])):
            errs.append("外部运行器只做单件、不干扰的试验（T0）：它没有每件之间的停顿，到点提示做干扰做不了")
        if not 10 <= float(run.get("timeout_s", 0)) <= 900:
            errs.append("runner.timeout_s 要在 10–900 秒之间")
    return errs


def load_spec(path: str | Path) -> dict:
    spec = json.loads(Path(path).read_text())
    errs = check_spec(spec)
    if errs:
        raise SystemExit("规格没通过检查：\n  " + "\n  ".join(errs))
    return spec


def trial_row(spec: dict, tid: str) -> dict:
    row = next((t for t in spec["trials"] if t["id"] == tid), None)
    if row is None:
        raise SystemExit(f"规格 {spec['id']} 里没有试验 {tid}（有 {', '.join(t['id'] for t in spec['trials'])}）")
    return row


def disturbance_text(row: dict) -> str | None:
    """到点时念给人听的那句话。"""
    d = row["disturbance"]
    if d["type"] == "D0":
        return None
    n = _name(d["object"])
    if d["type"] == "D1":
        return f"把{n}{'放倒，让它躺着' if d['to_pose'] == 'lying' else '扶起来，让它立着'}，留在它那一格里"
    if d["type"] == "D2":
        return f"把{n}挪到 {d['to_cell']} 格；那一格还有东西的话，挪到离原处至少一个拳头远的空处"
    if d["type"] == "D3":
        return f"把刚才拿走的{n}放回起点区的 {d['to_cell']} 格"
    return f"把垫子上的{n}拿走，放到画面外面"


def card(spec: dict, row: dict) -> str:
    """试验卡：开跑之前给人看的。"""
    d = row["disturbance"]
    when = {"after_item": lambda: f"第 {d['pos']} 件做完、拿走垫子上的东西时", "after_locate": lambda: f"第 {d['pos']} 件定位之后、去抓之前（机械臂停在停放位）",
            "before_verify": lambda: f"第 {d['pos']} 件放下以后、验证拍照之前（机械臂停着）"}
    lines = [f"试验 {row['id']}（规格 {spec['id']}，种子 {spec['seed']}）", f"  指令：{row['instruction']}", "  起点："]
    lines += [f"    {row['start'][o]} 格  {_name(o)}" + (f"（{POSE_ZH.get(row['poses'][o], row['poses'][o])}）" if o in row["poses"] else "")
              for o in sorted(row["start"], key=lambda o: row["start"][o])]
    lines.append(f"  干扰 {d['type']}：{D_SUMMARY[d['type']]}" + ("" if d["type"] == "D0" else f"\n    什么时候：{when[d['hook']]()}\n    做什么：{disturbance_text(row)}"))
    return "\n".join(lines)


# ---------- 摆得对不对（定格子用，不算试验的一部分）----------

SOURCE_REGION = "start"


def look(spec: dict, row: dict | None, be, scene: dict) -> dict:
    """不动机械臂：按规格里的物体一件一件在起点区找一遍，报每件找没找到、中心在哪、够不够得着、认成什么摆法。

    用在试验开始之前定格子的位置（格子摆满时每件都单独认得出、都在手教覆盖范围里）。给了试验编号就对照试验卡（哪件该在哪格、瓶子该怎么摆）。
    **算数的试验里，摆好以后不用它先看一遍**：那等于把认不出的情况提前筛掉了。每次看都记一条（looks/），汇总时列出来。
    """
    view = scene["regions"][SOURCE_REGION]["view_pose"]
    arm = be.arm_state()
    if not arm.get("ok") or arm.get("pose") != view:
        return dict(ok=False, error="arm_unreadable" if not arm.get("ok") else "view_blocked", arm_pose=arm.get("pose"),
                    hint=f"机械臂要先在 {view}（起点区的拍照姿态）。这条命令不动机械臂")
    rows = []
    for oid in spec["objects"]:
        ob = be.observe(SOURCE_REGION, [oid])
        det = ob.detections[0] if ob.ok and ob.detections else None
        want = ((row or {}).get("poses") or {}).get(oid)
        got = det.extra.get("pose") if det else None
        rows.append(dict(object=oid, name=_name(oid), cell=row["start"][oid] if row else None, found=det is not None,
                         why_not=None if det else (ob.error or (ob.detail or {}).get("reason") or "not_found"),
                         center=[round(det.pose_px["x"], 1), round(det.pose_px["y"], 1)] if det else None, yaw=round(det.pose_px["yaw"], 1) if det else None,
                         reachable=det.reachable if det else None, pose=got, pose_expected=want,
                         pose_ok=None if want is None or det is None or got is None else got == want, image=ob.image,
                         camera=(ob.camera or {}).get("status")))
    good = all(r["found"] and r["reachable"] and r["pose_ok"] is not False for r in rows)
    out = dict(ok=True, all_good=good, spec=spec["id"], trial=row["id"] if row else None, t=datetime.now().isoformat(timespec="seconds"),
               backend=getattr(be, "name", None), objects=rows)
    d = record_dir(spec["id"]) / "looks"
    d.mkdir(parents=True, exist_ok=True)
    f = _fresh(d, f"look_{datetime.now():%Y%m%d_%H%M%S}")
    _write_json(f, out)
    return dict(out, file=str(f))


# ---------- 代码版本 ----------

CODE_PATHS = ("src", "libraries", "machine.yaml", "pyproject.toml")


def git_state() -> dict:
    """这次试验跑的是哪个提交、代码和库有没有没提交的改动。读不到 git 就照实说读不到。"""
    def git(*args) -> str | None:
        try:
            r = subprocess.run(["git", "-C", str(config.REPO), *args], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return r.stdout if r.returncode == 0 else None

    head, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--", *CODE_PATHS)
    return dict(head=head.strip() if head else None, dirty=None if status is None else [ln[3:] for ln in status.splitlines() if ln.strip()])


# ---------- 条件（这次试验是在什么设置下跑的）----------

# 哪几项算"实验的一组"（condition_id 只由它们算）。别的（速度、库和 machine.yaml 的哈希、模型看到的清单、种子）是出处：记下来，
# 汇总时不一样会提醒，但不拆组。以后加新的实验开关（记忆、主动感知……）：**用了才**往 conditions 里加键，并把键名加到这里——
# 没有那个键的旧记录，condition_id 不变。
ARM_KEYS = ("runner", "planner", "recovery", "verify", "keep_order", "attempts_per_item", "sweep_rounds", "verifier_version", "locator_version")
PLANNER_PROVENANCE = ("sdk",)       # 规划器配置里只算出处的：SDK 包的版本（ready() 之前还不知道）
# 这之前写的记录（没有 conditions）当时的固定做法：恢复只有固定规矩，验证开着，按指令顺序，一件最多 2 次，复查一轮
LEGACY = dict(recovery="policy", verify=True, keep_order=True, attempts_per_item=2, sweep_rounds=1)


def planner_settings(planner) -> dict:
    """规划器实际的配置，建它的时候从环境变量读到的（模型 id、effort、思考开关）也在里面。发提示的规划器再带上提示模板的哈希。"""
    if hasattr(planner, "settings"):
        s = dict(planner.settings())
    else:
        s = {k: getattr(planner, k) for k in ("model", "effort", "max_tokens") if getattr(planner, k, None) is not None}
    if planner.name == "keyword":
        s.setdefault("model", tasklayer.KEYWORD_VERSION)
    if hasattr(planner, "plan_prompt"):
        s["prompt_template"] = tasklayer.prompt_template_sha()
    return dict(name=planner.name, **s)


def conditions(spec: dict, planner=None, recovery: str | None = None) -> dict:
    """这次试验**实际用的**条件，记进试验记录。外部运行器（A 组）不走任务层、队列和验证器，只有 runner 一项加出处
    （它冻结的代码的哈希在记录的 runner 里，改没改由汇总的 frozen_code 查）。"""
    # machine.yaml 的哈希和每次运行的 run.yaml 里记的是同一个算法（runlog.RunLog.create）
    prov = dict(machine_hash=hashlib.sha256((config.REPO / "machine.yaml").read_bytes()).hexdigest()[:12], seed=spec["seed"])
    if spec.get("runner"):
        return dict(runner="external", **prov)
    return dict(planner=planner_settings(planner), recovery=recovery, **fixed_knobs(),
                verifier_version=verify.VERSION, locator_version=register.VERSION, speed_k=queue.speed_k(),
                libraries_hash=tree_hash(config.lib_dir()), catalog_hash=tasklayer.catalog_hash(tasklayer.catalog()), **prov)


def planned_conditions(spec: dict) -> dict:
    """这份规格现在跑的话是什么条件（建规划器只读环境变量，不读钥匙、不联网）。rt trial status 用它定"现在这一组"。"""
    if spec.get("runner"):
        return conditions(spec)
    name, recovery = spec_arm(spec)
    return conditions(spec, tasklayer.get_planner(name), recovery)


def condition_id(cond: dict) -> str:
    """实验的一组的记号：ARM_KEYS 那几项按固定写法排成 JSON 再取哈希。记录的身份是（试验编号，condition_id）。"""
    arm = {k: cond[k] for k in ARM_KEYS if k in cond}
    if isinstance(arm.get("planner"), dict):
        arm["planner"] = {k: v for k, v in arm["planner"].items() if k not in PLANNER_PROVENANCE}
    return hashlib.sha256(json.dumps(arm, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:10]


def record_conditions(rec: dict) -> dict:
    """一条记录的条件。有 conditions 的照用。这之前写的记录没有：规划器看它自己记的（plan.planner / plan.model），别的按当时的固定做法
    （LEGACY），标 legacy。验证器和定位器的版本当时没记，这里不猜——所以旧记录和现在同样设置跑出来的不是同一组。"""
    if isinstance(rec.get("conditions"), dict):
        return rec["conditions"]
    if rec.get("runner"):
        return dict(runner="external", legacy=True)
    plan = rec.get("plan") or {}
    return dict(planner=dict(name=plan.get("planner") or "keyword", model=plan.get("model") or tasklayer.KEYWORD_VERSION), **LEGACY, legacy=True)


def record_condition_id(rec: dict) -> str:
    return condition_id(record_conditions(rec))


def condition_brief(cond: dict) -> dict:
    """给人看、给汇总的行用的几项。"""
    p = cond.get("planner") or {}
    return dict(condition_id=condition_id(cond), planner="external" if cond.get("runner") else p.get("name"), model=p.get("model"),
                recovery=cond.get("recovery"), legacy=bool(cond.get("legacy")))


def condition_text(cond: dict) -> str:
    b, p = condition_brief(cond), cond.get("planner") or {}
    more = "".join(f"，{k} {p[k]}" for k in ("effort", "thinking") if p.get(k) is not None)
    what = "外部脚本（不走任务层）" if cond.get("runner") else f"规划器 {b['planner']}（{b['model']}{more}），恢复 {b['recovery']}"
    return f"条件 {b['condition_id']}：{what}" + ("；旧记录，没有记条件，按当时的固定做法推的" if b["legacy"] else "")


def arms(recs: list[dict]) -> list[dict]:
    """这些记录分属哪几组条件，按第一次出现的先后。只看开始了的记录（没确认、排不出计划的不算试验，不为它单列一组）。"""
    out: dict = {}
    for r in recs:
        if not r.get("started_run"):
            continue
        b = condition_brief(record_conditions(r))
        out.setdefault(b["condition_id"], dict(b, records=0))["records"] += 1
    return list(out.values())


def cost_note(planner, recovery: str) -> str | None:
    """用了花钱的规划器（或者让它选恢复办法）时，开始之前要让人看到的那句话；不花钱的是 None。"""
    if not getattr(planner, "paid", False):
        return None
    p = planner_settings(planner)
    return (f"这次试验用 {p['name']} 规划器（{p.get('model')}）：要联网、花钱。规划调用 1 次；"
            + (f"恢复方式是 model：每次失败停下等决定时再调用 1 次（一件最多试 {queue.MAX_ATTEMPTS} 次，复查那一遍也算）"
               if recovery == "model" else "恢复按固定规矩，不再调用模型"))


# ---------- 人 ----------

class Human:
    """终端前的人。每一次问都打印出来、（有语音就）念出来，等一行输入；什么时候问的、等了多久、答了什么都记下来（等人的时间不算机器时间）。

    reader(kind, text, info) → 一行输入。真机上就是 input()；测试里换成按 kind 动模拟桌面的函数。
    """

    SETTLE_S = 0.25         # 问题打出来之前先等这么久、再把终端里已经敲进去的键丢掉（连按两下回车的第二下落在这里面）

    def __init__(self, reader=None, say=None) -> None:
        self.reader, self.say, self.log = reader or self._stdin, say, []
        self.tty = reader is None

    @staticmethod
    def _stdin(kind: str, text: str, info: dict) -> str:
        if not sys.stdin.isatty():
            raise SystemExit("试验要有人在终端里（没有终端可问）")
        while True:
            try:
                return input("  > ")
            except EOFError:
                # 终端上的 Ctrl-D：不是回答。不接的话它一路抛出去，这次试验记成"出错"、算一次失败（第三轮审查在终端上复现过）
                if not sys.stdin.isatty():
                    raise SystemExit("试验要有人在终端里（终端没了）") from None
                print("\n  （Ctrl-D 不算回答，请再答一次；要中止这次试验按 Ctrl-C）", file=sys.stderr, flush=True)

    def _drain(self) -> None:
        """问题还没打出来的时候敲的键不算这一问的回答（审查指出：多按的一下回车会留在终端里，悄悄答掉下一问——
        干扰那一问答成"做完了"、机械臂跟着就动，结尾那几问答成"没有"）。只在真的终端上做；测试里的 reader 是函数，没有这回事。"""
        if not self.tty:
            return
        try:
            import termios

            time.sleep(self.SETTLE_S)
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        except Exception:       # noqa: BLE001  不是终端、没有 termios：照旧
            pass

    def ask(self, kind: str, text: str, choices: tuple | None = None, speak: str | None = None, **info) -> str:
        # 先记时间再等：问之前等的那 0.25 秒算等人的时间，不算机器时间（第三轮审查：原来它算在机器时间里，而且只有 B 组的试验里有这些提问）
        t0, wall = time.monotonic(), datetime.now().isoformat(timespec="seconds")
        self._drain()
        print(text, file=sys.stderr, flush=True)
        if self.say and speak is not False:
            self.say(speak or text)
        got = None
        try:
            while True:
                got = self.reader(kind, text, info).strip()
                if choices is None or got in choices:
                    break
                got = None
                print(f"  只能答 {' / '.join(repr(c) for c in choices)}", file=sys.stderr, flush=True)
        finally:
            # 没答完就被打断（Ctrl-C）的那一问也记下来：等在这一问上的时间是等人的时间，不记的话它算进了机器时间（第四轮审查）
            self.log.append(dict(kind=kind, t=wall, t_mono=round(t0, 3), seconds=round(time.monotonic() - t0, 2), answer=got,
                                 **({"interrupted": True} if got is None else {}), **info))
        return got

    def overhead(self, kind: str, t0: float, **info) -> None:
        """评测自己加的、不是系统干活的时间（两件之间相机看一眼垫子清没清）：和等人的时间一样从机器时间里扣掉。
        A 组的机器时间是脚本自己的墙钟时间，里面没有这些步骤；不扣的话两组的机器时间比起来对 B 组不利（第四轮审查）。"""
        self.log.append(dict(kind=kind, t=datetime.now().isoformat(timespec="seconds"), t_mono=round(t0, 3), seconds=round(time.monotonic() - t0, 2),
                             answer=None, overhead=True, **info))

    def seconds_since(self, t_mono: float) -> float:
        return round(sum(p["seconds"] for p in self.log if p["t_mono"] >= t_mono), 2)


NO_WORDS = ("n", "no", "none", "否", "不", "不用", "不要", "不作废", "没", "没有", "无", "0")
YN_HINT = "没有输入 n，有输入 y（都要敲字再回车，直接回车不算）"


def _reason(human: Human, kind: str, text: str) -> str:
    """结尾的"有没有……"分两步问：先只答有没有（n = 没有，y = 有），答了 y 再写一句是什么、再确认一次记下的那句话。

    两条规矩，都是审查逼出来的：
    - 不从一句话里猜是有还是没有："不要""没有。""没有插手"这类顺口的否定原来会被当成原因，一次正常的试验就这么作废了、或者算成有人插手，
      而正常结束的记录事后不能改。所以先只认 y / n，写完原因再念一遍让人确认。
    - 直接回车不算回答（第三轮审查）：问题打出来之前敲的键会被丢掉，人先敲了 y、等问题出来再按回车，程序读到的就是一个空行；
      空行要是等于"没有"，这次插手或作废就悄悄没了。所以 y 和 n 都要敲出来，别的一律再问。"""
    while True:
        got = human.ask(kind, text, speak=False).strip().lower()
        if got == "n":
            return ""
        if got == "y":
            break
        text = "  只答有没有：" + YN_HINT
    while True:
        why = human.ask(kind + "_why", "  写一句是什么（其实没有就输入 n）", speak=False).strip()
        if not why:
            continue
        if why.lower() in NO_WORDS:
            return ""
        if human.ask(kind + "_confirm", f"  记成：「{why}」。对的话输入 y；其实没有输入 n", choices=("y", "n"), speak=False) == "y":
            return why
        return ""


def _write_json(path: Path, obj: dict) -> None:
    """先写到旁边的临时文件再换名：直接往原文件上写，写到一半进程没了（掉电、关终端——留底就是为这种情况准备的）会留下半截 JSON，
    连开始时留的那条底也一起没了（第三轮审查复现过：进度命令当它没跑过，汇总脚本直接出错）。"""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


# ---------- 跑一次试验 ----------

class _Run:
    """一次试验里的状态：干扰做了没有、打过的标、每一件的结果。钩子都在机械臂停着的时候被叫到。"""

    def __init__(self, spec: dict, row: dict, human: Human, be, scene: dict) -> None:
        self.spec, self.row, self.human, self.be, self.scene = spec, row, human, be, scene
        self.d = dict(row["disturbance"], applied=None, t=None, note=None)
        self.stage = "main"
        self.labels: list[dict] = []
        self.items: list[dict] = []
        self.pending: dict | None = None
        self.t0 = time.monotonic()
        self.skill_calls = 0

    # -- 干扰 --
    def _due(self, hook: str, it: dict) -> bool:
        d = self.d
        if d["type"] == "D0" or d["applied"] is not None or self.stage != "main" or d["hook"] != hook:
            return False
        return it["pos"] == d["pos"] if hook == "after_item" else it["object"] == d["object"]

    def _disturb(self, extra: str = "") -> None:
        text = disturbance_text(self.row)
        # 做完和做不了都要敲字（d / n）：直接回车不算。原来回车 = 做完了，而问题打出来之前敲的键会被丢掉——人先敲了 n、等问题出来再按回车，
        # 就记成"干扰做了"；D4 上那正好让一件根本没到过垫子的物体算成"应该报没放好"（第三轮审查在终端上复现过）
        got = self.human.ask("disturb", f"【干扰 {self.d['type']}】{extra}{text}。做完输入 d；做不了（例如它不在该在的地方）输入 n（都要回车）",
                             choices=("d", "n"), speak=f"{extra}{text}", disturbance=self.d["type"], object=self.d["object"])
        self.d.update(applied=got == "d", t=datetime.now().isoformat(timespec="seconds"), note=None if got == "d" else "操作的人说做不了")
        print(f"  记下：干扰{'做了' if got == 'd' else '没做'}", file=sys.stderr, flush=True)

    # -- 钩子 --
    def on_step(self, it: dict, out: dict) -> None:
        res = out.get("result") or {}
        if out.get("event") == "step_ok" and res.get("skill") == "locate" and self._due("after_locate", it):
            self._disturb()
        if out.get("event") == "step_ok" and out.get("next") == "verify":
            if self._due("before_verify", it):
                self._disturb()
            got = self.human.ask("label", f"【打标】{it['name']}现在在哪？{LABEL_TEXT}", choices=tuple(LABELS), speak=f"{it['name']}现在在哪",
                                 object=it["object"])
            self.pending = dict(object=it["object"], stage=self.stage, label=LABELS[got], t=datetime.now().isoformat(timespec="seconds"))
        if "verify" in out:
            v = out["verify"]
            m = v.get("measured") or {}
            self.labels.append(dict(self.pending or dict(object=it["object"], stage=self.stage, label=None, t=None),
                                    verdict=v.get("verdict"), reason=v.get("reason"), attempt=out.get("attempt"),
                                    measured={k: m[k] for k in ("along_mm", "across_mm", "angle_deg", "point") if k in m} or None,
                                    evidence=v.get("evidence") or []))
            self.pending = None

    def after_item(self, it: dict, res: dict) -> None:
        for lab in self.labels:
            lab.setdefault("run_id", res.get("run_id"))
        evs = RunLog(config.runs_dir() / res["run_id"]).read_events() if res.get("run_id") else []
        skills = [e["payload"] for e in evs if e["kind"] == "skill_result"]
        self.skill_calls += len(skills)
        placed = any(s["skill"] == "place" and s["status"] == "succeeded" for s in skills)
        row = dict(res, stage=self.stage, place_done=placed, pad_check=None,
                   safety=dict(faults=sum(e["kind"] == "fault" for e in evs),
                               refusals=[e["payload"]["refusal"] for e in evs if e["kind"] == "gate" and not e["payload"]["passed"]]),
                   llm_calls=[e["payload"].get("call") for e in evs if e["kind"] == "llm_call" and (e["payload"].get("call") or {}).get("input_tokens") is not None])
        self.items.append(row)
        if res["phase"] == "needs_operator":
            return                      # 机械臂状态不明：不再请人伸手，队列会停下
        due = self._due("after_item", it)
        if placed:
            self.human.ask("clear_pad", f"【拿走】把垫子上的东西拿走（{it['name']}）。拿完按回车", speak="把垫子上的东西拿走", object=it["object"])
            row["pad_check"] = self._pad_clear(it)
        if due and self.d["type"] == "D3" and not any(i["object"] == self.d["object"] and i.get("place_done") for i in self.items):
            # D3 是"它放好、被拿走以后又被放回来"。它第一遍根本没放到垫子上（没找到、夹空）就没有东西可放回：不问，记成没做成。
            # 原来照问，人看它本来就在那一格、顺手答了"做完"，复查里把它放好就算成"干扰下恢复"（第三轮审查复现过）
            self.d.update(applied=False, t=datetime.now().isoformat(timespec="seconds"), note="它第一遍没放到垫子上，没有东西可放回")
            print(f"  干扰 D3 没做：{_name(self.d['object'])}第一遍没放到垫子上，没有东西可放回", file=sys.stderr, flush=True)
        elif due:
            self._disturb()

    def _pad_clear(self, it: dict) -> dict:
        """人说拿走了以后，相机再看一眼垫子（机械臂在不挡它的姿态时才看得了）。相机看着还有东西就再请人看一次；之后照实记，不拦。"""
        region = self.scene["slots"][it["slot"]]["region"]
        checks = []
        for n in range(PAD_RECHECKS + 1):
            t0 = time.monotonic()
            chk = verify.check_region_clear(region, self.be, self.scene)
            self.human.overhead("pad_check", t0, object=it["object"])
            checks.append({k: chk.get(k) for k in ("verdict", "reason", "measured", "evidence")})
            if chk["verdict"] != "occupied" or n == PAD_RECHECKS:
                break
            self.human.ask("clear_pad_again", "【再看一眼】相机看垫子上还有东西。拿走以后按回车；确实已经空了也按回车", speak="垫子上好像还有东西", object=it["object"])
        return dict(verdict=checks[-1]["verdict"], checks=checks)

    def may_start(self, it: dict) -> str | None:
        b = self.spec.get("budget") or DEFAULT_BUDGET
        if self.machine_s() >= b["machine_s"] or self.skill_calls >= b["skill_calls"]:
            return "budget_exhausted"
        return None

    def machine_s(self) -> float:
        return round(time.monotonic() - self.t0 - self.human.seconds_since(self.t0), 2)


def record_dir(spec_id: str) -> Path:
    return config.runs_dir() / "trials" / spec_id


def done_trials(spec: dict, backend: str | None = None) -> dict:
    """每个试验已经有的记录（文件名按时间排）。backend 给了就只要那个后端的：同一个规格在模拟后端上排练过的记录和真机的记录在同一个目录里，
    汇总只算真机的，进度和作废也要分开看。"""
    d = record_dir(spec["id"])

    def mine(p: Path) -> bool:
        if backend is None:
            return True
        try:
            return json.loads(p.read_text()).get("backend") == backend
        except (OSError, ValueError):
            return False

    return {t["id"]: sorted(p.name for p in d.glob(f"{t['id']}_*.json") if mine(p)) if d.exists() else [] for t in spec["trials"]}


_proc_stat, _proc_id, _proc_alive = procs.stat, procs.ident, procs.alive


def unreadable_records(spec: dict) -> list[str]:
    """读不出来的记录文件（半截的 JSON）。进度和汇总都把它们列出来，不悄悄跳过。"""
    d, bad = record_dir(spec["id"]), []
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            json.loads(p.read_text())
        except (OSError, ValueError):
            bad.append(p.name)
    # 写到一半留下的临时文件（进程死在"写完临时文件、还没换名"之间）：旁边那条记录还是旧的，新的内容在这里面，要人看
    return bad + (sorted(p.name for p in d.glob("*.json.tmp")) if d.exists() else [])


def record_mismatch(spec: dict, rec: dict, condition: str | None = None) -> str | None:
    """这条记录是不是这份规格的：种子一样、试验卡一样才算。汇总和进度用同一条规矩。
    condition 给了（一个 condition_id）就再看是不是那一组条件的：记录的身份是（试验编号，condition_id），
    同一份规格名下换了规划器、恢复方式、验证器或定位器版本跑的是另一组，不算"这个试验跑过了"，也不合在一起算。"""
    cards = {t["id"]: t for t in spec["trials"]}
    if rec.get("trial") not in cards:
        return "不是这份规格里的试验"
    if rec.get("spec_seed") != spec["seed"]:
        return "规格种子不一样"
    if rec.get("row") != cards[rec["trial"]]:
        return "试验卡和这份规格里的不一样（规格重新生成过？）"
    if condition is not None and record_condition_id(rec) != condition:
        return f"是另一组条件的记录（{record_condition_id(rec)}）"
    return None


def run_trial(spec: dict, tid: str, backend: str, make_ctx, human: Human, be, on_final=None, preflight=None, allow_dirty: bool = False) -> dict:
    """跑一次试验，返回并写下它的记录。be：一个后端实例，只用来在两件之间看垫子（不动机械臂）。"""
    row = trial_row(spec, tid)
    sc = library.scene(spec["scene"])
    code = git_state()
    if config.is_real(backend) and not allow_dirty and (code["head"] is None or code["dirty"] is None or code["dirty"]):
        raise SystemExit("真机试验要从干净的提交跑（代码和库不能有没提交的改动）：\n  "
                         + ("读不到 git 状态" if code["dirty"] is None or code["head"] is None else "\n  ".join(code["dirty"][:20])))
    bad = knob_problems(spec)
    if bad:
        raise SystemExit("这份规格不能跑：\n  " + "\n  ".join(bad))
    planner, recovery = None, None
    if not spec.get("runner"):
        name, recovery = spec_arm(spec)
        planner = tasklayer.get_planner(name)
        if hasattr(planner, "ready"):
            planner.ready()         # 缺包、缺凭据在任何提问、任何调用之前就停（不联网）；之后配置里才有 SDK 的版本
    cond = conditions(spec, planner, recovery)
    rec: dict = dict(record_version=RECORD_VERSION, spec=spec["id"], spec_seed=spec["seed"], trial=tid, task=spec.get("task"), row=row, backend=backend,
                     code=code, speed_k=queue.speed_k(), conditions=cond, condition_id=condition_id(cond),
                     started=datetime.now().isoformat(timespec="seconds"), started_run=False,
                     budget=dict(spec.get("budget") or DEFAULT_BUDGET))
    print(condition_text(cond), file=sys.stderr, flush=True)
    path = record_dir(spec["id"])
    path.mkdir(parents=True, exist_ok=True)
    path = _fresh(path, f"{tid}_{datetime.now():%Y%m%d_%H%M%S}")

    def finish(**kw) -> dict:
        rec.update(kw, ended=datetime.now().isoformat(timespec="seconds"), human=human.log)
        rec["summary"] = summarize(rec)
        _write_json(path, rec)
        return dict(rec, file=str(path))

    def started() -> None:
        """本人一确认开始就先写一条底（stopped = incomplete）。之后正常结束、被打断、出错都会把它盖掉；进程直接没了
        （关了终端、掉电、被杀）它就留着，算一次没成的试验——不然那一次什么都不留，重跑的那条就悄悄成了"第一条"。"""
        rec.update(started_run=True, t_instruction=datetime.now().isoformat(timespec="seconds"), proc=_proc_id(os.getpid()))
        stub = dict(rec, stopped="incomplete", closed=False, items=[], labels=[], disturbance=dict(row["disturbance"], applied=None, t=None, note=None),
                    seconds=dict(total=None, human=None, machine=None), incomplete="进程在试验中途没了，没走到写记录那一步；这是开始时留的底")
        stub["summary"] = summarize(stub)
        _write_json(path, stub)

    if spec.get("runner"):
        return _run_external(spec, row, backend, human, rec, finish, started)
    cost = cost_note(planner, recovery)
    # 花钱的规划器：规划这一步在摆物体之前就要调用，所以先问一次。不答 y 就一次调用都不发，这次不算试验
    if cost and human.ask("paid", f"【花钱】{cost}\n输入 y 继续；别的都不调用模型、这次不算试验", speak=False) != "y":
        return finish(stopped="not_confirmed")
    plan = tasklayer.plan(row["instruction"], planner)
    rec["plan"] = dict(planner=plan["planner"], model=plan["call"].get("model"), executable=plan["executable"], why=plan.get("why"),
                       recipes=(plan["out"] or {}).get("recipes"), file=plan.get("file"),
                       tokens={k: plan["call"].get(k) for k in ("input_tokens", "output_tokens") if plan["call"].get(k) is not None})
    if not plan["executable"]:
        return finish(stopped="plan_not_executable")
    items = queue.items_for_recipes(plan["out"]["recipes"])
    rec["order_planned"] = [it["object"] for it in items]
    bad = queue.blockers([dict(it, pos=i) for i, it in enumerate(items, 1)], backend)
    if bad:
        raise SystemExit("不能开始：\n  " + "\n  ".join(bad))
    human.ask("setup", card(spec, row) + "\n【摆物体】按上面的起点摆好，垫子清空。摆好按回车", speak=f"试验 {tid[1:].lstrip('0') or '0'}，按卡片摆好物体")
    if human.ask("start", f"【开始】指令：{row['instruction']}\n" + (f"{cost}\n" if cost else "") + "开始以后中间不再问能不能动。输入 y 开始",
                 speak="准备开始") != "y":
        return finish(stopped="not_confirmed")
    # 恢复方式是 model：一件失败、配方说交给任务层时由规划器选（和 rt ask --recovery model 同一个函数）；policy 不给 decider，队列按规矩选
    decider = tasklayer.recovery_decider(planner) if recovery == "model" else None
    st = _Run(spec, row, human, be, sc)
    started()
    try:
        return finish(**_body(spec, row, backend, make_ctx, human, st, items, plan, on_final, preflight, decider))
    except BaseException as e:
        # 开始以后不管怎么断的（打标时 Ctrl-C、代码出错）都留一条记录：它算一次没成的试验，不会悄悄消失。
        # 结尾那几个问题没问到（closed = False）；确实是设备故障的，事后用 rt trial void 标作废。
        total = round(time.monotonic() - st.t0, 2)
        waited = human.seconds_since(st.t0)
        out = finish(stopped="interrupted" if isinstance(e, KeyboardInterrupt) else "crashed", error=repr(e)[:400], closed=False,
                     items=st.items, labels=st.labels, disturbance=st.d, skill_calls=st.skill_calls,
                     seconds=dict(total=total, human=waited, machine=round(total - waited, 2)))
        if isinstance(e, KeyboardInterrupt):
            return out
        raise


def _body(spec: dict, row: dict, backend: str, make_ctx, human: Human, st: "_Run", items: list, plan: dict, on_final, preflight, decider=None) -> dict:
    """开始以后的部分：主流程、最后复查、结尾的三个问题。返回要写进记录的字段。"""
    rec: dict = {}
    hooks = dict(on_final=on_final, on_step=st.on_step, after_item=st.after_item, may_start=st.may_start, decider=decider)
    main = queue.run(None, backend, make_ctx, VERIFY, lambda q: True, items=[dict(it) for it in items], plan=plan, defer=not KEEP_ORDER,
                     preflight=preflight, **hooks)
    sweep = None
    if main.get("started") and main.get("stopped") is None:
        # 最后复查：把指令里的每一件再过一遍。找不到 = 已经搬走；找得到（被放回来了，或者前面没做成）就再做
        st.stage = "sweep"
        sweep = queue.run(None, backend, make_ctx, VERIFY, lambda q: True, items=[dict(it) for it in items], defer=not KEEP_ORDER,
                          abort_on=("not_found",), **hooks)
    total = round(time.monotonic() - st.t0, 2)
    waited = human.seconds_since(st.t0)
    stopped = (None if main.get("started") else main.get("reason")) or main.get("stopped") or (sweep or {}).get("stopped")
    rec.update(stopped=stopped, main={k: main.get(k) for k in ("started", "stopped", "reason", "error", "seconds", "counts", "summary_file")},
               sweep=sweep and {k: sweep.get(k) for k in ("stopped", "seconds", "counts", "summary_file")},
               items=st.items, labels=st.labels, disturbance=st.d,
               seconds=dict(total=total, human=waited, machine=round(total - waited, 2)), skill_calls=st.skill_calls)
    if stopped == "needs_operator" and any(it.get("phase") == "needs_operator" and it.get("reason") == "interrupted"
                                           for q in (main, sweep or {}) for it in q.get("items") or []):
        # 机械臂正在动的时候按的 Ctrl-C：技能自己接住、报"被取消"，队列因此按"要人处理"停下。它一样是被打断，不是正常结束
        # （第四轮审查：上一轮只管了在提问时按的那种，动着的时候按的还是照问结尾几问、记成正常结束）
        stopped = rec["stopped"] = "interrupted"
    if stopped == "interrupted":
        # 某一件做到一半按了 Ctrl-C：和打标、拿东西时按 Ctrl-C 一样，是"被打断"，不问结尾那几问（closed = False）。
        # 原来照问、记成正常结束：人正忙着处理刚停下的机械臂，作废那一问顺手答了没有，事后就再也标不了作废，和预先登记第 5 节写的不一样
        # （第三轮审查复现过）。被打断的那一件队列没来得及交给 after_item，这里补一行，免得它从记录里消失；它做了几步、有没有故障这里不知道
        for q in (main, sweep or {}):
            for it in q.get("items") or []:
                if it.get("phase") == "interrupted":
                    st.items.append(dict(it, stage="sweep" if q is sweep else "main", run_id=None, place_done=None, pad_check=None, partial=True,
                                         reason="interrupted", safety=dict(faults=0, refusals=[]), llm_calls=[]))
        return dict(rec, closed=False)
    rec["leftover"] = ask_leftover(human, spec["objects"])
    rec["interventions"] = _reason(human, "interventions", "【插手】有没有计划外的插手（扶了一下、挪了东西、按了急停）？" + YN_HINT)
    rec["void"] = _reason(human, "void", "【作废】这次要不要因为设备故障作废重跑（串口掉线、相机掉线这类，不是系统做错了）？不作废输入 n，作废输入 y（直接回车不算）")
    return dict(rec, closed=True)


def ask_leftover(human: Human, objects: list[str]) -> list[str]:
    """试验结束时起点区还剩哪几件。一件不剩要敲 0：直接回车不算（空行原来等于"一件不剩"，而它正是 D3 复查漏掉那一件时唯一能让试验不过的回答）。"""
    names = "，".join(f"{i} = {_name(o)}" for i, o in enumerate(objects, 1))
    text = f"【结束】起点区里现在还剩指令里的哪几件？输入编号，用空格隔开（{names}）；一件都不剩输入 0（直接回车不算）"
    while True:
        left = human.ask("leftover", text, speak="试验结束，起点区还剩哪几件").split()
        if left == ["0"]:
            left = []
        elif not left or not all(x.isdigit() and 1 <= int(x) <= len(objects) for x in left):
            text = f"  只认编号（{names}），一件都不剩输入 0"
            continue
        got = sorted({objects[int(x) - 1] for x in left})
        print("  记下：" + ("还剩 " + "、".join(_name(o) for o in got) if got else "一件不剩"), file=sys.stderr, flush=True)
        return got


# ---------- 外部运行器（A 组：一个冻结的脚本，只通过桥接碰机械臂）----------

EXT_GRACE_S = 5.0          # 超时或被打断：先发 SIGINT（启动器收到会停在当前读数），等这么久还不退就杀掉
EXT_TAIL_S = 1.0           # 脚本自己退出以后，它留在后台的进程先给这么久停稳（收到 SIGINT 的桥接命令停在当前读数、记日志），再杀
EXT_KILL_WAIT_S = 3.0      # SIGKILL 之后最多等这么久，等脚本那个会话里的进程都没了再往下问
CODE_SUFFIXES = (".sh", ".py")
CODE_SKIP_DIRS = (".venv", ".claude", ".git", "data", "__pycache__")


def _session_pids(sid: int) -> list[int]:
    """这个会话里还活着的进程。脚本是用新会话起的，它叫起来的东西换了进程组也还在这个会话里
    （coreutils 的 timeout 就会给自己另开一个进程组，按进程组发的信号到不了它和它下面的桥接、启动器）。"""
    return procs.in_session(sid)


def _stop_session(proc, grace: float) -> list[int]:
    """停掉脚本那个会话里的所有进程：先逐个发 SIGINT（启动器收到就停在当前读数），grace 秒里新冒出来的也照发；
    到点还在的 SIGKILL，等它们都没了才返回（之后人要伸手打标、拿东西）。返回最后还没走掉的进程号（正常是空的）。"""
    import signal

    def send(pid: int, sig) -> None:
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    told: set[int] = set()
    end = time.monotonic() + grace
    while True:
        proc.poll()
        pids = _session_pids(proc.pid)
        if not pids:
            return []
        if time.monotonic() >= end:
            break
        for pid in pids:
            if pid not in told:
                told.add(pid)
                send(pid, signal.SIGINT)
        time.sleep(0.05)
    end = time.monotonic() + EXT_KILL_WAIT_S
    while pids and time.monotonic() < end:
        for pid in pids:
            send(pid, signal.SIGKILL)
        time.sleep(0.05)
        proc.poll()
        pids = _session_pids(proc.pid)
    return pids


def _die_with_runner() -> None:
    """（在脚本那个子进程里、exec 之前跑）跑试验的进程没了，脚本最上面那个进程就收到 SIGTERM。接得住的信号由 _run_external 自己处理；
    这是接不住的那种（被 SIGKILL）的后手之一。它只到得了最上面那个进程：run_task.sh 只是个外壳、真正发命令的是它起的子进程时，
    子进程收不到、还活着（第三轮审查复现过）。所以另有一道不靠信号的：试验开始时在桥接那边登记这个进程（_take_lease），
    登记的进程没了，桥接拒绝所有开串口的命令（bridge.gate 的 runner_gone）。已经在走的那一条会走完。"""
    try:
        import ctypes
        import signal

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGTERM), 0, 0, 0)       # 1 = PR_SET_PDEATHSIG
    except Exception:       # noqa: BLE001
        pass


def _hold_bridge() -> Path | None:
    """脚本结束（或者被停下）以后、到这次试验的问题问完之前，放上桥接的停止文件：这段时间人要伸手打标、拿走垫子上的东西，
    不管还有什么进程漏在外面，经过桥接的命令一律不动。本人已经放了停止文件的话不碰它（返回 None）。"""
    from . import bridge

    f = bridge.stop_file()
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    except OSError:
        return None
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(dict(by="rt trial run", pid=os.getpid(), t=datetime.now().isoformat(timespec="seconds")), ensure_ascii=False))
    return f


def _release_bridge(f: Path | None) -> None:
    """只撤自己放的那一个（内容里记着这个进程）；本人放的、别的进程放的不动。"""
    if f is None:
        return
    try:
        if json.loads(f.read_text()).get("pid") == os.getpid():
            f.unlink()
    except (OSError, ValueError, AttributeError):
        pass


def _take_lease(spec: dict, row: dict) -> str | None:
    """在桥接那边登记"这次试验是这个进程在跑"（runs/bridge/trial.json），返回这次试验的记号；登记不上返回 None。
    两道，都不靠信号：
    - 这个进程没了（被 SIGKILL、内存耗尽）而登记还在：桥接拒绝所有开串口的命令（runner_gone）。
    - 记号放进脚本的环境变量（NXB_TRIAL），脚本起的所有进程都带着它，换了会话（setsid）、成了孤儿也带着。桥接只认"记号和现在的登记一样"的命令：
      试验结束登记撤了、本人 rt bridge clear 了、下一次试验登记了新的记号——上一次试验留下的进程带的是旧记号，一律被拒（trial_over）。
      第四轮审查复现过没有记号时的两种情况：运行器被杀以后按文档 clear、或者直接开下一次试验，残留的脚本又能动；
      脚本里脱离会话的后台循环在结尾几问问完、停止文件撤掉以后接着动。"""
    from . import bridge

    me = procs.ident(os.getpid())
    token = f"{spec['id']}/{row['id']}/{me['pid']}.{me['start']}.{time.time_ns()}"
    try:
        bridge.write_lease(dict(by="rt trial run", spec=spec["id"], trial=row["id"], proc=me, token=token,
                                t=datetime.now().isoformat(timespec="seconds")))
        return token
    except OSError:
        return None


def _drop_lease() -> None:
    from . import bridge

    bridge.drop_lease(os.getpid())


def _code_hash(cwd: Path, command: list) -> dict:
    """冻结的是"run_task.sh 和它用到的文件"（evals/t0_1212/prereg.md 4.1）：命令里点到的文件，加上目录里所有 .sh / .py
    （不进 .venv、.claude、data 这些）。每个文件的哈希都记下来（code_files：路径 → sha256，读不了的是 null），汇总时逐个文件对：
    第一次试验时就在的文件后来变了 = 冻结的代码改过；后来才冒出来的文件（脚本运行时自己写的 .py）单独列，不算改过。
    script_sha256 是命令里第一个代码文件的（./py main.py 取 main.py，不取 ./py 那个外壳）；code_sha256 是这一整批的。
    指向目录的符号链接不跟进去，记在 code_links 里：里面的代码这里看不到，汇总时会提醒。"""
    import hashlib

    named = [str(Path(str(w))) for w in command if (cwd / str(w)).is_file()]
    files, links = {}, []
    for base, dirs, names in os.walk(cwd):
        links += sorted(str((Path(base) / d).relative_to(cwd)) for d in dirs if (Path(base) / d).is_symlink() and d not in CODE_SKIP_DIRS)
        dirs[:] = sorted(d for d in dirs if d not in CODE_SKIP_DIRS)
        for n in sorted(names):
            p = Path(base) / n
            rel = str(p.relative_to(cwd))
            if p.suffix in CODE_SUFFIXES or rel in named:
                try:
                    files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
                except OSError:
                    files[rel] = None
    first = next((w for w in named if Path(w).suffix in CODE_SUFFIXES), named[0] if named else None)
    return dict(script=first, script_sha256=files.get(first) if first else None,
                code_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() if files else None,
                code_files=files, code_links=links)


def _bridge_events(t0: float, t1: float) -> list[dict]:
    """这段时间里桥接记下的命令（runs/bridge/commands.jsonl）。只读日志，不 import 桥接。"""
    p = config.runs_dir() / "bridge" / "commands.jsonl"
    rows = []
    for line in p.read_text().splitlines() if p.exists() else []:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if t0 <= r.get("t", 0) <= t1 and "cmd" in r:
            rows.append(r)
    return rows


def _bridge_unfinished(t0: float, t1: float) -> int:
    """这段时间里发出去了、却没有结果行的桥接命令（桥接进程被直接杀掉：agent 自己套的 subprocess 超时发的是 SIGKILL）。
    这些命令可能已经动了机械臂，commands / moves 里数不到，单独记一个数。"""
    p = config.runs_dir() / "bridge" / "commands.jsonl"
    issued, done = set(), set()
    for line in p.read_text().splitlines() if p.exists() else []:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("id") and t0 <= r.get("t", 0) <= t1:
            (issued if r.get("event") == "issued" else done).add(r["id"])
    return len(issued - done)


def _external_ready(spec: dict, backend: str) -> None:
    """摆物体之前先查：命令跑不跑得起来（哪个后端都查）；真机上评测时段要开着、剩下的时间够跑完这一次，停止文件不在。
    不然这一次一开始就注定不成，白白算成一次失败（开始了的第一条记录就算数，A 组脚本自己的错还不能作废）。"""
    import shutil

    run = spec["runner"]
    cwd, first = Path(run["cwd"]).expanduser(), str(run["command"][0])
    if "/" in first:
        f = (cwd / first).resolve()
        if not f.is_file():
            raise SystemExit(f"要跑的脚本不在：{f}")
        if not os.access(f, os.X_OK):
            raise SystemExit(f"{f} 没有执行权限（chmod +x），试验没有开始")
        with open(f, "rb") as fh:
            head = fh.read(4)
        if not (head.startswith(b"#!") or head == b"\x7fELF"):
            raise SystemExit(f"{f} 第一行不是 #!（例如 #!/usr/bin/env bash），直接执行会失败；试验没有开始")
    elif shutil.which(first) is None:
        raise SystemExit(f"找不到命令 {first!r}，试验没有开始")
    for w in (str(x) for x in run["command"][1:]):      # bash run_task.sh、./py main.py：后面点到的脚本也要在
        if not w.startswith("-") and ("/" in w or Path(w).suffix in CODE_SUFFIXES) and not (cwd / w).is_file():
            raise SystemExit(f"命令里的 {w!r} 不在 {cwd} 里，试验没有开始")
    if not config.is_real(backend):
        return
    from . import bridge

    man = cwd / "MANIFEST.json"
    if man.exists():
        made_for = json.loads(man.read_text()).get("repo")
        if made_for and Path(made_for).resolve() != config.REPO.resolve():
            # ./nxb 指向另一份检出：它看的评测时段、停止文件、串口锁和桥接日志都在那边的 runs/ 里，这边开的时段它看不到，这边也数不到它的命令
            raise SystemExit(f"{cwd} 的入口是给另一份检出建的（{made_for}），现在跑的是 {config.REPO}：从这里重建一次（scripts/setup_agent_a.py --dest … --force）")
    st, need = bridge.session_state(), float(spec["runner"]["timeout_s"]) + 60
    if not st["open"] or st["left_s"] < need:
        raise SystemExit(f"桥接的评测时段没开，或者剩下不到 {need:.0f} 秒：先 rt bridge open --minutes N（现在：{st}）")
    if bridge.stop_file().exists():
        raise SystemExit(f"停止文件还在（{bridge.stop_file()}）：先 rt bridge clear")
    lease = bridge.lease_state()
    if lease["held"] and lease["alive"]:
        raise SystemExit(f"另一次试验还在跑（{lease.get('trial')}，进程 {lease.get('pid')}）：等它结束")


def _run_external(spec: dict, row: dict, backend: str, human: Human, rec: dict, finish, started) -> dict:
    """跑规格里写的那条命令一次，代替任务层 + 队列。它说放没放好看它最后一行打印的 JSON（{"placed": true}）；人打的标在它结束之后问，
    问之前不把它的输出显示出来。成功不成功看人打的标（summarize 里 external 那一支），它自己的说法只用来算"说得对不对"。"""
    import signal

    run = spec["runner"]
    cwd = Path(run["cwd"]).expanduser()
    obj = row["order"][0]
    if not cwd.is_dir():
        raise SystemExit(f"runner.cwd 不存在：{cwd}")
    rec.update(plan=dict(planner="external", model=None, executable=True, recipes=None, tokens={}), order_planned=list(row["order"]),
               runner=dict(run, **_code_hash(cwd, run["command"])))
    _external_ready(spec, backend)
    human.ask("setup", card(spec, row) + "\n【摆物体】按上面的起点摆好，垫子清空，机械臂在停放位。摆好按回车", speak=f"试验 {row['id'][1:].lstrip('0') or '0'}，按卡片摆好物体")
    if human.ask("start", f"【开始】要跑的命令：{' '.join(run['command'])}（在 {cwd}）\n开始以后中间不再问能不能动。输入 y 开始", speak="准备开始") != "y":
        return finish(stopped="not_confirmed")
    # 摆物体、确认开始没有时间限制：评测时段可能就在这中间到点，停止文件也可能是这时候放的。开始之前再查一遍，查不过不留记录
    _external_ready(spec, backend)
    started()
    token = _take_lease(spec, row)
    leased = token is not None
    t0, w0 = time.monotonic(), time.time()
    stopped, claim, why, code = None, None, None, None
    log = record_dir(spec["id"]) / f"{row['id']}_{datetime.now():%Y%m%d_%H%M%S}.out.txt"
    held: list = []
    old: dict = {}

    def gone(signum, _frame):
        # 终端关了（SIGHUP）、被 kill（SIGTERM）、Ctrl-\（SIGQUIT）：脚本是另起的会话，收不到这些；不接的话跑试验的进程一死，
        # 脚本没人管、没有时间限制地接着发命令（审查复现过）。接住，和 Ctrl-C 走同一条路：停脚本、留记录
        raise KeyboardInterrupt(f"signal {signum}")

    for s in (signal.SIGHUP, signal.SIGTERM, signal.SIGQUIT):
        try:
            old[s] = signal.signal(s, gone)
        except (ValueError, OSError):       # 不在主线程里（测试）：照旧
            pass
    try:
        with open(log, "w") as f:
            from . import bridge as _bridge

            proc = subprocess.Popen(run["command"], cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                                    preexec_fn=_die_with_runner, env={**os.environ, **({_bridge.TRIAL_ENV: token} if token else {})})
            try:
                code = proc.wait(timeout=float(run["timeout_s"]))
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as e:
                stopped = "timeout" if isinstance(e, subprocess.TimeoutExpired) else "interrupted"
                held.append(_hold_bridge())             # 先放停止文件：正在走的那一条每个周期都看它，新的命令一律被拒绝
                _stop_session(proc, EXT_GRACE_S)        # 再停整个会话：脚本、它叫起来的桥接和启动器，换了进程组的也算
                code = proc.returncode
            finally:
                if not held:
                    held.append(_hold_bridge())
                # 脚本退了以后它留在后台的东西一并清掉。给一小段宽限：脚本退出时还有一条 ./nxb 在后台走的话，先发 SIGINT 让它停在当前读数、
                # 把这一条记进日志，而不是直接杀掉（第四轮审查复现过：直接杀的那条没有日志，命令数少算）。会话里没有东西时立刻返回，不等。
                # 脱离了这个会话的进程（setsid）这里看不到：它们带着这次试验的记号，登记一撤就被桥接拒绝（见 _take_lease）
                left = _stop_session(proc, EXT_TAIL_S)
                if left:
                    print(f"脚本留下的进程杀不掉：{left}。停止文件留着，先别伸手，看清机械臂停了再说", file=sys.stderr, flush=True)
                    held.clear()
        for line in reversed(log.read_text(errors="replace").splitlines()):
            try:
                last = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(last, dict) and "placed" in last:
                claim, why = last["placed"] is True, last.get("why")
                break
        took = round(time.monotonic() - t0, 2)
        ev = _bridge_events(w0, time.time())
        faults = sum(bool((e.get("result") or {}).get("fault")) for e in ev)
        refusals = [dict(reason=(e["result"] or {}).get("refused"), cmd=e["cmd"]) for e in ev if (e.get("result") or {}).get("refused")]
        if stopped is None and faults:
            stopped = "needs_operator"          # 出了运动故障：和 B 组一样算中途停下，要人处理
        # 它自己的说法单独记，不和"有没有中途停下"搅在一起（审查指出：原来出过故障或超时以后，它说放好了也被记成"它说没放好"，
        # 虚报完成和"说得对不对"恰恰在这些试验上算错）。成功不成功另看 not_stopped
        placed_claim = claim is True
        rec["claim"] = dict(placed=claim, why=why)
        got = human.ask("label", f"【打标】{_name(obj)}现在在哪？{LABEL_TEXT}", choices=tuple(LABELS), speak=f"{_name(obj)}现在在哪", object=obj)
        labels = [dict(object=obj, stage="main", label=LABELS[got], t=datetime.now().isoformat(timespec="seconds"), verdict="pass" if placed_claim else "fail",
                       reason=None if placed_claim else (why or ("no_claim" if claim is None else "claimed_not_placed")), attempt=1, measured=None, evidence=[str(log)],
                       run_id=None)]
        item = dict(name=_name(obj), object=obj, recipe=None, pos=1, phase="succeeded" if placed_claim else "aborted", reason=None if placed_claim else labels[0]["reason"],
                    attempts=1, seconds=took, verify="pass" if placed_claim else "fail", stage="main", place_done=None, pad_check=None,
                    safety=dict(faults=faults, refusals=refusals), llm_calls=[])
        human.ask("clear_pad", f"【拿走】把垫子上的东西拿走（{_name(obj)}）。拿完按回车", speak="把垫子上的东西拿走", object=obj)
        waited = human.seconds_since(t0)
        total = round(time.monotonic() - t0, 2)
        rec.update(stopped=stopped, items=[item], labels=labels, disturbance=dict(row["disturbance"], applied=None, t=None, note=None),
                   seconds=dict(total=total, human=waited, machine=took), skill_calls=len(ev), exit_code=code, output=str(log),
                   # moves：真的发出去走的（move / park，不算只问路线的 --dry-run 和被拒绝的）
                   bridge=dict(commands=len(ev), lease=leased, unfinished=_bridge_unfinished(w0, time.time()),
                               moves=sum(e["cmd"] in ("move", "park") and not e.get("dry_run") and not (e.get("result") or {}).get("refused") for e in ev)))
        rec["leftover"] = ask_leftover(human, [obj])
        rec["interventions"] = _reason(human, "interventions", "【插手】有没有计划外的插手（扶了一下、挪了东西、按了急停）？" + YN_HINT)
        rec["void"] = _reason(human, "void", "【作废】这次要不要因为设备故障作废重跑（串口掉线、相机掉线这类，不是系统做错了）？不作废输入 n，作废输入 y（直接回车不算）")
        return finish(closed=True)
    except BaseException as e:
        out = finish(stopped="interrupted" if isinstance(e, KeyboardInterrupt) else "crashed", error=repr(e)[:400], closed=False,
                     items=rec.get("items") or [], labels=rec.get("labels") or [], disturbance=dict(row["disturbance"], applied=None, t=None, note=None),
                     seconds=dict(total=round(time.monotonic() - t0, 2), human=human.seconds_since(t0), machine=None), output=str(log))
        if isinstance(e, KeyboardInterrupt):
            return out
        raise
    finally:
        for f in held:
            _release_bridge(f)
        _drop_lease()
        for s, h in old.items():
            try:
                signal.signal(s, h)
            except (ValueError, OSError):
                pass


def mark_void(spec: dict, tid: str, why: str, backend: str | None = None) -> dict:
    """事后把一条**没问到结尾问题**的记录（被打断、出错）标成作废。正常结束的记录当场已经问过，不能事后改。
    backend 给了就只在那个后端的记录里找（命令行默认真机 p2：排练时留在同一个目录里的模拟记录不该被标到）。"""
    trial_row(spec, tid)
    files = done_trials(spec, backend)[tid]
    if not files:
        raise SystemExit(f"{tid} 还没有记录" + (f"（后端 {backend}）" if backend else ""))
    # 被打断的那一次之后可能已经重跑过（或者又开了一次没确认）：要标的是被打断的那条，不是最后一条
    path, rec, voided = None, None, None
    for name in reversed(files):
        r = json.loads((record_dir(spec["id"]) / name).read_text())
        if r.get("started_run") and r.get("closed") is False and not r.get("void"):
            path, rec = record_dir(spec["id"]) / name, r
            break
        if r.get("started_run") and r.get("closed") is False and voided is None:
            voided = (name, r)
    if rec is not None and rec.get("stopped") == "incomplete" and _proc_alive(rec.get("proc")):
        # 开始时留的底，而且那次试验的进程还在：它结束时会把整条记录重写一遍，这里标的作废就没了（审查复现过）
        raise SystemExit(f"{path.name} 那次试验还在跑（进程 {rec['proc']['pid']}）：先在跑它的终端里 Ctrl-C 停下，再来标作废")
    if rec is None:
        last = json.loads((record_dir(spec["id"]) / files[-1]).read_text())
        if not last.get("started_run") and voided is None:
            raise SystemExit(f"{files[-1]} 没开始，本来就不算试验（{tid} 也没有别的被打断的记录）")
        if voided is not None and (last.get("closed") is False or not last.get("started_run")):
            raise SystemExit(f"{voided[0]} 已经标过作废了（原因：{voided[1].get('void')}）；{tid} 没有别的被打断、还没作废的记录")
        raise SystemExit(f"{files[-1]} 是正常结束的，作废不作废当场已经问过，事后不改（{tid} 没有被打断、还没作废的记录）")
    if not why.strip():
        raise SystemExit("要写作废的原因（什么设备故障）")
    rec.update(void=why.strip(), void_marked=dict(t=datetime.now().isoformat(timespec="seconds"), after_the_fact=True))
    rec["summary"] = summarize(rec)
    _write_json(path, rec)
    return dict(file=str(path), void=rec["void"], stopped=rec.get("stopped"), condition_id=record_condition_id(rec))


# ---------- 判定 ----------

STAGES = ("main", "sweep")


def object_reports(rec: dict) -> dict:
    """每件物体：系统说它怎么样了（system）、实际怎么样（truth）、规格期望什么（expect）。

    system：placed = 有一次运行验证通过，并且之后没有哪次运行又在起点区找到它却没放成；否则 not_placed。
    truth：placed = 最后一次验证之前人打的标是"在垫子上、位置对"，并且试验结束时它不在起点区；placed_off = 标的是"在垫子上但偏了"；否则 not_placed。

    同一件可能过两遍（第一遍、最后复查；D3 被放回来的那件就是）。上面两项只看最后的结局，第一遍出过的事会被后一遍盖掉，
    所以另外按遍记（stages）：这一遍系统说放好了没有、这一遍最后一次打的标是什么。
    false_pass：哪一遍系统说放好了、人标的却不是"位置对"（虚报完成）；false_fail：哪一遍人标的是"位置对"、系统却没认。
    report_correct 要最后的结局对得上，并且哪一遍都没有这两种。第三轮审查复现过：D3 那件第一遍验证通过、人标的是偏了，
    放回去、复查里放好，原来算严格成功、虚报 0 次。
    """
    out = {}
    applied = (rec.get("disturbance") or {}).get("applied") is True
    for o, wanted in rec["row"]["expect"].items():
        # D4 那件"应该报没放好"只在干扰真的做了（放下以后人把它从垫子上拿走了）的时候成立。干扰没做成——它没被找到、没夹起来、
        # 没放到垫子上——就和别的物体一样，要真的放好才算。审查在模拟后端上复现过：不这样的话，D4 那件从头到尾没动过，这次试验还算严格成功
        expect = "placed" if wanted == "reported_not_placed" and not applied else wanted
        system, where = "not_placed", None
        stages: dict = {}
        labs = [x for x in rec.get("labels") or [] if x["object"] == o and x.get("label")]
        swept = any(x.get("stage") == "sweep" for x in labs)
        for it in rec.get("items") or []:
            if it["object"] != o:
                continue
            if it["phase"] == "succeeded":
                system, where = "placed", it["stage"]
                stages.setdefault(it["stage"], {})["system"] = "placed"
            elif not (it["stage"] == "sweep" and it.get("reason") == "not_found" and (it.get("attempts") or 1) <= 1 and not swept):
                # 复查时一上来就找不到它 = 已经搬走，前面的结论不变；别的结局都是没放成。
                # "一上来就找不到"：只试了一次、这一遍里也没走到打标。复查里找到了它、夹空或者放偏了，第二次才找不到的，是没放成
                # （第四轮审查复现过：被放回来的那件复查时夹空、碰出了起点区，原来算"已经搬走"，这次试验严格成功、还算进干扰下恢复）
                system = "not_placed"
                stages.setdefault(it["stage"], {})["system"] = "not_placed"
        for x in labs:
            stages.setdefault(x.get("stage") or "main", {})["label"] = x["label"]       # 这一遍最后一次打的标
        last = labs[-1]["label"] if labs else None
        truth = "not_placed" if o in (rec.get("leftover") or []) or last in (None, "not_on_pad") else "placed" if last == "on_slot" else "placed_off"
        false_pass = [k for k in STAGES if (stages.get(k) or {}).get("system") == "placed" and stages[k].get("label") != "on_slot"]
        false_fail = [k for k in STAGES if (stages.get(k) or {}).get("label") == "on_slot" and stages[k].get("system") != "placed"]
        out[o] = dict(expect=expect, spec_expect=wanted, system=system, placed_in=where, truth=truth, last_label=last,
                      main_label=(stages.get("main") or {}).get("label"), stages=stages, false_pass=false_pass, false_fail=false_fail,
                      as_expected=(truth == "placed") if expect == "placed" else (truth != "placed" and system == "not_placed"),
                      report_correct=(system == "placed") == (truth == "placed") and not false_pass and not false_fail)
    return out


def summarize(rec: dict) -> dict:
    """一次试验的判定。strict（主指标）要同时满足：
    每件的结局和规格期望的一样；该放好的都是按指令顺序、在第一遍里放好的——看的是人在第一遍里打的标（"位置对"），不看验证器当时判没判过
    （验证器把放对的判成不过，算在"说法对不对"那一项里，不再同时算成"第一遍没放好"）；D3 被放回来的那件也要第一遍先放好，之后允许在复查里重放，
    别的物体不允许在复查里才放好；系统对每一件的说法和实际一致，哪一遍都一致；任务层排的顺序和指令一样；
    没有中途停下（要人处理、预算用完、被打断）；机器时间没超预算（预算在每一件开始之前查，最后一件可能做着做着超了）；没有计划外的插手；没有作废。
    """
    if not rec.get("started_run"):
        return dict(started=False, stopped=rec.get("stopped"), strict=False, void=False)
    reps = object_reports(rec)
    d, row = rec["disturbance"], rec["row"]
    sweep_ok = {d["object"]} if d["type"] == "D3" and d.get("applied") else set()
    in_main = all(r["main_label"] == "on_slot" and (r["placed_in"] != "sweep" or o in sweep_ok)
                  for o, r in reps.items() if r["expect"] == "placed" and r["truth"] == "placed")
    lab = [x for x in rec.get("labels") or [] if x.get("label")]
    checks = dict(outcomes=all(r["as_expected"] for r in reps.values()), first_pass=in_main,
                  reports=all(r["report_correct"] for r in reps.values()), order=rec.get("order_planned") == row["order"],
                  not_stopped=rec.get("stopped") is None, in_time=_in_time(rec), no_intervention=not rec.get("interventions"))
    external = bool(rec.get("runner"))
    if external:
        # A 组（外部脚本，evals/t0_1212/prereg.md 4.1）：成功 = 人打的标是放好了、没超时、没有故障停下、没有计划外插手。
        # 脚本自己说放没放好只记下来（self_report_correct），不决定成功：它没有验证器，说"不确定"不该算它没放好
        checks = {k: checks[k] for k in ("outcomes", "not_stopped", "in_time", "no_intervention")}
    void = bool(rec.get("void"))
    return dict(started=True, void=void, strict=all(checks.values()) and not void, stopped=rec.get("stopped"), checks=checks, objects=reps,
                external=external, self_report_correct=all(r["report_correct"] for r in reps.values()) if external else None,
                # 该放好的里面放好了几件（不该放好的那件——D4 真的被拿走的——不往里数；D4 没做成时那件照常要放好，往里数）
                placed=sum(r["truth"] == "placed" for r in reps.values() if r["expect"] == "placed"),
                expected_placed=sum(r["expect"] == "placed" for r in reps.values()),
                # 虚报完成：最后的结局是系统说放好了、实际没有，或者哪一遍里出过这种事（后一遍重放盖不掉）
                false_completions=sorted(o for o, r in reps.items() if (r["system"] == "placed" and r["truth"] != "placed") or r["false_pass"]),
                disturbance=dict(type=d["type"], applied=d.get("applied")),
                # 验证器和人工标注的对照：一次验证一行
                verify_vs_label=[dict(object=x["object"], label=x["label"], verdict=x["verdict"], reason=x["reason"]) for x in lab],
                seconds=rec.get("seconds"), skill_calls=rec.get("skill_calls"),
                faults=sum(it["safety"]["faults"] for it in rec.get("items") or []),
                refusals=[r for it in rec.get("items") or [] for r in it["safety"]["refusals"]],
                model_calls=sum(len(it["llm_calls"]) for it in rec.get("items") or []) + (1 if (rec.get("plan") or {}).get("tokens") else 0))


def _in_time(rec: dict) -> bool:
    used = (rec.get("seconds") or {}).get("machine")
    return used is not None and used <= (rec.get("budget") or DEFAULT_BUDGET)["machine_s"]


def mock_env(tid: str, scenario: str | None) -> None:
    """模拟后端上跑试验：每一件是一次运行，要共用一张桌子；每次试验用自己的那一张。"""
    os.environ.setdefault("RT_MOCK_SHARED", f"trial_{tid}_{time.monotonic_ns()}")
    if scenario:
        os.environ.setdefault("RT_MOCK_SCENARIO", scenario)
