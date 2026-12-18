"""抓法规则库：物体属性 + 当前情况 → 用哪种抓法；以及每条规则的真机证据。

规则是数据（libraries/strategies/rules.yaml，随库版本走）；证据是每次抓取一条记录（records/grasps.jsonl，由运行日志生成）。
这里只查表、只读运行日志（唯一的例外是 mark_wrong_object：本人事后标"夹错了物体"，往那次运行的日志里追加一条 operator 事件）：
不碰硬件，不 import 上层和 backends（backends 可以用它）。本人 2026-12-07 定：骨架按十几个物体、
每条规则几十次记录的规模搭；按相似物体检索、大模型起草规则这些等数据到了再加，它们都只读这里的记录。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import yaml

from . import config, library
from .runlog import RunLog

DECISIONS = ("descent", "close", "hover", "orient")
EXECUTED = ("descent", "close", "hover")     # 现在真正决定执行的三项；orient 只记录（手腕一律按轮廓长轴转）
AIM_CORRECT = "aim_correct"                  # 第五项，不在 DECISIONS 里（没有规则给 = 不修，不算 missing）：瞄的点要不要按落点误差场修，见 rules.yaml 开头
ELONG_MIN = 1.5            # 轮廓长宽比到这个数算细长；和 register.AXIS_MIN_ELONG（log 1.5）是同一个门槛，测试里核对
NORMAL_K_MAX = 0.8         # 示范抓取高度超过它就得抬高悬停；和启动器 p2_launch.K_RANGE 的上限是同一个数，测试里核对
# 2（2026-12-07）：加 source_check（不验证的运行放完复查起点区）和结果 not_moved（"放下"了，但复查时它还在起点区：其实没夹住）。
# 1 的记录没有这一项：那时没复查，夹空却判成夹住的也记成了 not_verified（12-07 03:27、03:33、20:42 的毛绒挂件就是）
# 3（2026-12-08）：加 wrong_object（本人事后标的"夹错了物体"）和结果 wrong_object。这种记录 rules 为空，不算任何规则的证据。
# 起因：12-08 00:12 的"金属杯"那一件定位到挂件身上，夹走的是挂件（docs/roadmap.md 同日 00:11–00:13 一节），记录却算成了杯子的成功抓取
RECORD_SCHEMA = 3
WRONG_OBJECT = "wrong_object"        # 运行日志里 operator 事件的 action
FINAL = ("succeeded", "aborted", "failed", "done_unverified")


# ---- 规则 ----
def rules() -> list[dict]:
    d = yaml.safe_load((config.lib_dir() / "strategies" / "rules.yaml").read_text())
    return d["rules"]


def tag(rule: dict) -> str:
    return f"{rule['id']}@{rule['version']}"


def rigidity(material: str | None) -> str | None:
    return None if material is None else "soft" if material == "soft" else "rigid"


def facts(od: dict, pose: str | None = None, det: dict | None = None) -> tuple[dict, dict]:
    """规则要用的事实，和每一项是哪来的（user 本人填的 / measured 这次拍照量的 / library 库里的登记 / derived 从别的项推的 / llm 大模型猜的）。

    od 是物体库条目；pose 是这次认出的摆法；det 是这次定位的结果（要有 length、width 才判断细长）。不知道的项是 None。
    """
    native = (od.get("detect") or {}).get("method") == "p2_native"
    reg, poses = od.get("registered") or {}, od.get("poses")
    if native:
        has_demo = None                      # 项目二的手教不是这里说的"示范"
    elif not reg.get("demo"):
        has_demo = False
    elif not poses:
        has_demo = True                      # 物体没分摆法：示范对它整个有效
    elif pose is None or reg.get("demo_pose") is None:
        has_demo = None                      # 认不出摆法，或者库里没记示范是哪个摆法
    else:
        has_demo = pose == reg["demo_pose"]
    merged = {**od, **((poses or {}).get(pose) or {})}
    k_up = (merged.get("grasp") or {}).get("k_up")
    tall = None if not has_demo or k_up is None else bool(k_up > NORMAL_K_MAX)
    elong = None
    if det and det.get("length") and det.get("width"):
        elong = bool(float(det["length"]) / float(det["width"]) >= ELONG_MIN)
    f = dict(native=native, rigidity=rigidity(od.get("material")), has_demo=has_demo, tall_at_demo=tall, elongated=elong, pose=pose)
    src = dict(native="library", rigidity="derived:material", has_demo="library", tall_at_demo="library", elongated="measured", pose="measured",
               material=od.get("material_source") or ("unknown" if od.get("material") else None))
    return f, {k: v for k, v in src.items() if k == "material" or f.get(k) is not None}


def resolve(f: dict) -> dict:
    """事实 → 抓法。每个决定由最先匹配的那条规则给出；没有规则管到的决定列在 missing 里。"""
    method, by, params, used = {}, {}, {}, []
    for r in rules():
        if r.get("status") == "retired":         # 被换掉的规则留在文件里（名下还有证据），不再参与选择
            continue
        if any(f.get(k) is None or f[k] != v for k, v in (r.get("when") or {}).items()):
            continue
        took = [k for k in r["then"] if k not in method]
        for k in took:
            method[k], by[k] = r["then"][k], tag(r)
        if took:
            used.append(tag(r))
            if "descent" in took:            # 高度参数跟着"怎么下去"那条规则走
                params.update(r.get("params") or {})
    return dict(method=method, rules=used, by=by, params=params, missing=[k for k in DECISIONS if k not in method])


def method_of_fields(od: dict, fields: dict) -> dict:
    """适配器实际要用的开关（物体库里写的）→ 同一套说法，好和规则给的抓法比。"""
    native = (od.get("detect") or {}).get("method") == "p2_native"
    close = fields["grip_close"] if fields.get("grip_close") in ("limited", "full") else "demo_command" if isinstance(fields.get("grip_cap"), int) else "p2"
    return dict(descent="p2" if native else fields.get("grasp_mode"), close=close, hover="high" if fields.get("hover_high") else "normal")


def explain(od: dict, pose: str | None, det: dict | None, fields: dict) -> dict:
    """一次定位之后：事实、规则给的抓法、物体库里写的抓法、两边一不一样。写进 adapter.json 和 pick 的结果，证据从这里来。"""
    f, src = facts(od, pose, det)
    res = resolve(f)
    pinned = method_of_fields(od, fields)
    # aim_correct（落点修正，2026-12-18 进规则库）不在 DECISIONS 里：只有规则给了、或者物体库写了才出现；两边不一样就不算证据
    if fields.get("aim_correct") is not None:
        pinned["aim_correct"] = fields["aim_correct"]
    return dict(facts=f, sources=src, rules=res["rules"], method=res["method"], by=res["by"], params=res["params"], missing=res["missing"],
                pinned=pinned, agrees=all(res["method"].get(k) == pinned[k] for k in EXECUTED)
                and res["method"].get(AIM_CORRECT) == pinned.get(AIM_CORRECT))


def for_object(oid: str, pose: str | None = None) -> dict:
    """不看照片的查询（命令行用）：给物体和摆法，规则会选什么抓法。细长与否要拍了照才知道。"""
    f, src = facts(library.obj(oid), pose)
    if pose is not None:
        src["pose"] = "given"                # 命令行里给的，不是拍照认出来的
    return dict(object=oid, pose=pose, facts=f, sources=src, **resolve(f))


# ---- 证据：一次抓取一条记录 ----
def records_path() -> Path:
    return config.records_dir() / "grasps.jsonl"


def read_records() -> list[dict]:
    p = records_path()
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def _epoch(iso: str) -> float:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


SENT_AS = {"table": "fixed"}     # 按桌面高度算出来的也是一个固定高度：发给项目二的命令和 fixed 一样，用的是哪个高度记在 pick.depth


def observed_method(od: dict, cmds: list[dict]) -> dict:
    """从这次 pick 期间实际发给项目二的命令读出用的是哪种抓法（不看技能自己怎么说）。"""
    words = [c["words"][0] for c in cmds]
    native = (od.get("detect") or {}).get("method") == "p2_native"
    pick = next((c.get("result") or {} for c in cmds if c["words"][0] == "pick"), None)
    if "rtgrip" in words:
        grip = next(c.get("result") or {} for c in cmds if c["words"][0] == "rtgrip")
        close = "full" if grip.get("mode") == "full" else "limited"
    elif pick is not None:
        # 带固定合爪上限时项目二不判断夹没夹住。原生物体（药盒）用的是项目二自己的固定上限，也不判断，但那是它的默认合爪
        close = "demo_command" if pick.get("judged") is False and not native else "p2"
    else:
        close = "other" if "grip" in words else None
    return dict(descent="p2" if native else "guarded" if "rtguard" in words else "fixed", close=close)


def collect(run_dir: Path) -> list[dict]:
    """一次运行 → 每次真的去抓了（发过 hover）的 pick 一条记录：当时的事实、用的规则、抓法、夹爪读数、后面放没放成、验证过没过。

    新的运行里 pick 的结果自带规则（rules_source: run）。更早的运行没有：按现在的规则和当时记下的摆法重算，算出来的抓法和实际发出的命令
    一致才记到规则名下（rules_source: backfill），不一致的留着记录但不算任何规则的证据。
    """
    meta = yaml.safe_load((run_dir / "run.yaml").read_text())
    evs = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines() if line.strip()]
    cp = run_dir / "p2" / "commands.jsonl"
    cmds = [json.loads(line) for line in cp.read_text().splitlines() if line.strip()] if cp.exists() else []
    recipe = next((e["payload"].get("recipe") for e in evs if e["kind"] == "executor" and e["payload"].get("event") == "start"), None)
    wrong = {e["payload"]["call"]: dict(e["payload"], t=e["t_wall"]) for e in evs           # 同一次抓取标了几次，以最后一次为准
             if e["kind"] == "operator" and e["payload"].get("action") == WRONG_OBJECT}
    out, cur, located = [], None, None
    for e in evs:
        p = e["payload"]
        if e["kind"] == "skill_result" and p["skill"] == "locate":
            located = p
        elif e["kind"] == "skill_result" and p["skill"] == "pick":
            cur = None
            mine = [c for c in cmds if _epoch(p["t_start"]) - 0.5 <= c["t"] <= _epoch(p["t_end"]) + 0.5 and c["words"][0] != "rtstate"]
            if "hover" not in [c["words"][0] for c in mine]:
                continue                     # 被拒绝、没去抓：不是一次抓取
            oid = (((located or {}).get("detail") or {}).get("observation") or {}).get("object") or library.recipe(recipe)["goal"]["object"]
            od, det = library.obj(oid), p.get("detail") or {}
            seen = observed_method(od, mine)
            loc = next((c.get("result") or {} for c in reversed(cmds) if c["t"] < _epoch(p["t_start"]) and c["words"][0] in ("rtlocate", "look")), {})
            st = det.get("strategy")
            if st:
                f, src, used, method, source, assumed = st["facts"], st["sources"], st["rules"], st["method"], "run", []
                agrees = bool(st.get("agrees")) and all(SENT_AS.get(method.get(k), method.get(k)) == seen[k] for k in seen)
            else:
                f, src = facts(od, det.get("pose"), loc)
                assumed = []
                if f["has_demo"] is None and not f["native"]:          # 当时没记摆法：从实际的下去方式反推有没有示范，标成假设
                    f["has_demo"], assumed = seen["descent"] == "fixed", ["has_demo"]
                res = resolve(f)
                used, method, source = res["rules"], res["method"], "backfill"
                agrees = all(SENT_AS.get(method.get(k), method.get(k)) == seen[k] for k in seen)
            cur = dict(schema=RECORD_SCHEMA, run=run_dir.name, call=p["call_id"], t=p["t_start"], backend=meta["backend"], code=meta.get("code"),
                       libraries_hash=meta.get("libraries_hash"), recipe=recipe, object=oid, material=od.get("material"), facts=f, sources=src,
                       assumed=assumed, located={k: loc.get(k) for k in ("center_ref", "angle_deg", "length", "width", "hist_score") if k in loc},
                       rules=used if agrees else [], rules_source=source, method=method if agrees else None, observed=seen,
                       note=None if agrees else "实际发出的抓法和规则给的不一样（旧版本的抓法，或物体库里手写的覆盖了规则）：不算任何规则的证据",
                       pick=dict(status=p["status"], reason=p["reason"], gripper=det.get("gripper"), command=det.get("command"),
                                 guard=det.get("guard"), depth=det.get("depth"), tried=det.get("tried")),
                       place=None, source_check=None, verify=None, wrong_object=None)
            w = wrong.get(p["call_id"])
            if w:
                cur.update(rules=[], method=None, wrong_object=dict(actual=w["actual"], why=w.get("why"), marked=w["t"]),
                           note=f"夹错了物体（本人事后标）：记成 {oid}，实际夹的是 {w['actual']}。不算任何规则的证据")
            out.append(cur)
        elif cur and e["kind"] == "skill_result" and p["skill"] == "place":
            cur["place"] = dict(status=p["status"], reason=p["reason"])
        elif cur and e["kind"] == "source_check":
            cur["source_check"] = dict(verdict=p["verdict"], reason=p["reason"], moved_px=p.get("moved_px"))
        elif cur and e["kind"] == "verify":
            m = p.get("measured") or {}
            cur["verify"] = dict(verdict=p["verdict"], reason=p["reason"], along_mm=m.get("along_mm"), across_mm=m.get("across_mm"))
            cur = None
    for r in out:
        r["outcome"] = ("wrong_object" if r["wrong_object"] else
                        "pick_" + r["pick"]["status"] if r["pick"]["status"] != "succeeded" else
                        "not_placed" if not r["place"] or r["place"]["status"] != "succeeded" else
                        "not_moved" if (r.get("source_check") or {}).get("verdict") == "still_there" else
                        "not_verified" if not r["verify"] else "verified" if r["verify"]["verdict"] == "pass" else "verify_failed")
    return out


def refresh(run_dir: Path) -> list[dict]:
    """从运行日志重算这次运行的记录，原位替换 records/grasps.jsonl 里它原来的那几行（记录不手写，只由日志生成）。
    文件里还没有这次运行就不动文件：以后 sync 收进来时自然带上日志里的标注。"""
    new = collect(run_dir)
    p = records_path()
    lines = p.read_text().splitlines() if p.exists() else []
    out, done = [], False
    for line in lines:
        if line.strip() and json.loads(line)["run"] == run_dir.name:
            if not done:
                out += [json.dumps(r, ensure_ascii=False) for r in new]
                done = True
            continue
        out.append(line)
    if done:
        p.write_text("\n".join(out) + "\n")
    return new if done else []


def mark_wrong_object(run_id: str, actual: str, why: str, call: str | None = None) -> dict:
    """本人事后发现某次抓取夹错了物体（定位认错了）：往那次运行的日志里追加一条 operator 事件（原来的事件一条不改），
    再从日志重算这次运行的抓取记录。actual 是实际夹到的物体（物体库的 id 或叫法）。不碰硬件。"""
    run_dir = config.runs_dir() / run_id
    if not (run_dir / "events.jsonl").exists():
        raise ValueError(f"没有这次运行：{run_id}")
    objs = {oid: library.obj(oid) for oid in library.list_ids("objects")}
    hit = [oid for oid, od in objs.items() if actual == oid or actual in (od.get("names") or [])]
    if len(hit) != 1:
        raise ValueError(f"物体库里没有“{actual}”（要用 id 或登记过的叫法：{'、'.join(sorted(objs))}）")
    picks = [r for r in collect(run_dir) if call in (None, r["call"])]
    if not picks:
        raise ValueError(f"{run_id} 里没有{f'编号 {call} 的' if call else ''}抓取（只算真的下去抓过的 pick）")
    if len(picks) > 1:
        raise ValueError(f"{run_id} 里有 {len(picks)} 次抓取，用 --call 指定是哪一次：{'、'.join(r['call'] for r in picks)}")
    rec = picks[0]
    if rec["object"] == hit[0]:
        raise ValueError(f"这次抓取本来就记成 {hit[0]}，不是夹错")
    before = rec["rules"]
    RunLog(run_dir).event("operator", {"action": WRONG_OBJECT, "call": rec["call"], "recorded_as": rec["object"], "actual": hit[0], "why": why})
    new = refresh(run_dir)
    return dict(run=run_id, call=rec["call"], recorded_as=rec["object"], actual=hit[0], no_longer_evidence_for=before,
                record_replaced=bool(new), record=next((r for r in new or collect(run_dir) if r["call"] == rec["call"]), None))


def sync() -> dict:
    """把还没记过的真机运行追加进 records/grasps.jsonl。只收已经结束的运行，或者不是最新的那一次（放着不管的）：正在跑的后面还会有结果。"""
    runs = config.runs_dir()
    have = {(r["run"], r["call"]) for r in read_records()}
    done_runs = {r for r, _ in have}
    cur = (runs / "current").read_text().strip() if (runs / "current").exists() else None
    new, skipped = [], []
    for d in sorted(runs.glob("r_*")):
        if d.name in done_runs or not (d / "run.yaml").exists() or not (d / "events.jsonl").exists():
            continue
        if not config.is_real(yaml.safe_load((d / "run.yaml").read_text())["backend"]):
            continue
        sp = d / "state.json"
        phase = ((json.loads(sp.read_text()) if sp.exists() else {}).get("exec") or {}).get("phase")
        if phase not in FINAL and d.name == cur:
            skipped.append(d.name)
            continue
        new += [r for r in collect(d) if (r["run"], r["call"]) not in have]
    if new:
        records_path().parent.mkdir(parents=True, exist_ok=True)
        with records_path().open("a") as fh:
            for r in new:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return dict(added=len(new), total=len(have) + len(new), waiting=skipped, file=str(records_path()))


def stats() -> list[dict]:
    """每条规则（编号@版本）名下的证据：用过几次、抓起几次、放成几次、验证通过几次、在哪些物体上。只数抓法和规则一致的记录。"""
    recs = read_records()
    out = []
    for r in rules():
        mine = [x for x in recs if tag(r) in x["rules"]]
        out.append(dict(rule=tag(r), status=r.get("status", "active"), when=r.get("when") or {}, then=r["then"], why=r["why"],
                        n=len(mine), picked=sum(x["pick"]["status"] == "succeeded" for x in mine),
                        placed=sum(bool(x["place"]) and x["place"]["status"] == "succeeded" for x in mine),
                        verified=sum(x["outcome"] == "verified" for x in mine),
                        not_moved=sum(x["outcome"] == "not_moved" for x in mine),
                        objects=sorted({x["object"] for x in mine}), backfilled=sum(x["rules_source"] == "backfill" for x in mine)))
    return out
