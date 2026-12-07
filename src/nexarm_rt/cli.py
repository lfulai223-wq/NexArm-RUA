"""`rt`：任务层能碰的唯一入口。每条命令打印一行 JSON。没有任何参数能装坐标或关节角。

    rt skills                         技能契约
    rt lib recipes|objects|scenes     库里有什么
    rt recipe check|status|dry-run|approve ID
    rt run start --recipe ID --instruction "…"    开始一次运行
    rt run next | all | status | decide OPTION | stop | resume ACTION
    rt skill NAME [--key value …]     在当前运行里单独调一个技能
    rt verify                         对当前运行的配方目标单独验证一次
    rt log [RUN_ID]                   一次运行的统计
    rt recipe clone ID --object OBJ   照一份已有配方给新物体起一份草稿（要重新空跑、重新批准）
    rt capture status | state         采集进度 / 机械臂现在的姿态
    rt capture register --object OBJ [--name 叫法]   一气呵成：起点区 3 张、放置垫 3 张，全程语音，开头问一次（会动）
    rt capture empty --region R       拍空桌面：先到拍照姿态（要动就先问），语音提示，再拍
    rt capture photo --object OBJ [--shots N]   拍物体照片登记外观（1–3 张），流程同上
    rt capture touch                  量一个点"抓取位到桌面"的差量（会动，逐条确认，方向键往下点）
    rt capture demo --object OBJ      录一条遥操作示范（会动）
    rt capture view --region R        去能拍到这个区域的姿态（会动）；rt capture recover 抬高回停放位（会动）

后端：RT_BACKEND=mock（默认）| p2fake | p2。p2 是真机，还要本人设 RT_ALLOW_HARDWARE=1，会动的命令还要带 --allow-motion。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

from . import config, executor, library, strategy
from .backends import get_backend
from .contracts import load_specs
from .gate import Ctx
from .obs import ObsTable
from .runlog import RunLog
from .skills import run_skill
from .verify import verify_goal


def emit(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False))


def _ctx(log: RunLog, allow_motion: bool = False) -> Ctx:
    meta = log.meta()
    sc = library.scene(meta["scene"])
    return Ctx(log=log, backend=get_backend(meta["backend"], log.dir, sc), scene=sc, specs=load_specs(),
               obs=ObsTable(log.dir), allow_motion=allow_motion)


def _public_spec(s: dict) -> dict:
    return {k: s[k] for k in ("name", "version", "summary", "motion", "inputs", "preconditions", "failure_codes") if k in s}


def cmd_skills(a) -> None:
    emit([_public_spec(s) for s in load_specs().values()])


def cmd_lib(a) -> None:
    if a.kind == "recipes":
        out = []
        for rid in library.list_ids("recipes"):
            r = library.recipe(rid)
            out.append(dict(id=rid, says=r.get("says", []), goal=r.get("goal"), status=library.recipe_status(rid)["status"]))
        return emit(out)
    if a.kind == "rules":           # 规则库 + 每条规则名下的真机证据（records/grasps.jsonl）
        return emit(strategy.stats())
    if a.kind == "strategy":        # 给物体（和摆法），规则会选什么抓法；不拍照，所以不判断细长与否
        if not a.object:
            raise SystemExit("要给 --object（可以再给 --pose）")
        return emit(strategy.for_object(a.object, a.pose))
    if a.kind == "records":         # 把还没记过的真机运行追加进抓取记录（只读运行日志，写 records/grasps.jsonl）
        return emit(strategy.sync())
    if a.kind == "objects":
        return emit([dict(id=i, names=o.get("names", []), material=o.get("material"), material_zh=library.MATERIALS.get(o.get("material")),
                          poses=sorted(o.get("poses") or {})) for i in library.list_ids("objects") for o in [library.obj(i)]])
    out = []
    for i in library.list_ids("scenes"):
        sc = library.scene(i)
        out.append(dict(id=i, regions={k: v.get("summary") for k, v in sc["regions"].items()},
                        slots={k: v.get("summary") for k, v in sc["slots"].items()}))
    emit(out)


def _dry_run(recipe_id: str) -> dict:
    """在模拟后端上把配方完整跑一遍（含验证）。不管当前 RT_BACKEND 是什么，这里永远是 mock。"""
    r = library.recipe(recipe_id)
    scenario = (r.get("dry_run") or {}).get("scenario", "nominal")
    old = os.environ.get("RT_MOCK_SCENARIO")
    os.environ["RT_MOCK_SCENARIO"] = scenario
    first = next((s for s in r["steps"] if s["skill"] == "locate"), None)
    if first and "dry_run" not in r:          # 没指定剧本：把配方要找的物体放在它要找的区域里
        os.environ["RT_MOCK_SPAWN"] = f"{first['object']}:{first['region']}"
    try:
        log = RunLog.create("mock", r["scene"], instruction=None, extra={"purpose": "dry_run", "recipe": recipe_id})
        ctx = _ctx(log)
        executor.start(ctx, recipe_id)
        res = executor.run_all(ctx)
    finally:
        os.environ.pop("RT_MOCK_SPAWN", None)
        if old is None:
            os.environ.pop("RT_MOCK_SCENARIO", None)
        else:
            os.environ["RT_MOCK_SCENARIO"] = old
    ok = res["phase"] == "succeeded" and res["attempt"] == 1
    if ok:
        library.mark_dry_run(recipe_id, log.run_id, [scenario])
    return dict(recipe=recipe_id, dry_run_passed=ok, scenario=scenario, run_id=log.run_id, result=res,
                status=library.recipe_status(recipe_id)["status"])


def cmd_recipe(a) -> None:
    if a.action == "check":
        errs = library.check_recipe(library.recipe(a.id), load_specs())
        return emit(dict(recipe=a.id, ok=not errs, problems=errs))
    if a.action == "status":
        return emit(library.recipe_status(a.id))
    if a.action == "dry-run":
        errs = library.check_recipe(library.recipe(a.id), load_specs())
        if errs:
            return emit(dict(recipe=a.id, dry_run_passed=False, problems=errs))
        return emit(_dry_run(a.id))
    if a.action == "clone":
        if not a.object:
            raise SystemExit("clone 要给 --object 新物体名")
        library.obj(a.object)                       # 物体要已经登记
        src = library.recipe(a.id)
        old = src["goal"]["object"]
        new_id = a.new_id or a.id.replace(old.split("_")[0], a.object, 1)
        dest = library.recipe_path(new_id)
        if new_id == a.id or dest.exists():
            raise SystemExit(f"配方 {new_id} 已经存在；用 --as 另起名字")
        new_name = (library.obj(a.object).get("names") or [a.object])[0]
        old_names = sorted(library.obj(old).get("names") or [], key=len, reverse=True)      # 长的先换（"白色药盒"在"药盒"之前）
        says = []
        for phrase in src.get("says") or []:
            hit = next((n for n in old_names if n in phrase), None)
            if hit and phrase.replace(hit, new_name) not in says:
                says.append(phrase.replace(hit, new_name))
        src.update(id=new_id, says=says)
        for st in src["steps"]:
            if st.get("object") == old:
                st["object"] = a.object
        src["goal"]["object"] = a.object
        dest.write_text(f"# 由 rt recipe clone 从 {a.id} 生成，物体换成 {a.object}。草稿：先 rt recipe dry-run，再由本人 approve。\n"
                        + yaml.safe_dump(src, allow_unicode=True, sort_keys=False))
        errs = library.check_recipe(library.recipe(new_id), load_specs())
        return emit(dict(recipe=new_id, cloned_from=a.id, object=a.object, ok=not errs, problems=errs, status=library.recipe_status(new_id)))
    if a.action == "approve":
        if not a.by:
            raise SystemExit("批准要写明是谁：--by 名字")
        emit(library.approve(a.id, a.by))


def cmd_run(a) -> None:
    if a.action == "start":
        r = library.recipe(a.recipe)
        log = RunLog.create(config.backend_name(), r["scene"], instruction=a.instruction)
        if a.instruction:
            log.event("llm_call", {"purpose": "choose_recipe", "choice": a.recipe, "why": a.why,
                                   "model": os.environ.get("RT_TASK_MODEL"), "candidates": library.list_ids("recipes")})
        ctx = _ctx(log)
        ex = executor.start(ctx, a.recipe)
        return emit(dict(run_id=log.run_id, backend=ctx.backend.name, recipe=a.recipe, recipe_status=ex["recipe_status"],
                         next=r["steps"][0]["skill"]))
    log = RunLog.current()
    if a.action == "status":
        s = log.state()
        return emit(dict(run_id=log.run_id, backend=log.meta()["backend"], exec=s.get("exec"), motions=s.get("motions"),
                         max_motions=s.get("max_motions"), pending_unknown=bool(s.get("pending_unknown"))))
    if a.action == "stop":
        (log.dir / "STOP").write_text("stop requested\n")
        log.event("operator", {"action": "stop_file"})
        return emit(dict(run_id=log.run_id, stopped=True, note="之后所有会动的技能都会被拒绝；删掉 STOP 文件才恢复"))
    ctx = _ctx(log, allow_motion=a.allow_motion)
    if a.action == "next":
        out = executor.step(ctx)
    elif a.action == "all":
        out = executor.run_all(ctx)
    elif a.action == "decide":
        out = executor.decide(ctx, a.arg, a.why, os.environ.get("RT_TASK_MODEL"))
    else:
        out = executor.operator_resume(ctx, a.arg, a.why or "")
    if ctx.backend.real and out.get("phase") in strategy.FINAL:
        try:                        # 真机运行一结束就记进抓取记录；记录出错不能影响运行本身的结果
            strategy.sync()
        except Exception as e:      # noqa: BLE001
            out = dict(out, records_error=str(e))
    emit(out)


def cmd_skill(a) -> None:
    log = RunLog.current()
    ctx = _ctx(log, allow_motion=a.allow_motion)
    spec = ctx.specs.get(a.name)
    if spec is None:
        raise SystemExit(f"没有技能 {a.name!r}")
    if ctx.backend.real and spec["motion"] and a.name not in ("park", "recover"):
        raise SystemExit("真机上会动的技能只能通过已批准的配方执行（rt run next）；单独调用只允许 park 和 recover")
    args, rest = {}, list(a.args)
    while rest:
        k = rest.pop(0)
        if not k.startswith("--") or not rest:
            raise SystemExit(f"参数要写成 --名字 值，看不懂 {k!r}")
        args[k[2:].replace("-", "_")] = rest.pop(0)
    emit(run_skill(ctx, a.name, args, parent="direct"))


def _confirm(question: str) -> bool:
    """会动的命令之前问一次。不是终端（没人在看）就当没同意。"""
    if not sys.stdin.isatty():
        return False
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def cmd_capture(a) -> None:
    from . import capture       # 采集才用得到 OpenCV 和适配器，别的命令不付这个启动时间

    global _confirm
    if a.yes:                   # Claude 代跑：没有终端可问，由 Claude Code 的权限确认代替
        _confirm = lambda q: (print(f"[--yes] {q}", file=sys.stderr), True)[1]       # noqa: E731
    sc = library.scene(a.scene)
    real = config.backend_name() in config.REAL_BACKENDS
    if a.action in ("touch", "demo", "recover", "view", "register") and real and not a.allow_motion:
        raise SystemExit("真机上会动的采集命令要带 --allow-motion，并且在本人自己的终端里跑（每条动作都会再问一次）")
    ask = _confirm if (not real or a.allow_motion) else None      # 拍照前要不要先挪机械臂：真机上没带 --allow-motion 就不许挪
    if a.action == "status":
        return emit(capture.status(sc))
    if a.action == "state":
        return emit(capture.backend(sc).arm_state())
    if a.action == "empty":
        if not a.region:
            raise SystemExit("empty 要给 --region")
        return emit(capture.capture_empty(sc, a.region, replace=a.replace, confirm=ask, delay=a.delay))
    if a.action == "fit":
        if not a.object:
            raise SystemExit("fit 要给 --object")
        return emit(capture.fit_demo(sc, a.object))
    if a.action == "label":
        if not a.object or not (a.poses or a.material):
            raise SystemExit("label 要给 --object，以及 --poses 1=名字,2=名字 或 --material")
        out = {}
        if a.material:
            out["material"] = capture.set_material(a.object, a.material)
        if a.poses:
            out.update(capture.label_poses(a.object, {int(k): v.strip() for k, v in (kv.split("=") for kv in a.poses.split(","))}))
        return emit(out)
    if a.action == "register":
        if not a.object:
            raise SystemExit("register 要给 --object")
        got = capture.register_object(sc, a.object, a.name, ask, shots={"start": a.start_shots, "pad": a.pad_shots},
                                      delay=a.delay, keep_empty=a.keep_empty)
        if a.material and (capture._objdir(a.object) / "object.yaml").exists():
            got["material"] = capture.set_material(a.object, a.material)
        return emit(got)
    if a.action in ("photo", "demo") and not a.object:
        raise SystemExit(f"{a.action} 要给 --object")
    if a.action == "photo":
        return emit(capture.capture_photo(sc, a.object, a.region or "start", pick=a.pick, names=a.name, confirm=ask,
                                          shots=a.shots, delay=a.delay))
    if a.action == "touch":
        if a.point:
            return emit(capture.touch_auto(sc, a.point, _confirm))
        return emit(capture.touch_point(sc, _confirm))
    if a.action == "demo":
        return emit(capture.record_demo(sc, a.object, _confirm, trial=a.trial, slot=a.slot))
    if a.action == "view":
        if not a.region:
            raise SystemExit("view 要给 --region")
        pose = sc["regions"][a.region]["view_pose"]
        if not _confirm(f"去 {pose} 姿态，让出 {a.region} 区域（项目二命令 park{' → start' if pose == 'start' else ''}）。可以动吗？"):
            return emit(dict(ok=False, error="没有同意，机械臂没动"))
        out = capture.backend(sc).view(a.region)
        return emit(dict(ok=out.status.value == "succeeded", status=out.status.value, reason=out.reason, detail=out.detail))
    if a.action == "recover":
        if not _confirm("抬高再回停放位（项目二命令 recover）。可以动吗？"):
            return emit(dict(ok=False, error="没有同意，机械臂没动"))
        emit(capture.backend(sc)._cmd("recover"))


def cmd_verify(a) -> None:
    log = RunLog.current()
    ctx = _ctx(log)
    ex = log.state().get("exec")
    if not ex:
        raise SystemExit("当前运行没有配方，不知道要验证什么")
    verdict = verify_goal(library.recipe(ex["recipe"])["goal"], ctx.backend, ctx.scene)
    log.event("verify", verdict, parent="direct")
    emit(verdict)


def summarize(log: RunLog) -> dict:
    evs = log.read_events()
    res = [e["payload"] for e in evs if e["kind"] == "skill_result"]
    ver = [e["payload"] for e in evs if e["kind"] == "verify"]
    by_status: dict[str, int] = {}
    for r in res:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    ex = log.state().get("exec") or {}
    dur = (evs[-1]["t_mono_ns"] - evs[0]["t_mono_ns"]) / 1e9 if len(evs) > 1 else 0.0
    return dict(run_id=log.run_id, backend=log.meta()["backend"], recipe=ex.get("recipe"), phase=ex.get("phase"),
                attempts=ex.get("attempt"), skill_calls=len(res), by_status=by_status,
                motions=log.state().get("motions", 0), verifications=[v["verdict"] for v in ver],
                llm_calls=sum(e["kind"] == "llm_call" for e in evs), operator_events=sum(e["kind"] == "operator" for e in evs),
                faults=sum(e["kind"] == "fault" for e in evs), events=len(evs), seconds=round(dur, 2))


def cmd_log(a) -> None:
    log = RunLog(config.runs_dir() / a.run_id) if a.run_id else RunLog.current()
    emit(summarize(log))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="rt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("skills").set_defaults(fn=cmd_skills)
    p = sub.add_parser("lib")
    p.add_argument("kind", choices=["recipes", "objects", "scenes", "rules", "strategy", "records"])
    p.add_argument("--object")
    p.add_argument("--pose")
    p.set_defaults(fn=cmd_lib)
    p = sub.add_parser("recipe")
    p.add_argument("action", choices=["check", "status", "dry-run", "approve", "clone"])
    p.add_argument("id")
    p.add_argument("--by")
    p.add_argument("--object")
    p.add_argument("--as", dest="new_id")
    p.set_defaults(fn=cmd_recipe)
    p = sub.add_parser("run")
    p.add_argument("action", choices=["start", "next", "all", "status", "decide", "stop", "resume"])
    p.add_argument("arg", nargs="?", choices=["restart", "abort"])
    p.add_argument("--recipe")
    p.add_argument("--instruction")
    p.add_argument("--why")
    p.add_argument("--allow-motion", action="store_true")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("skill")
    p.add_argument("name")
    p.add_argument("--allow-motion", action="store_true")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_skill)
    sub.add_parser("verify").set_defaults(fn=cmd_verify)
    p = sub.add_parser("capture")
    p.add_argument("action", choices=["status", "state", "fit", "label", "register", "empty", "photo", "touch", "demo", "view", "recover"])
    p.add_argument("--point", type=int, help="touch：自动量第几个点（1–5，位置来自场景库；桌面空着）。不给就是用方向键手动量")
    p.add_argument("--material", choices=sorted(library.MATERIALS), help="register / photo / label：物体的材质，写进物体库")
    p.add_argument("--poses", help="label：给登记照片标摆放姿态，例如 1=upright,2=lying（照片编号 = 名字）")
    p.add_argument("--scene", default="desk_v1")
    p.add_argument("--region", choices=["start", "pad"])
    p.add_argument("--object")
    p.add_argument("--name", action="append", help="物体的叫法（可以给几次），第一次拍照时写进库")
    p.add_argument("--pick", type=int, help="照片里有几块变化时选第几块（编号，不是坐标）")
    p.add_argument("--replace", action="store_true")
    p.add_argument("--start-shots", type=int, default=3, help="register：起点区拍几张（0 = 跳过这个区域）")
    p.add_argument("--pad-shots", type=int, default=3, help="register：放置垫拍几张（0 = 跳过）")
    p.add_argument("--yes", action="store_true", help="不在终端里逐条问（调用方已经确认过）；仍然需要 --allow-motion")
    p.add_argument("--slot", help="demo：这条示范是在手教一个放置区域（名字，例如 pad_ll）：只记松手处的关节和落点，不进物体库")
    p.add_argument("--trial", action="store_true", help="demo：试录，不写进库")
    p.add_argument("--keep-empty", action="store_true", help="register：已有空桌面照片就不重拍")
    p.add_argument("--shots", type=int, default=1, help="photo：连着拍几张，每张之间语音提示换位置")
    p.add_argument("--delay", type=float, default=5.0, help="语音提示之后等几秒再拍")
    p.add_argument("--allow-motion", action="store_true")
    p.set_defaults(fn=cmd_capture)
    p = sub.add_parser("log")
    p.add_argument("run_id", nargs="?")
    p.set_defaults(fn=cmd_log)
    a = ap.parse_args(argv)
    if a.cmd == "run" and a.action == "start" and not a.recipe:
        ap.error("rt run start 需要 --recipe")
    if a.cmd == "run" and a.action in ("decide", "resume") and not a.arg:
        ap.error(f"rt run {a.action} 需要 restart 或 abort")
    try:
        a.fn(a)
    except library.Missing as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main(sys.argv[1:])
