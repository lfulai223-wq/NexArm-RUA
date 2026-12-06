"""`rt`：任务层能碰的唯一入口。每条命令打印一行 JSON。没有任何参数能装坐标或关节角。

    rt skills                         技能契约
    rt lib recipes|objects|scenes     库里有什么
    rt recipe check|status|dry-run|approve ID
    rt run start --recipe ID --instruction "…"    开始一次运行
    rt run next | all | status | decide OPTION | stop | resume ACTION
    rt skill NAME [--key value …]     在当前运行里单独调一个技能
    rt verify                         对当前运行的配方目标单独验证一次
    rt log [RUN_ID]                   一次运行的统计

后端：RT_BACKEND=mock（默认）| p2fake | p2。p2 是真机，还要本人设 RT_ALLOW_HARDWARE=1，会动的命令还要带 --allow-motion。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import config, executor, library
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
    if a.kind == "objects":
        return emit([dict(id=i, names=library.obj(i).get("names", [])) for i in library.list_ids("objects")])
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
        return emit(executor.step(ctx))
    if a.action == "all":
        return emit(executor.run_all(ctx))
    if a.action == "decide":
        return emit(executor.decide(ctx, a.arg, a.why, os.environ.get("RT_TASK_MODEL")))
    if a.action == "resume":
        emit(executor.operator_resume(ctx, a.arg, a.why or ""))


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
    p.add_argument("kind", choices=["recipes", "objects", "scenes"])
    p.set_defaults(fn=cmd_lib)
    p = sub.add_parser("recipe")
    p.add_argument("action", choices=["check", "status", "dry-run", "approve"])
    p.add_argument("id")
    p.add_argument("--by")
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
