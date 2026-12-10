"""`rt`：任务层能碰的唯一入口。每条命令打印一行 JSON。没有任何参数能装坐标或关节角。

    rt skills                         技能契约
    rt lib recipes|objects|scenes     库里有什么
    rt recipe check|status|dry-run|approve ID
    rt run start --recipe ID --instruction "…"    开始一次运行
    rt run next | all | status | decide OPTION | stop | resume ACTION
    rt queue 名字 名字 …               按顺序抓放几个物体（确认一次）
    rt ask "一句话" [--plan-only]      任务层（大模型）把一句话排成配方顺序，再按 rt queue 执行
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
    rt capture park [--dry-run]       从停放位附近（五个关节都差 500 计数以内、项目二认不出的姿态）慢速走回停放位（会动；--dry-run 只说路线）
    rt capture wristref --object OBJ --pose P   拍手腕参考画面：到示范位置的夹取高度，本人摆瓶子，合爪推正后拍，再标定（会动，本人终端里跑）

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
    if a.kind == "wrong-object":    # 本人事后标"这次抓取夹错了物体"：往那次运行的日志追加一条 operator 事件，重算它的抓取记录；不碰硬件
        if not (a.run and a.actual and a.why):
            raise SystemExit("要给 --run（运行编号）、--actual（实际夹到的物体）、--why（凭什么这么说，例如哪张照片）；有几次抓取时再给 --call")
        try:
            return emit(strategy.mark_wrong_object(a.run, a.actual, a.why, a.call))
        except ValueError as e:
            raise SystemExit(str(e)) from None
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


def _queue_guard(a) -> tuple[str, bool]:
    """rt queue / rt ask 共用：真机上要 --allow-motion，不接受 --yes；--speed 交给项目二。"""
    name = config.backend_name()
    real = config.is_real(name)
    if real and not a.allow_motion:
        raise SystemExit("真机上跑队列要带 --allow-motion")
    if real and a.yes:
        raise SystemExit("真机上的队列必须由本人在终端里确认，不接受 --yes")

    if a.speed is not None:
        # 运送动作的速度倍率，交给项目二自己的开关（它只收 0.3–1.0：只许放慢，不许比原速快）。不给 = 项目二的默认（本人 2026-12-04 定的 0.7）
        if not 0.3 <= a.speed <= 1.0:
            raise SystemExit(f"--speed {a.speed} 不在 0.3–1.0 之间（1.0 是项目二的原速，不能更快）")
        os.environ["AGENT_SPEED_K"] = str(a.speed)
    speed = os.environ.get("AGENT_SPEED_K")
    print("速度倍率：" + (f"{speed}（1.0 = 原速）" if speed else "没指定，用项目二的默认（0.7）；要原速加 --speed 1.0"), file=sys.stderr)
    return name, real


def _queue_hooks(a, name: str, real: bool) -> dict:
    def preflight(scene_id: str) -> str | None:
        """开始之前读一次机械臂（只读，不动）。读不到就不开始，不让每一件都在安全门被拒。运行目录外单独记在 runs/preflight/。"""
        d = config.runs_dir() / "preflight"
        d.mkdir(parents=True, exist_ok=True)
        st = get_backend(name, d, library.scene(scene_id)).arm_state()
        return None if st.get("ok") else str((st.get("detail") or {}).get("error") or "读不到机械臂")

    def sync() -> None:
        if real:
            try:
                strategy.sync()
            except Exception as e:      # noqa: BLE001  记录出错不能影响队列
                print(f"抓取记录没写成：{e}", file=sys.stderr)

    return dict(make_ctx=lambda log: _ctx(log, allow_motion=a.allow_motion or not real), verify=a.verify,
                confirm=(lambda q: True) if a.yes else _confirm, on_final=sync, defer=not a.keep_order, preflight=preflight)


def cmd_queue(a) -> None:
    from . import queue

    name, real = _queue_guard(a)
    emit(queue.run(a.names, name, **_queue_hooks(a, name, real)))


def cmd_ask(a) -> None:
    """一句话 → 任务层排出配方顺序 → 给人看 → 和 rt queue 一样确认一次后执行。模型只选配方 id；做不了的部分有一处就整句不做。"""
    from . import queue, tasklayer

    planner = tasklayer.get_planner(a.planner)
    if not a.plan_only:
        name, real = _queue_guard(a)
    rec = tasklayer.plan(a.instruction, planner)
    c = rec["call"]
    cost = "".join(f"，{k} {c[k]}" for k in ("served_model", "latency_s", "input_tokens", "output_tokens") if c.get(k) is not None)
    print(f"任务层：{rec['planner']}（{c.get('model')}{cost}）", file=sys.stderr)
    if rec["out"] is not None:
        print(f"  排出来的：{rec['out'].get('recipes')}", file=sys.stderr)
    print(f"  {'可以执行' if rec['executable'] else '不执行：' + rec['why']}；记录 {rec.get('file')}", file=sys.stderr)
    if a.plan_only or not rec["executable"]:
        return emit(dict(ok=rec["executable"], started=False, plan=rec))
    decider = None
    if a.recovery == "model":
        def decider(ex, out, events, options):
            sit = tasklayer.situation(ex, out, events, with_verify=True)
            return dict(tasklayer.recover(planner, sit, options), input=sit)
    emit(queue.run(None, name, items=queue.items_for_recipes(rec["out"]["recipes"]), plan=rec, decider=decider, **_queue_hooks(a, name, real)))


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
    if a.dry_run and a.action != "park":
        raise SystemExit(f"--dry-run 现在只有 park 用得上：{a.action} 加了也照样会动，所以不收")
    moving = a.action in ("touch", "demo", "recover", "view", "register", "wristref") or (a.action == "park" and not a.dry_run)
    if moving and real and not a.allow_motion:
        raise SystemExit("真机上会动的采集命令要带 --allow-motion，并且在本人自己的终端里跑（每条动作都会再问一次）")
    if a.action == "wristref" and real and a.yes:
        raise SystemExit("wristref 要本人摆瓶子、摆好了再确认：真机上不接受 --yes，在自己的终端里跑")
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
                                          shots=a.shots or 1, delay=a.delay))
    if a.action == "touch":
        if a.point:
            return emit(capture.touch_auto(sc, a.point, _confirm))
        return emit(capture.touch_point(sc, _confirm))
    if a.action == "demo":
        return emit(capture.record_demo(sc, a.object, _confirm, trial=a.trial, slot=a.slot))
    if a.action == "wristref":
        if not a.object or not a.pose:
            raise SystemExit("wristref 要给 --object 和 --pose")
        return emit(capture.wrist_reference(sc, a.object, a.pose, _confirm, shots=a.shots or capture.WRISTREF_SHOTS))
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
    if a.action == "park":
        # 本人 2026-12-10 要的：断电手扳回来、差一点没进停放位时，用命令走完最后一段（离停放位 500 计数以内，见 p2_launch.NEAR_PARK_TOL）。
        # 先只读一次、说清路线，确认之后带着这次的读数去走：确认之后机械臂被动过，启动器拒绝
        be = capture.backend(sc)
        plan = be.near_park()
        if a.dry_run or not plan.get("ok") or not plan.get("would_move"):
            return emit(dict(plan, dry_run=bool(a.dry_run)))
        q = (f"从 {plan['joints'][:5]} 按关节直线慢速走到停放位 {plan['park']}（不先抬高）：各关节要转 {plan['deg']} 度，"
             f"最多 {plan['max_diff']} 计数，约 {plan['seconds']} 秒。可以动吗？")
        if not _confirm(q):
            return emit(dict(ok=False, error="没有同意，机械臂没动", plan=plan))
        return emit(be.near_park(plan["joints"][:5]))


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
    p.add_argument("kind", choices=["recipes", "objects", "scenes", "rules", "strategy", "records", "wrong-object"])
    p.add_argument("--object")
    p.add_argument("--pose")
    p.add_argument("--run", help="wrong-object：运行编号 r_…")
    p.add_argument("--call", help="wrong-object：这次运行里有几次抓取时，指定是哪一次（c_…）")
    p.add_argument("--actual", help="wrong-object：实际夹到的物体（物体库的 id 或叫法）")
    p.add_argument("--why", help="wrong-object：依据，例如哪张照片里看到的")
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
    p = sub.add_parser("queue", help="按顺序抓放几个物体：rt queue 挂件 瓶子 药盒 杯子")
    p.add_argument("names", nargs="+", help="物体的叫法（物体库里的 id 或 names），按抓的顺序")
    p.add_argument("--verify", action="store_true", help="每件放下后拍照验证（默认不验证，结果写成\"做完了，没验证\"）")
    p.add_argument("--yes", action="store_true", help="不问（只给模拟 / 假硬件后端用；真机不接受）")
    p.add_argument("--speed", type=float, help="运送动作的速度倍率 0.3–1.0（1.0 = 项目二的原速；不给 = 它的默认 0.7）")
    p.add_argument("--keep-order", action="store_true", help="没找到的、放完复查还在原处的不挪到队尾，当场重来一次（原来的规矩）")
    p.add_argument("--allow-motion", action="store_true")
    p.set_defaults(fn=cmd_queue)
    p = sub.add_parser("ask", help="一句话 → 任务层排配方顺序 → 确认一次后按队列执行：rt ask \"先放挂件，再放药盒\"")
    p.add_argument("instruction")
    p.add_argument("--planner", default=os.environ.get("RT_TASK_PLANNER", "claude"), help="claude（默认，要 anthropic 包和凭据）| keyword（不联网的基线）")
    p.add_argument("--plan-only", action="store_true", help="只规划、打印，不执行（不碰硬件）")
    p.add_argument("--recovery", choices=["policy", "model"], default="policy",
                   help="一件失败、配方说交给任务层时谁来选：policy = 队列的规矩（默认）；model = 规划器（带验证器量的数）")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--yes", action="store_true", help="不问（只给模拟 / 假硬件后端用；真机不接受）")
    p.add_argument("--speed", type=float)
    p.add_argument("--keep-order", action="store_true", help="没找到的、放完复查还在原处的不挪到队尾，当场重来一次")
    p.add_argument("--allow-motion", action="store_true")
    p.set_defaults(fn=cmd_ask)
    p = sub.add_parser("skill")
    p.add_argument("name")
    p.add_argument("--allow-motion", action="store_true")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_skill)
    sub.add_parser("verify").set_defaults(fn=cmd_verify)
    p = sub.add_parser("capture")
    p.add_argument("action", choices=["status", "state", "fit", "label", "register", "empty", "photo", "touch", "demo", "view", "recover", "wristref", "park"])
    p.add_argument("--pose", help="wristref：物体的哪个摆法（物体库 poses 里的名字，例如 upright）")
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
    p.add_argument("--shots", type=int, help="photo：连着拍几张，每张之间语音提示换位置（默认 1）；wristref：摆几次瓶子（默认 3）")
    p.add_argument("--delay", type=float, default=5.0, help="语音提示之后等几秒再拍")
    p.add_argument("--allow-motion", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="只用于 park：读一次关节、说能不能走和怎么走，不走（和 state 一样会上力矩）")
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
