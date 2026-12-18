"""`rt`：任务层能碰的唯一入口。每条命令打印一行 JSON。没有任何参数能装坐标或关节角。

    rt skills                         技能契约
    rt lib recipes|objects|scenes     库里有什么
    rt recipe check|status|dry-run|approve ID
    rt run start --recipe ID --instruction "…"    开始一次运行
    rt run next | all | status | decide OPTION | stop | resume ACTION
    rt queue 名字 名字 …               按顺序抓放几个物体（确认一次）
    rt ask "一句话" [--plan-only]      任务层（大模型）把一句话排成配方顺序，再按 rt queue 执行
    rt bridge open|close|status|stop|clear   A 组评测的桥接，本人这一侧：开 / 关评测时段、放 / 撤停止文件（agent 那一侧是 python -m nexarm_rt.bridge）
    rt trial make|card|status|run|void|look   评测试验：由种子生成规格、看试验卡、看进度、跑一次（验证打开，到点提示人做干扰和打标）、
                                      把被打断的一次标作废、不动机械臂看一眼起点区里每件认不认得出（定格子用）
    rt skill NAME [--key value …]     在当前运行里单独调一个技能
    rt verify                         对当前运行的配方目标单独验证一次
    rt log [RUN_ID]                   一次运行的统计
    rt recipe clone ID --object OBJ   照一份已有配方给新物体起一份草稿（要重新空跑、重新批准）
    rt capture status | state         采集进度 / 机械臂现在的姿态
    rt capture register --object OBJ [--name 叫法]   一气呵成：起点区 3 张、放置垫 3 张，全程语音，开头问一次（会动）
    rt capture empty --region R       拍空桌面：先到拍照姿态（要动就先问），语音提示，再拍
    rt capture photo --object OBJ [--shots N]   拍物体照片登记外观（1–3 张），流程同上
    rt capture touch                  量一个点"抓取位到桌面"的差量（会动，逐条确认，方向键往下点）
    rt capture demo --object OBJ      录一条遥操作示范（会动）；登记过外观的物体没定位到就不录
    rt capture fit --object OBJ [--out-of-range clamp|give_up --why "…"]   示范 → 抓放参数（不碰硬件）；高度出了启动器的范围时由本人选，
                                      终端里当场问，没有终端要带 --out-of-range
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
from datetime import datetime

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
    decider = tasklayer.recovery_decider(planner) if a.recovery == "model" else None
    emit(queue.run(None, name, items=queue.items_for_recipes(rec["out"]["recipes"]), plan=rec, decider=decider, **_queue_hooks(a, name, real)))


def cmd_trial(a) -> None:
    """评测试验（docs/eval-plan.md）。make / card / status 不碰硬件；run 在真机上和 rt queue 一样只由本人在自己的终端里跑。"""
    from . import trial

    if a.action == "make":
        if not (a.id and a.seed is not None and a.objects and a.cells and a.out):
            raise SystemExit("make 要给 --id、--seed、--objects、--cells、--out")
        types = [t for t in a.types.split(",") for _ in range(a.per_type)]
        try:
            runner = None
            if a.external or a.external_cwd:
                if not (a.external and a.external_cwd):
                    raise SystemExit("外部运行器要 --external（命令）和 --external-cwd（在哪个目录里跑）一起给")
                runner = dict(kind="external", command=a.external.split(), cwd=a.external_cwd, timeout_s=a.external_timeout)
            spec = trial.make_spec(a.id, a.seed, a.objects, a.cells, types, pose_object=a.pose_object, task=a.task, runner=runner,
                                   planner=a.planner, recovery=a.recovery)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        errs = trial.check_spec(spec)
        if errs:
            raise SystemExit("生成的规格没通过检查：\n  " + "\n  ".join(errs))
        out = config.REPO / a.out if not os.path.isabs(a.out) else type(config.REPO)(a.out)
        if out.exists() and not a.replace:
            raise SystemExit(f"{out} 已经有了。规格是预先登记的一部分，不随手重生成；确实要换，加 --replace")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(spec, ensure_ascii=False, indent=1) + "\n")
        return emit(dict(ok=True, file=str(out), id=spec["id"], seed=spec["seed"], planner=spec.get("planner"), recovery=spec.get("recovery"),
                         trials=[(t["id"], t["disturbance"]["type"]) for t in spec["trials"]]))
    if not a.spec:
        raise SystemExit(f"{a.action} 要给 --spec 规格文件")
    spec = trial.load_spec(a.spec)
    if a.action == "card":
        rows = [trial.trial_row(spec, a.trial)] if a.trial else spec["trials"]
        for row in rows:
            print(trial.card(spec, row) + "\n", file=sys.stderr)
        return emit(dict(ok=True, spec=spec["id"], trials=[r["id"] for r in rows]))
    if a.action == "status":
        # 只看一个后端的记录（默认真机 p2，和汇总脚本一样）：在模拟后端上排练过的记录在同一个目录里，不能算成"跑过了"
        done, every = trial.done_trials(spec, a.backend), trial.done_trials(spec)
        bad = trial.unreadable_records(spec)
        keys = ("started", "strict", "void", "stopped", "placed", "expected_placed")
        # 进度是按"一组条件"看的：记录的身份是（试验编号，condition_id）。默认看这份规格现在跑会落在的那一组；
        # 别的组（换过规划器、恢复方式、验证器或定位器版本，或者是没记条件的旧记录）不算"跑过了"，在 arms 里各列各的，--condition 看那一组
        now = trial.condition_brief(trial.planned_conditions(spec))
        cid = a.condition or now["condition_id"]

        def first(sums: list) -> dict | None:
            return next((s for s in sums if s.get("started") and not s.get("void")), None)     # 算数的那一条：第一条开始了、没作废的

        rows, ours = [], {}
        for t in spec["trials"]:
            recs = [json.loads((trial.record_dir(spec["id"]) / n).read_text()) for n in done[t["id"]]]
            # 和汇总脚本同一条规矩：种子、试验卡和这份规格不一样的记录不算（原来这里照算，"跑过了几次"会比汇总里算数的多）
            ours[t["id"]] = [r for r in recs if trial.record_mismatch(spec, r) is None]
            sums = [r["summary"] for r in ours[t["id"]] if trial.record_mismatch(spec, r, cid) is None]
            counted = first(sums)
            rows.append(dict(trial=t["id"], disturbance=t["disturbance"]["type"], records=len(sums),
                             other_backends=len([n for n in every[t["id"]] if n not in bad]) - len(recs), other_spec=len(recs) - len(ours[t["id"]]),
                             other_conditions=len(ours[t["id"]]) - len(sums), unreadable=[n for n in bad if n.startswith(t["id"] + "_")],
                             counted=counted and {k: counted.get(k) for k in keys}, last=sums[-1] and {k: sums[-1].get(k) for k in keys} if sums else None))
        arms = [dict(arm, current=arm["condition_id"] == now["condition_id"],
                     done=sum(bool(first([r["summary"] for r in recs if trial.record_condition_id(r) == arm["condition_id"]])) for recs in ours.values()))
                for arm in trial.arms([r for recs in ours.values() for r in recs])]
        if a.condition and a.condition not in {arm["condition_id"] for arm in arms} | {now["condition_id"]}:
            raise SystemExit(f"没有条件 {a.condition} 的记录。有的：{' '.join(arm['condition_id'] for arm in arms) or '（还没有记录）'}；现在这一组是 {now['condition_id']}")
        if bad:
            print(f"这些记录文件读不出来（不完整？），没有算进去，要人看一下：{' '.join(bad)}", file=sys.stderr)
        others = [arm for arm in arms if arm["condition_id"] != cid]
        if others:
            print("这份规格名下还有别的条件的记录，不算进这一组的进度（每组单独算，不合并）：\n"
                  + "\n".join(f"  {arm['condition_id']}  {arm['planner']}（{arm['model']}），恢复 {arm['recovery']}"
                              + ("，旧记录" if arm["legacy"] else "") + ("，现在这一组" if arm["current"] else "")
                              + f"：{arm['done']}/{len(rows)}；看它：--condition {arm['condition_id']}" for arm in others), file=sys.stderr)
        return emit(dict(spec=spec["id"], backend=a.backend, condition=dict(next((arm for arm in arms if arm["condition_id"] == cid), now),
                                                                          current=cid == now["condition_id"]),
                         done=sum(bool(r["counted"]) for r in rows), of=len(rows), unreadable=bad, arms=arms, trials=rows))
    if a.action == "look":
        # 只拍照、读姿态，不动机械臂。真机上照样要本人放行（硬规则 1），不要 --allow-motion
        name = config.backend_name()
        if name == "mock":
            trial.mock_env(a.trial or "look", spec.get("mock_scenario"))
        d = trial.record_dir(spec["id"]) / "backend"
        d.mkdir(parents=True, exist_ok=True)
        sc = library.scene(spec["scene"])
        out = trial.look(spec, trial.trial_row(spec, a.trial) if a.trial else None, get_backend(name, d, sc), sc)
        for r in out.get("objects") or []:
            print(f"  {(r['cell'] or '-') + ' 格':<5} {r['name']:<6} " + (f"没找到（{r['why_not']}）" if not r["found"] else
                  f"中心 {r['center']}" + ("" if r["reachable"] else "，够不着") + (f"，认成 {r['pose']}" if r["pose"] else "")
                  + ("，和试验卡不一样" if r["pose_ok"] is False else "")), file=sys.stderr)
        return emit(out)
    if not a.trial:
        raise SystemExit(f"{a.action} 要给 --trial 试验编号")
    if a.action == "void":
        return emit(dict(ok=True, backend=a.backend, **trial.mark_void(spec, a.trial, a.why or "", a.backend)))
    name = config.backend_name()
    real = config.is_real(name)
    if real and not a.allow_motion:
        raise SystemExit("真机上跑试验要带 --allow-motion，并且在本人自己的终端里跑")
    if real and not sys.stdin.isatty():
        raise SystemExit("真机上的试验必须有人在终端里：要摆物体、打标、做干扰")
    if a.allow_dirty and real:
        raise SystemExit("真机试验不接受 --allow-dirty：要从干净的提交跑")
    if a.speed is not None:
        if not 0.3 <= a.speed <= 1.0:
            raise SystemExit(f"--speed {a.speed} 不在 0.3–1.0 之间（1.0 是项目二的原速，不能更快）")
        os.environ["AGENT_SPEED_K"] = str(a.speed)
    if name == "mock":
        trial.mock_env(a.trial, spec.get("mock_scenario"))
    hooks = _queue_hooks(argparse.Namespace(allow_motion=a.allow_motion, verify=True, yes=False, keep_order=True), name, real)
    d = trial.record_dir(spec["id"]) / "backend"
    d.mkdir(parents=True, exist_ok=True)
    be = get_backend(name, d, library.scene(spec["scene"]))
    def piped(kind, text, info) -> str:
        """假硬件上从管道里读答案（测试、排练）。读完了就停：readline 在文件尾返回空串，和"直接回车"分不开，带选项的问题会一直问下去。"""
        line = sys.stdin.readline()
        if line == "":
            raise SystemExit(f"答案用完了（问到：{kind}）")
        return line

    human = trial.Human(reader=None if real or sys.stdin.isatty() else piped, say=be.say)
    out = trial.run_trial(spec, a.trial, name, hooks["make_ctx"], human, be, on_final=hooks["on_final"], preflight=hooks["preflight"],
                          allow_dirty=a.allow_dirty)
    sm = out["summary"]
    if out.get("closed") is False:
        print(f"试验 {a.trial} 被打断了，记成一次没成的试验。确实是设备故障的话：rt trial void --spec {a.spec} --trial {a.trial} --why \"…\"\n"
              "机械臂可能停在半路：先 rt capture state 看姿态。", file=sys.stderr)
    print(f"试验 {a.trial}：" + ("没开始" if not sm.get("started") else ("作废" if sm["void"] else "成功（严格）" if sm["strict"] else "没成")
                               + f"，放好 {sm['placed']}/{sm['expected_placed']}，没过的检查 {[k for k, v in sm['checks'].items() if not v]}")
          + f"；记录 {out['file']}", file=sys.stderr)
    emit(dict(ok=True, trial=a.trial, file=out["file"], stopped=out.get("stopped"), condition_id=out.get("condition_id"),
              summary={k: v for k, v in sm.items() if k != "objects"}))


def cmd_bridge(a) -> None:
    """A 组评测的桥接，本人这一侧：开 / 关评测时段、放 / 撤停止文件、看状态。agent 那一侧是 python -m nexarm_rt.bridge，不在这里。"""
    from . import bridge

    if a.action in ("open", "clear") and not sys.stdin.isatty():
        raise SystemExit(f"rt bridge {a.action} 只由本人在自己的终端里跑（开评测时段、撤停止文件都是本人的决定）")
    if a.action == "open":
        if a.minutes is None:
            raise SystemExit("open 要给 --minutes（这个时段开多久）")
        lim = bridge.limits(real=True)
        if lim["max_delta"] is None and not lim["unlimited"]:
            raise SystemExit("machine.yaml 的 bridge.max_delta_counts 还是 null：每条命令的关节变化量上限没定，桥接在真机上什么都不会动。先定这个数")
        s = bridge.open_session(a.minutes, a.note or "")
        return emit(dict(ok=True, session=s["id"], until=s["until_text"], speed=lim["speed"], max_delta="unlimited" if lim["unlimited"] else lim["max_delta"], stop_file=str(bridge.stop_file()),
                         repo=str(config.REPO), note="A 组目录的 ./nxb 要是从这份检出建的（它的 MANIFEST.json 里的 repo），不然它看不到这个时段"))
    if a.action == "close":
        return emit(dict(ok=True, **bridge.close_session()))
    if a.action == "stop":
        bridge.bridge_dir().mkdir(parents=True, exist_ok=True)
        bridge.stop_file().write_text(datetime.now().isoformat(timespec="seconds"))
        return emit(dict(ok=True, stop_file=str(bridge.stop_file()),
                         note="桥接不再发会动的命令；正在走的一条（move、park、张爪、合爪）在下一个周期停在当前读数，最多几十毫秒。撤掉：rt bridge clear"))
    if a.action == "clear":
        bridge.stop_file().unlink(missing_ok=True)
        # 试验运行器被杀以后留下的登记也在这里撤（登记的进程还在的不动：那次试验还在跑）
        lease = bridge.lease_state()
        return emit(dict(ok=True, stop_file=None, runner_lease="removed" if bridge.drop_lease(only_dead=True) else "kept" if lease["held"] else None,
                         note="上一次试验的脚本要是还有进程留着，它们带的是那次试验的记号，发的命令仍然被拒绝（trial_over）；要清干净就把它们杀掉"))
    try:
        lim = dict(limits=bridge.limits(real=True))
    except SystemExit as e:
        # machine.yaml 写错了的时候也要看得到时段和停止文件：这是改文件时唯一能查状态的命令
        lim = dict(limits=None, limits_error=str(e.code))
    emit(dict(ok=True, session=bridge.session_state(), stop_file=bridge.stop_file().exists(), runner_lease=bridge.lease_state(), **lim, repo=str(config.REPO),
              log=str(bridge.bridge_dir() / "commands.jsonl")))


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


def _fit_decider(a):
    """rt capture fit：高度出了启动器的范围时怎么问本人（本人 2026-12-18 定："每次由我决定"）。
    命令行给了 --out-of-range 就不问；终端里用试验那一套问法（先丢掉已经敲进去的键，直接回车不算，答错了再问）；没有终端返回 None，fit 什么都不写。"""
    if a.out_of_range is not None or not sys.stdin.isatty():
        return None

    def decide(text: str, choices: tuple) -> str | None:
        from . import trial          # 真要问的时候才 import（它带着队列、任务层、验证器）；高度在范围里的 fit 用不着

        try:
            return trial.Human().ask("fit_k_out_of_range", text, choices=choices, object=a.object)
        except KeyboardInterrupt:
            return None              # Ctrl-C：没选，fit 什么都不写

    return decide


def cmd_capture(a) -> None:
    if a.slot is not None:
        raise SystemExit("--slot 槽位示教尚未实现，未开始采集。普通物体示范请省略 --slot。")
    if a.action != "fit" and (a.out_of_range is not None or a.why is not None):
        raise SystemExit("--out-of-range、--why 只用于 rt capture fit")
    from . import capture       # 采集才用得到 OpenCV 和适配器，别的命令不付这个启动时间

    confirm = _confirm
    if a.yes:                   # Claude 代跑：没有终端可问，由 Claude Code 的权限确认代替
        confirm = lambda q: (print(f"[--yes] {q}", file=sys.stderr), True)[1]       # noqa: E731
    sc = library.scene(a.scene)
    real = config.backend_name() in config.REAL_BACKENDS
    if a.dry_run and a.action != "park":
        raise SystemExit(f"--dry-run 现在只有 park 用得上：{a.action} 加了也照样会动，所以不收")
    moving = a.action in ("touch", "demo", "recover", "view", "register", "wristref", "open") or (a.action == "park" and not a.dry_run)
    if moving and real and not a.allow_motion:
        raise SystemExit("真机上会动的采集命令要带 --allow-motion，并且在本人自己的终端里跑（每条动作都会再问一次）")
    if a.action == "wristref" and real and a.yes:
        raise SystemExit("wristref 要本人摆瓶子、摆好了再确认：真机上不接受 --yes，在自己的终端里跑")
    if real and a.yes:
        from . import bridge

        if bridge.session_state()["open"]:
            # A 组（裸 agent）的会话里带着硬件开关：--yes 是"调用方已经确认过"，评测时段里没有这样的调用方。它只该走 ./nxb
            raise SystemExit("A 组的评测时段开着（rt bridge status）：这个仓库的命令在真机上不接受 --yes，要动由本人在终端里逐条确认；时段关了再用")
    ask = confirm if (not real or a.allow_motion) else None      # 拍照前要不要先挪机械臂：真机上没带 --allow-motion 就不许挪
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
        return emit(capture.fit_demo(sc, a.object, out_of_range=a.out_of_range, why=a.why, decide=_fit_decider(a)))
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
            return emit(capture.touch_auto(sc, a.point, confirm))
        return emit(capture.touch_point(sc, confirm))
    if a.action == "demo":
        return emit(capture.record_demo(sc, a.object, confirm, trial=a.trial))
    if a.action == "wristref":
        if not a.object or not a.pose:
            raise SystemExit("wristref 要给 --object 和 --pose")
        return emit(capture.wrist_reference(sc, a.object, a.pose, confirm, shots=a.shots or capture.WRISTREF_SHOTS))
    if a.action == "view":
        if not a.region:
            raise SystemExit("view 要给 --region")
        pose = sc["regions"][a.region]["view_pose"]
        if not confirm(f"去 {pose} 姿态，让出 {a.region} 区域（项目二命令 park{' → start' if pose == 'start' else ''}）。可以动吗？"):
            return emit(dict(ok=False, error="没有同意，机械臂没动"))
        out = capture.backend(sc).view(a.region)
        return emit(dict(ok=out.status.value == "succeeded", status=out.status.value, reason=out.reason, detail=out.detail))
    if a.action == "open":
        return emit(capture.open_gripper(sc, confirm))
    if a.action == "recover":
        if not confirm("抬高再回停放位（项目二命令 recover）。可以动吗？"):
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
             f"最多 {plan['max_diff']} 计数，约 {plan['seconds']} 秒。" + (plan["gripper_note"] + "。" if plan.get("gripper_note") else "") + "可以动吗？")
        if not confirm(q):
            return emit(dict(ok=False, error="没有同意，机械臂没动", plan=plan))
        try:
            return emit(be.near_park(plan["joints"][:5]))
        except KeyboardInterrupt:
            # 走到一半被 Ctrl-C 打断：启动器那边已经停下、保持力矩。这里说清楚可能动过，不留一屏回溯
            emit(dict(ok=False, moved="unknown", error="被 Ctrl-C 打断。机械臂可能已经动过、停在半路：先 rt capture state 看姿态", plan=plan))
            raise SystemExit(130) from None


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
    p.add_argument("--verify", action=argparse.BooleanOptionalAction, default=None, help="放下后验证垫面（单件默认开，多件默认关）")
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
    p.add_argument("--verify", action=argparse.BooleanOptionalAction, default=None, help="放下后验证垫面（单件默认开，多件默认关）")
    p.add_argument("--yes", action="store_true", help="不问（只给模拟 / 假硬件后端用；真机不接受）")
    p.add_argument("--speed", type=float)
    p.add_argument("--keep-order", action="store_true", help="没找到的、放完复查还在原处的不挪到队尾，当场重来一次")
    p.add_argument("--allow-motion", action="store_true")
    p.set_defaults(fn=cmd_ask)
    p = sub.add_parser("trial", help="评测试验：rt trial run --spec evals/…/spec.json --trial t01")
    p.add_argument("action", choices=["make", "card", "status", "run", "void", "look"])
    p.add_argument("--spec", help="规格文件（rt trial make 生成的）")
    p.add_argument("--trial", help="试验编号，例如 t01")
    p.add_argument("--id", help="make：规格的名字")
    p.add_argument("--seed", type=int, help="make：随机种子")
    p.add_argument("--objects", nargs="+", help="make：物体库里的 id")
    p.add_argument("--cells", nargs="+", help="make：起点区格子的名字（位置另记在预先登记文件里）")
    p.add_argument("--types", default="D0,D1,D2,D3,D4", help="make：干扰类型，逗号隔开")
    p.add_argument("--per-type", type=int, default=2, help="make：每种干扰几次试验")
    p.add_argument("--pose-object", help="make：摆法随机的那件物体（D1 换的也是它）")
    p.add_argument("--task", default="T1", help="make：任务的名字（只是记录）")
    p.add_argument("--planner", default="keyword", help="make：这一组用哪个规划器（keyword 默认，不联网 | claude | deepseek：要凭据、花钱）；写进规格")
    p.add_argument("--recovery", choices=["policy", "model"], default="policy",
                   help="make：一件失败、配方说交给任务层时谁来选：policy = 固定规矩（默认）；model = 规划器（要配模型规划器）；写进规格")
    p.add_argument("--condition", help="status：看哪一组条件的进度（condition_id）；不给 = 这份规格现在跑会落在的那一组")
    p.add_argument("--external", help="make：不走这个仓库的任务层和队列，每次试验跑这条命令（A 组冻结的脚本，例如 ./run_task.sh）")
    p.add_argument("--external-cwd", help="make：那条命令在哪个目录里跑（A 组的工作目录）")
    p.add_argument("--external-timeout", type=float, default=300.0, help="make：那条命令每次最多跑几秒（方案里 T0 每次限时 5 分钟）")
    p.add_argument("--out", help="make：写到哪（相对仓库根目录）")
    p.add_argument("--replace", action="store_true", help="make：覆盖已有的规格文件")
    p.add_argument("--why", help="void：作废的原因（什么设备故障）")
    p.add_argument("--backend", default="p2", help="status / void：看哪个后端的记录（默认真机 p2；排练的记录用 mock 或 p2fake）")
    p.add_argument("--speed", type=float, help="run：运送动作的速度倍率 0.3–1.0（不给 = 项目二的默认 0.7）")
    p.add_argument("--allow-dirty", action="store_true", help="run：代码有没提交的改动也跑（真机不接受）")
    p.add_argument("--allow-motion", action="store_true")
    p.set_defaults(fn=cmd_trial)
    p = sub.add_parser("bridge", help="A 组评测的桥接（本人这一侧）：rt bridge open --minutes 90")
    p.add_argument("action", choices=["open", "close", "status", "stop", "clear"])
    p.add_argument("--minutes", type=float, help="open：评测时段开多久")
    p.add_argument("--note", help="open：这个时段做什么（记进日志）")
    p.set_defaults(fn=cmd_bridge)
    p = sub.add_parser("skill")
    p.add_argument("name")
    p.add_argument("--allow-motion", action="store_true")
    p.add_argument("args", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_skill)
    sub.add_parser("verify").set_defaults(fn=cmd_verify)
    p = sub.add_parser("capture")
    p.add_argument("action", choices=["status", "state", "fit", "label", "register", "empty", "photo", "touch", "demo", "view", "recover", "wristref", "park", "open"])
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
    p.add_argument("--slot", help="预留的槽位示教参数，尚未实现，指定时会拒绝采集")
    p.add_argument("--trial", action="store_true", help="demo：试录，不写进库")
    p.add_argument("--out-of-range", choices=["clamp", "give_up"],
                   help="fit：算出的高度出了启动器的范围时本人选的办法（clamp 夹到边界 / give_up 放弃这件）；只在本人选过以后带。没出范围时不用")
    p.add_argument("--why", help="fit：和 --out-of-range 一起，记下为什么这么选")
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
