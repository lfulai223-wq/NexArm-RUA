"""一条命令按顺序抓放几个物体（rt queue）：先排好计划给人看，确认一次，然后一件接一件做完，最后汇总。

每一件是一次普通的运行（自己的 runs/<run_id>/，走同一个执行器、同一道安全门），这里只管：名字 → 配方、要不要开始、一件结束后怎么办。
规矩（本人 2026-12-07 定）：
- 开头看完计划确认一次，之后整个队列不再问。真机上这一问必须在终端里答，没有 --yes。
- 一件最多试 2 次（自动重来 1 次），还不行就跳过，接着做下一件。
- 没找到（not_found）的那一件不马上重拍，挪到队尾，等别的做完再试（本人 2026-12-07 定的"连成一块时调顺序"）：
  挨着的两件做差后会连成一块、谁都对不上，先把能找到的那件搬走，剩下的就分开了。重试的次数算在 2 次里；--keep-order 关掉。
- 单件默认验证，多件共用垫面默认只查源区。--verify 和 --no-verify 显式选择。
  不验证时放完停在拍起点区的姿态，原地复查一次起点区（不动机械臂，约 2–3 秒）：物体还在 = 没搬走（夹空了却判成夹住），
  算一次失败（still_at_source），和没找到一样挪到队尾再试（本人 2026-12-07 要的"当场发现，按两次规则重来"）。
- 需要人处理的情况（相机被碰、运动故障、途中掉了、结果不明）照旧停下整个队列，不跳过。
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime

from . import config, executor, library
from .runlog import RunLog

MAX_ATTEMPTS = 2            # 一件最多试几次（本人定："自动重来最多 1 次"）
# 这几种失败不当场重来，挪到队尾：都是"和旁边的东西连成一块"时会出的事，先搬走别的，再来就分开了。
# not_found：认不出（本人 2026-12-07 定）。still_at_source：放完复查它还在起点区——12-07 真机三次都是挂件和瓶子连成一块、
# 中心被拉偏、夹空了（03:27、03:33、20:42），当场重来看到的还是同一块
DEFER_REASONS = ("not_found", "still_at_source")


def speed_k() -> float | None:
    """这次用的运送速度倍率（交给项目二的 AGENT_SPEED_K）。None = 没设，项目二用它的默认 0.7。记进汇总和每次运行：用时只有同一个倍率下才能比。"""
    v = os.environ.get("AGENT_SPEED_K")
    return float(v) if v else None
RESULT_TEXT = {"succeeded": "放好了，验证通过", "done_unverified": "做完了，没验证", "failed": "没成（试满了）", "aborted": "跳过",
               "deferred": "挪到队尾再试",
               "needs_operator": "停下等人处理", "not_run": "没跑"}


def resolve(names: list[str]) -> list[dict]:
    """命令行给的叫法 → 物体和配方。叫法要和物体库里的 id 或 names 完全一样；配方取"从起点区找这个物体、目标也是它"的那一份。"""
    objs = {oid: library.obj(oid) for oid in library.list_ids("objects")}
    recipes = [library.recipe(rid) for rid in library.list_ids("recipes")]
    out, errs = [], []
    for name in names:
        hit = [oid for oid, od in objs.items() if name == oid or name in (od.get("names") or [])]
        if len(hit) != 1:
            known = "、".join(sorted({n for od in objs.values() for n in (od.get("names") or [])[:2]}))
            errs.append(f"{name!r}：" + ("物体库里没有这个叫法" if not hit else f"对上了几个物体 {hit}") + f"（认识的叫法例如：{known}）")
            continue
        oid = hit[0]
        rs = [r for r in recipes if (r.get("goal") or {}).get("object") == oid
              and any(s["skill"] == "locate" and s.get("object") == oid and s.get("region") == "start" for s in r["steps"])]
        if len(rs) != 1:
            errs.append(f"{name!r}（{oid}）：" + ("没有从起点区抓它的配方" if not rs else f"有几份配方 {[r['id'] for r in rs]}，不知道用哪份"))
            continue
        st = library.recipe_status(rs[0]["id"])
        out.append(dict(name=name, object=oid, recipe=rs[0]["id"], recipe_status=st["status"], slot=rs[0]["goal"].get("slot")))
    if errs:
        raise SystemExit("队列排不出来：\n  " + "\n  ".join(errs))
    return out


def blockers(items: list[dict], backend: str) -> list[str]:
    """开始之前就能看出来的问题。有一条就不开始。"""
    bad = []
    if config.is_real(backend):
        bad += [f"{it['name']}：配方 {it['recipe']} 还没批准（{it['recipe_status']}），真机不执行" for it in items if it["recipe_status"] != "approved"]
    cur = config.runs_dir() / "current"
    if cur.exists():
        last = RunLog(config.runs_dir() / cur.read_text().strip())
        if last.dir.exists() and (last.state().get("exec") or {}).get("phase") == "needs_operator" and last.meta()["backend"] == backend:
            why = ((last.state().get("exec") or {}).get("last") or {}).get("reason")
            env = "RT_ALLOW_HARDWARE=1 RT_BACKEND=p2 " if config.is_real(backend) else ""
            bad.append(f"上一次运行 {last.run_id} 还停在\"等人处理\"（原因 {why}）。先由本人处理，三步：\n"
                       f"      {env}.venv/bin/rt capture state                      # 看机械臂现在在哪\n"
                       f"      {env}.venv/bin/rt capture recover --allow-motion     # 不在起始 / 停靠姿态时，把它带回去\n"
                       f"      {env}.venv/bin/rt run resume abort --why \"原因\"     # 结束那次运行，然后重新排队")
    return bad


def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def describe(items: list[dict], backend: str, verify: bool, defer: bool = True) -> str:
    lines = [f"队列（后端 {backend}，{'验证' if verify else '不验证，放完停在拍起点区的姿态、原地复查起点区'}，每件最多试 {MAX_ATTEMPTS} 次"
             + ("，没找到的、放完复查还在原处的挪到队尾再试" if defer else "，按原顺序") + "）："]
    lines += [f"  {i}. {it['name']}  →  配方 {it['recipe']}（{it['recipe_status']}），放到 {it['slot']}" for i, it in enumerate(items, 1)]
    if len({it["slot"] for it in items}) < len(items):
        lines.append("  注意：几件放的是同一个位置。每放下一件要在下一件放下之前拿走，这里不检查垫子是不是空的。")
    return "\n".join(lines)


def items_for_recipes(recipe_ids: list[str]) -> list[dict]:
    """任务层给的配方 id → 队列的条目（和 resolve 的结果同一个样子）。"""
    out = []
    for rid in recipe_ids:
        r = library.recipe(rid)
        oid = r["goal"]["object"]
        out.append(dict(name=(library.obj(oid).get("names") or [oid])[0], object=oid, recipe=rid,
                        recipe_status=library.recipe_status(rid)["status"], slot=r["goal"].get("slot")))
    return out


def run_item(it: dict, backend: str, make_ctx, verify: bool, on_final=None, plan: dict | None = None, decider=None,
             max_attempts: int = MAX_ATTEMPTS, may_defer: bool = False, on_step=None, abort_on: tuple = ()) -> dict:
    """做一件。返回这一件的结果；phase 是 needs_operator 时调用方要停下整个队列。

    plan：任务层（rt ask）的规划记录，记进这次运行的 llm_call。decider：needs_decision 时由任务层选（不给就按规矩）。
    may_defer：没找到（或放完复查还在原处）时不在这里重来，结束这次运行、结果写 deferred，由调用方挪到队尾（还有次数才这样做）。
    on_step(这一件, 这一步的结果)：每走完一步叫一次（见 executor.run_all）。
    abort_on：因为这些原因停下等决定时不重来，直接结束这一件（rt trial 的最后复查：找不到 = 已经搬走了，不用再找一次）。
    """
    r = library.recipe(it["recipe"])
    log = RunLog.create(backend, r["scene"], instruction=plan["instruction"] if plan else f"queue: {it['name']}",
                        extra={"queue": True, "speed_k": speed_k(), **({"ask_file": plan.get("file")} if plan else {})})
    if plan:
        c = plan["call"]
        log.event("llm_call", {"purpose": "choose_recipe", "choice": it["recipe"], "position": it.get("pos"), "plan": plan["out"]["recipes"],
                               "planner": plan["planner"], "model": c.get("model"), "served_model": c.get("served_model"),
                               "plan_file": plan.get("file")})
    ctx = make_ctx(log)
    t0 = time.monotonic()
    executor.start(ctx, it["recipe"], verify=verify, max_attempts=max_attempts)
    out, deferred = {}, False
    last_verification = None
    for _ in range(200):
        out = executor.run_all(ctx, on_step=(lambda o: on_step(it, o)) if on_step else None)
        last_verification = out.get("verify")
        if out.get("event") == "refused":
            raise SystemExit(f"技能被拒绝，队列停下：{json.dumps(out, ensure_ascii=False)}")
        if out["phase"] != "needs_decision":
            break
        ex = log.state()["exec"]
        if may_defer and (ex.get("last") or {}).get("reason") in DEFER_REASONS and ex["attempt"] < ex["max_attempts"]:
            out = executor.policy_decide(ctx, "abort", "queue: try again after the other items")
            deferred = True
            break
        if (ex.get("last") or {}).get("reason") in (*abort_on, "placement_pose_off", "placement_pose_uncertain"):
            out = executor.policy_decide(ctx, "abort", f"queue: {ex['last']['reason']} ends this item here")
            break
        if decider is None:
            # 没有任务层时是一条规矩：还有次数就重来，没有就放弃这一件
            out = executor.policy_decide(ctx, "restart" if ex["attempt"] < ex["max_attempts"] else "abort", "queue: retry once then skip")
        else:
            options = r["retry"].get("task_layer_options", ["restart", "abort"])
            d = decider(ex, out, log.read_events(), options)
            call = dict(d["call"], input=d.get("input"), raw=d.get("raw"))
            if d["by"] == "task_layer":
                say(f"      任务层选 {d['option']}：{d['why']}")
                out = executor.decide(ctx, d["option"], d["why"], d["call"].get("model"), call=call)
            else:                   # 模型没给出有效答案：记下这次调用，按规矩选
                log.event("llm_call", {"purpose": "choose_recovery", "options": options, "choice": None, "problems": d["problems"], "call": call})
                say(f"      任务层没给出有效答案（{'；'.join(d['problems'])}），按规矩选 {d['option']}")
                out = executor.policy_decide(ctx, d["option"], "task layer gave no valid answer")
        if out["phase"] != "running":
            break
    ex = log.state()["exec"]
    if on_final and ex["phase"] in executor.FINAL:
        on_final()
    v = last_verification or {}
    m = v.get("measured") or {}
    return dict(name=it["name"], object=it["object"], recipe=it["recipe"], pos=it.get("pos"), run_id=log.run_id,
                phase="deferred" if deferred else ex["phase"], attempts=ex["attempt"],
                reason=(ex.get("last") or {}).get("reason") if ex["phase"] not in ("succeeded", "done_unverified") else None,
                verify=v.get("verdict"), along_mm=m.get("along_mm"), across_mm=m.get("across_mm"),
                source_check=_last_source_check(log), why=_last_why(log, ex) if ex["phase"] not in ("succeeded", "done_unverified") else None,
                seconds=round(time.monotonic() - t0, 1))


def _last_why(log: RunLog, ex: dict) -> str | None:
    """最后那次失败（汇总里打印的原因码那一次）技能自己给的说明，例如对正失败时机械臂走没走到。
    只看最后一个没成功的技能结果，原因码还得对得上；那次没写说明、或者最后的失败不是技能报的（例如放完复查），就是 None，
    不拿前一次尝试的说明顶上。"""
    last = ex.get("last") or {}
    if last.get("source") != "skill":
        return None
    got = [e["payload"] for e in log.read_events() if e["kind"] == "skill_result" and e["payload"].get("status") != "succeeded"]
    if not got or got[-1].get("reason") != last.get("reason"):
        return None
    return (got[-1].get("detail") or {}).get("why")


def _last_source_check(log: RunLog) -> str | None:
    """这一件最后一次放完复查的结论：left / still_there / uncertain；没复查过（没放下、要验证的运行）是 None。"""
    got = [e["payload"]["verdict"] for e in log.read_events() if e["kind"] == "source_check"]
    return got[-1] if got else None


def run(names: list[str] | None, backend: str, make_ctx, verify: bool | None, confirm, on_final=None,
        items: list[dict] | None = None, plan: dict | None = None, decider=None, defer: bool = True, preflight=None,
        on_step=None, after_item=None, may_start=None, abort_on: tuple = ()) -> dict:
    """names：命令行的叫法（rt queue）；或者直接给 items（rt ask：任务层排好的）。defer：没找到的挪到队尾再试。
    preflight(场景 id)：确认之后、第一件之前读一次机械臂，读不到返回原因（不开始），读到了返回 None。
    下面几个是 rt trial 用的，rt queue / rt ask 不给：
    on_step(这一件, 这一步的结果)、abort_on：见 run_item。after_item(这一件, 它的结果)：一件结束后叫一次（机械臂这时停着）。
    may_start(这一件)：每一件开始之前叫一次，返回原因 = 整个队列在这里停下（例如预算用完 budget_exhausted），剩下的写成没跑。"""
    items = items if items is not None else resolve(names)
    items = [dict(it, pos=i) for i, it in enumerate(items, 1)]
    if verify is None:
        # 连续多件共用同一垫面，未清走的上一件会污染下一次验证。trial 会显式开启并逐件清垫。
        verify = len(items) == 1
    bad = blockers(items, backend)
    say(describe(items, backend, verify, defer))
    if bad:
        raise SystemExit("不能开始：\n  " + "\n  ".join(bad))
    if not confirm("按这个顺序开始，中间不再问。可以吗？"):
        return dict(ok=False, started=False, reason="not_confirmed", plan=items)
    err = preflight(library.recipe(items[0]["recipe"])["scene"]) if preflight and items else None
    if err:
        # 真机 12-07 22:51、22:55：从臂的 USB 串口不在，每一件都在安全门被拒、跳过，0.3 秒走完一个队列，看不出是线的问题
        say(f"读不到机械臂，队列不开始：{err}\n"
            "  检查从臂的电源和 USB 线（串口按 USB 物理口区分，要插回原来那个口），再 rt capture state 看能不能读到。")
        return dict(ok=False, started=False, reason="arm_unreadable", error=err, plan=items)
    t0, results, stopped, pending = time.monotonic(), [], None, list(items)
    while pending:
        it = pending.pop(0)
        used = it.get("attempts_used", 0)
        why = may_start(it) if may_start else None
        if why:
            stopped = why
            pending.insert(0, it)
            say(f"队列在 {it['name']} 之前停下：{why}")
            break
        say(f"[{it['pos']}/{len(items)}] {it['name']}" + ("（挪到队尾后再试）" if used else "") + " …")
        try:
            res = run_item(it, backend, make_ctx, verify, on_final, plan=plan, decider=decider, max_attempts=MAX_ATTEMPTS - used,
                           may_defer=defer and not used and bool(pending), on_step=on_step, abort_on=abort_on)
        except KeyboardInterrupt:
            stopped = "interrupted"
            results.append(dict(name=it["name"], object=it["object"], recipe=it["recipe"], pos=it["pos"], phase="interrupted"))
            say("被 Ctrl-C 打断。机械臂可能停在半路：先 rt capture state 看姿态，再 rt capture recover。")
            break
        results.append(res)
        say(f"      {RESULT_TEXT.get(res['phase'], res['phase'])}" + (f"（{res['reason']}）" if res.get("reason") else "")
            + ({"left": "，复查：起点区已经没有它", "uncertain": "，复查没看清"}.get(res.get("source_check"), "")
               if res["phase"] == "done_unverified" else "")
            + f"，试了 {res['attempts']} 次，{res['seconds']} 秒"
            + (f"\n      原因：{res['why']}" if res.get("why") else ""))
        if after_item:
            after_item(it, res)
        if res["phase"] == "deferred":
            # 可能和旁边的东西连成了一块：先做别的，最后再找一次。用掉的次数带过去
            pending.append(dict(it, attempts_used=used + res["attempts"]))
            continue
        if res["phase"] == "needs_operator":
            stopped = "needs_operator"
            say("      要人处理，队列停下。处理完由本人 rt run resume restart / abort，剩下的重新排队。")
            break
    results += [dict(name=it["name"], object=it["object"], recipe=it["recipe"], pos=it["pos"], phase="not_run") for it in pending]
    out = dict(ok=stopped is None, started=True, backend=backend, verify=verify, stopped=stopped, seconds=round(time.monotonic() - t0, 1),
               recovery="policy" if decider is None else "task_layer", defer=defer, speed_k=speed_k(),
               **({"plan": {k: plan.get(k) for k in ("instruction", "planner", "file")} | {"model": plan["call"].get("model")}} if plan else {}),
               counts={k: sum(r["phase"] == k for r in results) for k in sorted({r["phase"] for r in results})}, items=results)
    path = config.runs_dir() / f"queue_{datetime.now():%Y%m%d_%H%M%S}_{results[0]["run_id"][-4:] if results and results[0].get("run_id") else "0000"}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    say("汇总：")
    for r in results:
        extra = f"  沿 {r['along_mm']} / 横 {r['across_mm']} mm" if r.get("along_mm") is not None else ""
        say(f"  {r['name']:<8} {RESULT_TEXT.get(r['phase'], r['phase'])}" + (f"（{r['reason']}）" if r.get("reason") else "")
            + (f"  {r['seconds']} 秒" if r.get("seconds") is not None else "") + extra)
    say(f"  合计 {out['seconds']} 秒；记录 {path}")
    return dict(out, summary_file=str(path))
