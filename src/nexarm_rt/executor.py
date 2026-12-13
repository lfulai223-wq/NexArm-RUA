"""配方执行器：确定性地按配方走技能、调验证器、按配方里的规则处理失败。

大模型不在这个循环里。它只在两处出现：开始前选配方；规则写着 ask_task_layer 时在给定的选项里选一个。
unknown / cancelled / 故障一律交给人（needs_operator），配方改不了这一条。
"""

from __future__ import annotations

from . import library
from .contracts import Status
from .gate import DEFAULT_MAX_MOTIONS, Ctx
from .skills import run_skill
from .verify import check_left_source, verify_goal

# done_unverified：配方的技能都做完了，但这次运行说好了不验证（例如 rt queue --no-verify）。它不是 succeeded：没有人、没有相机看过放没放成
FINAL = ("succeeded", "failed", "aborted", "done_unverified")
NO_STATE_CHANGE = ("motion_not_allowed",)      # 这类拒绝只是命令没带对开关，不算一次失败


def start(ctx: Ctx, recipe_id: str, verify: bool = True, max_attempts: int | None = None) -> dict:
    """verify=False：技能做完就结束，不调验证器，结果是 done_unverified。max_attempts：比配方写的更少的尝试次数上限（只能收紧）。"""
    r = library.recipe(recipe_id)
    errs = library.check_recipe(r, ctx.specs)
    if errs:
        raise SystemExit("配方没通过检查：\n  " + "\n  ".join(errs))
    st = library.recipe_status(recipe_id)
    if ctx.backend.real and st["status"] != "approved":
        raise SystemExit(f"真机只执行 approved 的配方；{recipe_id} 现在是 {st['status']}")
    ex = dict(recipe=recipe_id, hash=st["hash"], recipe_status=st["status"], cursor=0, attempt=1, bindings={},
              phase="running", last=None, verify=bool(verify),
              max_attempts=min(r["retry"]["max_attempts"], max_attempts) if max_attempts else r["retry"]["max_attempts"])
    ctx.log.update_state(exec=ex, max_motions=(r.get("budget") or {}).get("max_motions", DEFAULT_MAX_MOTIONS))
    ctx.log.event("executor", {"event": "start", **ex})
    return ex


def _save(ctx: Ctx, ex: dict, event: str, **detail) -> dict:
    ctx.log.update_state(exec=ex)
    ctx.log.event("executor", {"event": event, "phase": ex["phase"], "attempt": ex["attempt"], "cursor": ex["cursor"], **detail})
    return dict(phase=ex["phase"], attempt=ex["attempt"], cursor=ex["cursor"], event=event, **detail)


def _restart(ctx: Ctx, ex: dict, r: dict, why: str, by: str) -> dict:
    if ex["attempt"] >= ex.get("max_attempts", r["retry"]["max_attempts"]):
        ex["phase"] = "failed"
        return _save(ctx, ex, "attempts_exhausted", reason=why)
    ex.update(attempt=ex["attempt"] + 1, cursor=0, bindings={}, phase="running")
    return _save(ctx, ex, "restart", reason=why, by=by)


def _handle(ctx: Ctx, ex: dict, r: dict, reason: str, status: str, source: str) -> dict:
    ex["last"] = dict(reason=reason, status=status, source=source)
    if status in (Status.unknown.value, Status.cancelled.value) or reason in library.FORCED_OPERATOR + ("budget_exceeded", "pending_unknown"):
        action = "ask_operator"
    else:
        action = (r["retry"].get("on_failure") or {}).get(reason, "ask_task_layer")
    if action == "restart":
        return _restart(ctx, ex, r, reason, by="recipe")
    if action == "abort":
        ex["phase"] = "aborted"
        return _save(ctx, ex, "abort", reason=reason, by="recipe")
    if action == "ask_operator":
        ex["phase"] = "needs_operator"
        return _save(ctx, ex, "needs_operator", reason=reason, status=status, source=source)
    ex["phase"] = "needs_decision"
    return _save(ctx, ex, "needs_decision", reason=reason, source=source,
                 options=r["retry"].get("task_layer_options", ["restart", "abort"]))


def step(ctx: Ctx) -> dict:
    ex = ctx.log.state().get("exec")
    if not ex:
        raise SystemExit("这次运行还没有选配方：rt run start --recipe …")
    if ex["phase"] != "running":
        return dict(phase=ex["phase"], attempt=ex["attempt"], cursor=ex["cursor"], event="blocked" if ex["phase"] not in FINAL else "finished",
                    last=ex.get("last"))
    r = library.recipe(ex["recipe"])
    if library.recipe_hash(r) != ex["hash"]:
        ex["phase"] = "aborted"
        return _save(ctx, ex, "abort", reason="recipe_changed", by="executor")
    steps = r["steps"]
    if not ex.get("verify", True) and all(x["skill"] == "view" for x in steps[ex["cursor"]:]):
        # 不验证的运行：剩下的只有"去看一眼"（给验证器让出视野）就不做了。说清楚这是没验证，不是成功。
        # 结束之前在原地复查取物的区域（放完就停在它的拍照姿态，不动机械臂）：物体还在那里 = 没搬走，按失败处理，照常走重试规则
        chk = _check_source(ctx, ex, r, steps)
        if chk and chk["verdict"] == "still_there":
            return dict(_handle(ctx, ex, r, "still_at_source", "fail", "source_check"), source_check=chk["verdict"])
        ex["phase"] = "done_unverified"
        return _save(ctx, ex, "steps_done_unverified", source_check=chk and chk["verdict"])
    if ex["cursor"] < len(steps):
        s = dict(steps[ex["cursor"]])
        name, alias = s.pop("skill"), s.pop("as", None)
        args = {k: (ex["bindings"].get(v[1:], v) if isinstance(v, str) and v.startswith("$") else v) for k, v in s.items()}
        if name == "place" and not ex.get("verify", True) and "rest_at" not in args:
            # 不验证的运行：放完没人要看放置垫，就停在拍取物区域的姿态（下一件从这里直接去物体上方，放完复查也在这里拍），不绕到起始姿势再回来
            region = _pickup(steps)[0]
            if region:
                args["rest_at"] = region
        env = run_skill(ctx, name, args, parent=f"attempt_{ex['attempt']}")
        brief = dict(skill=name, call_id=env["call_id"], status=env["status"], reason=env["reason"], evidence=env["evidence"])
        if env["status"] == Status.succeeded.value:
            if alias:
                ex["bindings"][alias] = env["observations"][0]
            ex["cursor"] += 1
            return dict(_save(ctx, ex, "step_ok"), result=brief, next=_next_name(ex, steps))
        if env["reason"] in NO_STATE_CHANGE:
            return dict(phase=ex["phase"], attempt=ex["attempt"], cursor=ex["cursor"], event="refused", result=brief)
        return dict(_handle(ctx, ex, r, env["reason"], env["status"], "skill"), result=brief)
    verdict = verify_goal(r["goal"], ctx.backend, ctx.scene)
    ctx.log.event("verify", verdict, parent=f"attempt_{ex['attempt']}")
    if verdict["verdict"] == "pass":
        ex["phase"] = "succeeded"
        return dict(_save(ctx, ex, "goal_verified"), verify=verdict)
    return dict(_handle(ctx, ex, r, verdict["reason"], verdict["verdict"], "verify"), verify=verdict)


def _pickup(steps: list) -> tuple[str | None, str | None]:
    """配方从哪个区域拿东西（第一个 locate 的区域）、那次定位的结果绑在哪个名字上。"""
    loc = next((x for x in steps if x["skill"] == "locate"), None)
    return (loc["region"], loc.get("as")) if loc else (None, None)


def _check_source(ctx: Ctx, ex: dict, r: dict, steps: list) -> dict | None:
    """放完复查（verify.check_left_source）。记成 source_check 事件，不是 verify：它不说明放好了，抓取记录要分得开。
    抓之前定位的位置只用来记"被碰开了多远"，判断不用它（复查本身只看自己拍的这一张）。"""
    region, alias = _pickup(steps)
    if not region:
        return None
    chk = check_left_source(r["goal"], region, ctx.backend, ctx.scene)
    row = ctx.obs.get(ex["bindings"][alias]) if alias in ex["bindings"] else None
    before = row and {k: row["pose_px"][k] for k in ("x", "y")}
    moved = (round(((chk["found_px"]["x"] - before["x"]) ** 2 + (chk["found_px"]["y"] - before["y"]) ** 2) ** 0.5, 1)
             if before and chk.get("found_px") else None)
    ctx.log.event("source_check", dict(chk, before_px=before, moved_px=moved), parent=f"attempt_{ex['attempt']}")
    return chk


def _next_name(ex: dict, steps: list) -> str:
    return steps[ex["cursor"]]["skill"] if ex["cursor"] < len(steps) else "verify"


def run_all(ctx: Ctx, max_steps: int = 60, on_step=None) -> dict:
    """on_step(这一步的结果)：每走完一步叫一次（rt trial 用它在两步之间停下等人：做干扰、给验证之前的现场打标）。
    它只能看，不能改执行器的状态；下一步是验证时结果里 next = "verify"，验证那一步的结果里带 verify。"""
    out = {}
    for _ in range(max_steps):
        out = step(ctx)
        if on_step:
            on_step(out)
        if out["phase"] != "running" or out["event"] == "refused":
            break
    return out


def decide(ctx: Ctx, option: str, why: str | None, model: str | None, call: dict | None = None) -> dict:
    """任务层（大模型）在配方允许的选项里选一个。只有 needs_decision 时能用。call：这次模型调用的记录（耗时、token、实际答的模型、输入、原始输出）。"""
    ex = ctx.log.state()["exec"]
    r = library.recipe(ex["recipe"])
    options = r["retry"].get("task_layer_options", ["restart", "abort"])
    if ex["phase"] != "needs_decision":
        raise SystemExit(f"现在不需要任务层做决定（phase = {ex['phase']}）")
    if option not in options:
        raise SystemExit(f"只能选 {options} 之一")
    ctx.log.event("llm_call", {"purpose": "choose_recovery", "options": options, "choice": option, "why": why,
                               "model": model, "after": ex.get("last"), **({"call": call} if call else {})})
    if option == "abort":
        ex["phase"] = "aborted"
        return _save(ctx, ex, "abort", by="task_layer")
    return _restart(ctx, ex, r, (ex.get("last") or {}).get("reason", "?"), by="task_layer")


def policy_decide(ctx: Ctx, option: str, policy: str) -> dict:
    """needs_decision 时由一条写死的规矩来选（rt queue：重来过就放弃）。和 decide 一样只能在配方允许的选项里选；记成 executor 事件，不冒充大模型。"""
    ex = ctx.log.state()["exec"]
    r = library.recipe(ex["recipe"])
    if ex["phase"] != "needs_decision" or option not in r["retry"].get("task_layer_options", ["restart", "abort"]):
        raise SystemExit(f"现在不能按规矩选 {option}（phase = {ex['phase']}）")
    if option == "abort":
        ex["phase"] = "aborted"
        return _save(ctx, ex, "abort", by="policy", policy=policy, reason=(ex.get("last") or {}).get("reason"))
    return _restart(ctx, ex, r, (ex.get("last") or {}).get("reason", "?"), by="policy")


def operator_resume(ctx: Ctx, action: str, note: str) -> dict:
    """人处理完现场后放行。只有 needs_operator 时能用；这条命令不在任务层的允许列表里。"""
    ex = ctx.log.state()["exec"]
    if ex["phase"] != "needs_operator":
        raise SystemExit(f"现在不需要人放行（phase = {ex['phase']}）")
    ctx.log.event("operator", {"action": action, "note": note, "after": ex.get("last")})
    if action == "abort":
        ex["phase"] = "aborted"
        return _save(ctx, ex, "abort", by="operator")
    return _restart(ctx, ex, library.recipe(ex["recipe"]), (ex.get("last") or {}).get("reason", "?"), by="operator")
