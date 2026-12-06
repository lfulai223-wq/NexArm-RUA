"""配方执行器：确定性地按配方走技能、调验证器、按配方里的规则处理失败。

大模型不在这个循环里。它只在两处出现：开始前选配方；规则写着 ask_task_layer 时在给定的选项里选一个。
unknown / cancelled / 故障一律交给人（needs_operator），配方改不了这一条。
"""

from __future__ import annotations

from . import library
from .contracts import Status
from .gate import DEFAULT_MAX_MOTIONS, Ctx
from .skills import run_skill
from .verify import verify_goal

FINAL = ("succeeded", "failed", "aborted")
NO_STATE_CHANGE = ("motion_not_allowed",)      # 这类拒绝只是命令没带对开关，不算一次失败


def start(ctx: Ctx, recipe_id: str) -> dict:
    r = library.recipe(recipe_id)
    errs = library.check_recipe(r, ctx.specs)
    if errs:
        raise SystemExit("配方没通过检查：\n  " + "\n  ".join(errs))
    st = library.recipe_status(recipe_id)
    if ctx.backend.real and st["status"] != "approved":
        raise SystemExit(f"真机只执行 approved 的配方；{recipe_id} 现在是 {st['status']}")
    ex = dict(recipe=recipe_id, hash=st["hash"], recipe_status=st["status"], cursor=0, attempt=1, bindings={},
              phase="running", last=None)
    ctx.log.update_state(exec=ex, max_motions=(r.get("budget") or {}).get("max_motions", DEFAULT_MAX_MOTIONS))
    ctx.log.event("executor", {"event": "start", **ex})
    return ex


def _save(ctx: Ctx, ex: dict, event: str, **detail) -> dict:
    ctx.log.update_state(exec=ex)
    ctx.log.event("executor", {"event": event, "phase": ex["phase"], "attempt": ex["attempt"], "cursor": ex["cursor"], **detail})
    return dict(phase=ex["phase"], attempt=ex["attempt"], cursor=ex["cursor"], event=event, **detail)


def _restart(ctx: Ctx, ex: dict, r: dict, why: str, by: str) -> dict:
    if ex["attempt"] >= r["retry"]["max_attempts"]:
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
    if ex["cursor"] < len(steps):
        s = dict(steps[ex["cursor"]])
        name, alias = s.pop("skill"), s.pop("as", None)
        args = {k: (ex["bindings"].get(v[1:], v) if isinstance(v, str) and v.startswith("$") else v) for k, v in s.items()}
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


def _next_name(ex: dict, steps: list) -> str:
    return steps[ex["cursor"]]["skill"] if ex["cursor"] < len(steps) else "verify"


def run_all(ctx: Ctx, max_steps: int = 60) -> dict:
    out = {}
    for _ in range(max_steps):
        out = step(ctx)
        if out["phase"] != "running" or out["event"] == "refused":
            break
    return out


def decide(ctx: Ctx, option: str, why: str | None, model: str | None) -> dict:
    """任务层（大模型）在配方允许的选项里选一个。只有 needs_decision 时能用。"""
    ex = ctx.log.state()["exec"]
    r = library.recipe(ex["recipe"])
    options = r["retry"].get("task_layer_options", ["restart", "abort"])
    if ex["phase"] != "needs_decision":
        raise SystemExit(f"现在不需要任务层做决定（phase = {ex['phase']}）")
    if option not in options:
        raise SystemExit(f"只能选 {options} 之一")
    ctx.log.event("llm_call", {"purpose": "choose_recovery", "options": options, "choice": option, "why": why,
                               "model": model, "after": ex.get("last")})
    if option == "abort":
        ex["phase"] = "aborted"
        return _save(ctx, ex, "abort", by="task_layer")
    return _restart(ctx, ex, r, (ex.get("last") or {}).get("reason", "?"), by="task_layer")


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
