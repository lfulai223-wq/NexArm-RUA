"""技能：输入检查 → 安全门 → 后端执行 → 统一的结果信封。实现都很薄，物理动作在后端里。"""

from __future__ import annotations

from datetime import datetime, timezone

from .. import gate
from ..contracts import Outcome, Status, envelope, validate_inputs
from ..gate import Ctx
from ..obs import ObsTable


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _state(ctx: Ctx, args: dict) -> Outcome:
    a = ctx.backend.arm_state()
    return Outcome.ok(detail=a) if a.get("ok") else Outcome.fail("read_error", detail=a)


def _view(ctx: Ctx, args: dict) -> Outcome:
    return ctx.backend.view(args["region"])


def _locate(ctx: Ctx, args: dict) -> Outcome:
    ob = ctx.backend.observe(args["region"], [args["object"]])
    ev = {"images": [ob.image] if ob.image else []}
    if not ob.ok:
        return Outcome.fail(ob.error or "camera_error", retryable=False, evidence=ev, detail={"camera": ob.camera, **ob.detail})
    det = next((d for d in ob.detections if d.object == args["object"]), None)
    if det is None:
        return Outcome.fail("not_found", evidence=ev, detail={"camera": ob.camera, **ob.detail})
    handle = ctx.obs.add(dict(det.row(), image=ob.image, camera=ob.camera))
    return Outcome.ok(claims={"found": True}, evidence=ev,
                      detail={"_observations": [handle], "observation": ObsTable.public(ctx.obs.get(handle))})


def _pick(ctx: Ctx, args: dict) -> Outcome:
    row = ctx.obs.get(args["target"])
    out = ctx.backend.pick(row)
    if out.status is Status.succeeded:
        ctx.log.update_state(picked_from=row["region"], picked_object=row["object"])
    return out


def _place(ctx: Ctx, args: dict) -> Outcome:
    return ctx.backend.place(args["slot"], ctx.log.state().get("picked_from"), rest_at=args.get("rest_at"))


def _park(ctx: Ctx, args: dict) -> Outcome:
    return ctx.backend.park()


def _recover(ctx: Ctx, args: dict) -> Outcome:
    return ctx.backend.recover()


IMPL = {"state": _state, "view": _view, "locate": _locate, "pick": _pick, "place": _place, "park": _park, "recover": _recover}
_KIND = {"RegionId": "regions", "SlotId": "slots"}


def _unknown_names(ctx: Ctx, spec: dict, args: dict) -> list[str]:
    from .. import library

    errs = []
    for k, v in args.items():
        t = spec["inputs"][k]["type"]
        if t in _KIND and v not in ctx.scene[_KIND[t]]:
            errs.append(f"场景里没有 {v!r}")
        if t == "ObjectId":
            try:
                library.obj(v)
            except library.Missing:
                errs.append(f"物体库里没有 {v!r}")
    return errs


def run_skill(ctx: Ctx, name: str, args: dict, parent: str | None = None) -> dict:
    if name not in ctx.specs:
        raise SystemExit(f"没有技能 {name!r}：可用的有 {', '.join(ctx.specs)}")
    spec, log = ctx.specs[name], ctx.log
    call_id = log.new_call_id()
    log.event("skill_call", {"skill": name, "args": args, "backend": ctx.backend.name}, call_id, parent)
    t0 = _now()
    errs = validate_inputs(spec, args) or _unknown_names(ctx, spec, args)
    if errs:
        out = Outcome.refuse("bad_input", detail={"errors": errs})
    else:
        why = gate.check(ctx, spec, args, call_id)
        if why:
            out = Outcome.refuse(why)
        else:
            if spec["motion"]:
                log.update_state(motions=log.state().get("motions", 0) + 1)
            try:
                out = IMPL[name](ctx, args)
            except KeyboardInterrupt:
                out = Outcome(Status.cancelled, "interrupted")
    observations = out.detail.pop("_observations", [])
    if out.status in (Status.unknown, Status.cancelled):
        log.update_state(pending_unknown=True)
        log.event("fault", {"skill": name, "status": out.status.value, "reason": out.reason, "motion": out.motion}, call_id, parent)
    elif name == "recover" and out.status is Status.succeeded:
        log.update_state(pending_unknown=False)
    env = envelope(spec, call_id, out, observations, t0, _now())
    log.event("skill_result", env, call_id, parent)
    return env
