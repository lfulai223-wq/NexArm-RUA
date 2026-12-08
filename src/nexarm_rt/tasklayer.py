"""任务层：一句话 → 按顺序做哪几份配方；一件失败时，在配方允许的选项里选一个。

大模型在这里只输出名字：配方 id 从库里列出来的清单里选，恢复办法从配方的 task_layer_options 里选。
它不输出坐标、关节、速度、力度。指令里有配方表达不了的部分（库里没有的物体、没有配方的去向、速度/位置要求……），
整句不执行，不"尽量做"。模型的输出先过 check_plan，过不了也不执行。
每次调用都记下：要的模型和实际答的模型、耗时、token、原始输出、库的哈希（库一变，模型看到的清单就变了）。

规划器接口一样，同一套评测（scripts/eval_task_layer.py）可以直接比：
- keyword：确定性基线。按物体叫法在句子里出现的先后排；不联网、不花钱。恢复时用队列原来的规矩（还有次数就重来）。
- claude：Anthropic API。要 anthropic 包（pip install -e '.[llm]'）和凭据；模型 id 由 RT_TASK_MODEL 给，默认 claude-opus-5-5。
- scripted：测试用，回放写好的输出。

这一层在执行器上面（和 queue 同一层），只 import library / config，不碰后端。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime

from . import config, library

MAX_ITEMS = 8                       # 一句话最多排几件；超过就不执行（队列本身不限，这是给模型输出的上限）
MAX_INSTRUCTION_CHARS = 300
DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "medium"           # Opus 5.5 的默认档；写明，评测记录里才有
FALLBACK_BETA = "server-side-fallback-2026-07-01"   # 模型因安全分类拒答时由服务端换模型重答；换了会记 fallback=True 和实际答的模型
KEYWORD_VERSION = "keyword-v1"
REGION_ZH = {"start": "起点区", "pad": "放置垫"}
RETURN_WORDS = ("放回", "拿回", "送回", "回起点", "回到起点", "back to the start")

# 执行器把失败交给任务层时带的原因码 → 一句话解释（给模型看，也给人看）
REASON_TEXT = {
    "not_found": "在起始区域的照片里没认出这个物体（可能不在、被挡住、或者和旁边的东西连成一块）",
    "object_missing": "放完之后，验证器在目标区域没找到这个物体",
    "placement_off": "物体在目标位置附近，但验证器量的偏差超出容差",
    "view_blocked": "验证时画面被挡住（机械臂或人手），没量成",
    "empty_grasp": "合爪后判断没夹到东西",
    "still_at_source": "放下的动作做完了，但复查时它还在起始区域：其实没夹住（合爪时判成了夹住），机械臂停在能看见起始区域的地方",
    "align_low_confidence": "手腕相机对正时认不准物体",
    "align_no_progress": "手腕相机对正几次都没变好",
    "align_limit": "对正要求的位置超出可达范围",
    "align_refused": "对正被安全检查拒绝",
    "wrist_ref_missing": "这个物体要按手腕参考画面对正，但还没拍参考画面，或者参考和物体库对不上（机械臂没动）",
    "stale_observation": "物体的观测太旧了",
    "camera_error": "相机读不到画面",
}
RECOVERY_TEXT = {
    "restart": "这份配方从第一步重做：回拍照姿态，在配方的起始区域重新找这个物体，再抓、再放",
    "abort": "放弃这一件（队列接着做下一件）",
}

PLAN_SYSTEM = """你是一台桌面机械臂的任务层，只做一件事：把操作者的一句话翻译成按顺序执行的配方清单。
每份配方是一次完整的抓放（从哪个区域拿哪个物体、放到哪里），机械臂怎么动由配方和执行器决定。
你只能从下面库里的配方 id 里选；你不输出坐标、角度、速度、力度。

输出三项：
- recipes：按操作者要的顺序列出配方 id。同一件说了几次就列几次。
- unsupported：指令里配方表达不了的部分，摘原话。例如库里没有的物体、没有配方的去向、位置/距离/速度/力度/姿势要求、和抓放无关的请求。
- clarify：说不清指的是哪个物体、或者顺序有不止一种合理理解时，写一句要问操作者的话；否则写空字符串。
unsupported 或 clarify 不为空时，这句话一件都不会执行；这时 recipes 仍写你的理解，留给人参考。

库（物体的 names 是操作者的叫法；material 是材质）：
{catalog}"""

RECOVERY_SYSTEM = """你是一台桌面机械臂的任务层。队列里的一件没做成，执行器停下来，等你在给定的选项里选一个：
{options}
用一句话说明理由。安全检查和尝试次数上限由代码管：你选了 restart 但次数已经用完，执行器会自己结束这一件。"""


# ---------- 模型看到的库 ----------

def catalog() -> dict:
    """模型能看到的全部：物体（id、叫法、材质）和配方（id、物体、从哪个区域拿、放到哪个区域、例句）。没有坐标，没有批准状态。"""
    objs = []
    for oid in library.list_ids("objects"):
        od = library.obj(oid)
        objs.append(dict(id=oid, names=[str(n) for n in od.get("names") or []],
                         material=library.MATERIALS.get(od.get("material"), od.get("material"))))
    recipes = []
    for rid in library.list_ids("recipes"):
        r = library.recipe(rid)
        goal = r.get("goal") or {}
        loc = next((s for s in r["steps"] if s["skill"] == "locate"), {})
        to_region = library.scene(r["scene"])["slots"].get(goal.get("slot"), {}).get("region")
        recipes.append(dict(id=rid, object=goal.get("object"), from_region=loc.get("region"), to_region=to_region,
                            what=f"从{REGION_ZH.get(loc.get('region'), loc.get('region'))}拿 {goal.get('object')}，放到{REGION_ZH.get(to_region, to_region)}",
                            says=[str(s) for s in r.get("says") or []]))
    return dict(objects=objs, recipes=recipes)


def catalog_hash(cat: dict) -> str:
    return hashlib.sha256(json.dumps(cat, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]


def plan_schema(cat: dict) -> dict:
    return {"type": "object",
            "properties": {"recipes": {"type": "array", "items": {"type": "string", "enum": [r["id"] for r in cat["recipes"]]}},
                           "unsupported": {"type": "array", "items": {"type": "string"}},
                           "clarify": {"type": "string"}},
            "required": ["recipes", "unsupported", "clarify"], "additionalProperties": False}


def recovery_schema(options: list[str]) -> dict:
    return {"type": "object", "properties": {"option": {"type": "string", "enum": list(options)}, "why": {"type": "string"}},
            "required": ["option", "why"], "additionalProperties": False}


# ---------- 输出检查（不信任何规划器，结构化输出也查一遍） ----------

def check_plan(out, cat: dict) -> list[str]:
    if not isinstance(out, dict):
        return ["输出不是 JSON 对象"]
    bad = []
    if set(out) != {"recipes", "unsupported", "clarify"}:
        bad.append(f"字段不对：{sorted(out)}")
    ids = {r["id"] for r in cat["recipes"]}
    rs = out.get("recipes")
    if not isinstance(rs, list) or not all(isinstance(x, str) for x in rs):
        bad.append("recipes 不是字符串列表")
    else:
        bad += [f"库里没有配方 {x!r}" for x in rs if x not in ids]
        if len(rs) > MAX_ITEMS:
            bad.append(f"一次排了 {len(rs)} 件，上限 {MAX_ITEMS}")
    if not isinstance(out.get("unsupported"), list) or not all(isinstance(x, str) for x in out.get("unsupported") or []):
        bad.append("unsupported 不是字符串列表")
    if not isinstance(out.get("clarify"), str):
        bad.append("clarify 不是字符串")
    return bad


def verdict(out, problems: list[str]) -> tuple[bool, str]:
    """能不能执行，以及为什么。只有"格式对、全部做得了、不用问"才执行。"""
    if problems:
        return False, "模型输出没通过检查：" + "；".join(problems)
    if out["unsupported"]:
        return False, "指令里有做不了的部分：" + "；".join(out["unsupported"])
    if out["clarify"].strip():
        return False, "要先问清楚：" + out["clarify"].strip()
    if not out["recipes"]:
        return False, "没有要做的"
    return True, "ok"


def plan(instruction: str, planner, save: bool = True) -> dict:
    """规划一句话。返回完整记录（也写进 runs/ask_*.json）；executable 为 False 时调用方一件都不能做。"""
    cat = catalog()
    if len(instruction) > MAX_INSTRUCTION_CHARS:
        res = dict(raw="", out=None, call=dict(planner=planner.name, error=f"指令超过 {MAX_INSTRUCTION_CHARS} 字，没送给规划器"))
    else:
        res = planner.plan(instruction, cat)
    problems = check_plan(res["out"], cat) if res["out"] is not None else [res["call"].get("error") or "规划器没有输出"]
    ok, why = verdict(res["out"], problems)
    rec = dict(instruction=instruction, t_wall=datetime.now().isoformat(timespec="seconds"), planner=planner.name,
               catalog_hash=catalog_hash(cat), call=res["call"], raw=res["raw"], out=res["out"], problems=problems,
               executable=ok, why=why)
    if save:
        d = config.runs_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"ask_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
        path.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        rec["file"] = str(path)
    return rec


# ---------- 失败时给模型看的情况 ----------

def situation(ex: dict, out: dict, events: list[dict], with_verify: bool = True) -> dict:
    """needs_decision 时的情况摘要。with_verify=False：只给原因码，不给验证器量的数（评测"有没有验证反馈"用）。"""
    cat = {r["id"]: r for r in catalog()["recipes"]}
    last = ex.get("last") or {}
    hist = [(e["payload"]["event"], e["payload"].get("reason")) for e in events
            if e["kind"] == "executor" and e["payload"].get("event") in ("needs_decision", "restart", "attempts_exhausted")]
    if hist and hist[-1] == ("needs_decision", last.get("reason")):
        hist = hist[:-1]                                     # 最后一条就是现在这次
    sit = dict(recipe={k: cat[ex["recipe"]][k] for k in ("id", "what")}, attempt=ex["attempt"], max_attempts=ex["max_attempts"],
               failure=dict(reason=last.get("reason"), source=last.get("source"), status=last.get("status"),
                            meaning=REASON_TEXT.get(last.get("reason"), "（没有解释）")),
               earlier=[f"{ev}: {r}" for ev, r in hist])
    v = out.get("verify")
    if with_verify and v:
        m = v.get("measured") or {}
        sit["verify"] = dict(verdict=v.get("verdict"), reason=v.get("reason"),
                             measured={k: m[k] for k in ("along_mm", "across_mm", "angle_deg", "point") if k in m} or None,
                             tolerance=v.get("tolerance"))
    return sit


def policy_choice(sit: dict, options: list[str]) -> str:
    """队列原来的规矩：还有次数就重来，没有就放弃。keyword 规划器和"模型没给出有效答案"时都用它。"""
    return "restart" if "restart" in options and sit["attempt"] < sit["max_attempts"] else "abort"


def check_recovery(out, options: list[str]) -> list[str]:
    if not isinstance(out, dict) or set(out) != {"option", "why"}:
        return ["输出格式不对"]
    return [] if out["option"] in options and isinstance(out["why"], str) else [f"选项 {out.get('option')!r} 不在 {options} 里"]


# ---------- 规划器 ----------

class KeywordPlanner:
    """确定性基线：句子里出现了哪些物体叫法，就按出现的先后排；有"放回 / 拿回"就找反方向的配方。"""
    name = "keyword"

    def plan(self, instruction: str, cat: dict) -> dict:
        t0 = time.monotonic()
        low = instruction.lower()
        taken = [False] * len(low)
        hits = []
        names = sorted(((n.lower(), o["id"]) for o in cat["objects"] for n in o["names"] + [o["id"]]), key=lambda x: -len(x[0]))
        for n, oid in names:                                  # 长的叫法先占位（"白色药盒"先于"药盒"）
            for m in re.finditer(re.escape(n), low):
                if not any(taken[m.start():m.end()]):
                    hits.append((m.start(), oid))
                    taken[m.start():m.end()] = [True] * (m.end() - m.start())
        back = any(w in low for w in RETURN_WORDS)
        frm, to = ("pad", "start") if back else ("start", "pad")
        recipes, unsupported = [], []
        for _, oid in sorted(hits):
            rs = [r["id"] for r in cat["recipes"] if r["object"] == oid and r["from_region"] == frm and r["to_region"] == to]
            if len(rs) == 1:
                recipes.append(rs[0])
            else:
                unsupported.append(f"{oid}：没有从{REGION_ZH[frm]}到{REGION_ZH[to]}的配方")
        if not hits:
            unsupported.append(instruction)
        out = dict(recipes=recipes, unsupported=unsupported, clarify="")
        return dict(raw=json.dumps(out, ensure_ascii=False), out=out,
                    call=dict(planner=self.name, model=KEYWORD_VERSION, latency_s=round(time.monotonic() - t0, 4)))

    def recover(self, sit: dict, options: list[str]) -> dict:
        out = dict(option=policy_choice(sit, options), why="规矩：还有次数就重来，没有就放弃")
        return dict(raw=json.dumps(out, ensure_ascii=False), out=out, call=dict(planner=self.name, model=KEYWORD_VERSION, latency_s=0.0))


class ScriptedPlanner:
    """测试用：plans 是 {句子: 输出}，recoveries 是 {失败原因: 输出}。输出可以是 dict 或原始字符串（测坏输出）。"""
    name = "scripted"

    def __init__(self, plans: dict | None = None, recoveries: dict | None = None) -> None:
        self.plans, self.recoveries = plans or {}, recoveries or {}

    @staticmethod
    def _reply(raw) -> dict:
        raw = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        try:
            out = json.loads(raw)
        except ValueError:
            out = None
        return dict(raw=raw, out=out, call=dict(planner="scripted", model="scripted", latency_s=0.0, **({} if out is not None else {"error": "bad_json"})))

    def plan(self, instruction: str, cat: dict) -> dict:
        return self._reply(self.plans.get(instruction, {"recipes": [], "unsupported": [instruction], "clarify": ""}))

    def recover(self, sit: dict, options: list[str]) -> dict:
        return self._reply(self.recoveries.get(sit["failure"]["reason"], {"option": "abort", "why": "scripted default"}))


class ClaudePlanner:
    """Anthropic API。结构化输出（output_config.format = json_schema）把配方 id 限定在库里的枚举里，恢复选项限定在配方允许的里。"""
    name = "claude"

    def __init__(self, model: str | None = None, effort: str | None = None, client=None) -> None:
        self.model = model or os.environ.get("RT_TASK_MODEL") or DEFAULT_MODEL
        self.effort = effort or os.environ.get("RT_TASK_EFFORT") or DEFAULT_EFFORT
        self._client = client

    def _sdk(self):
        try:
            import anthropic
        except ImportError:
            raise SystemExit("claude 规划器要 anthropic 包：.venv/bin/pip install -e '.[llm]'") from None
        return anthropic

    def _ask(self, system: str, user: str, schema: dict, purpose: str) -> dict:
        anthropic = self._sdk()
        client = self._client or anthropic.Anthropic()
        call = dict(planner=self.name, purpose=purpose, model=self.model, effort=self.effort)
        t0 = time.monotonic()
        try:
            resp = client.beta.messages.create(
                model=self.model, max_tokens=16000, system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
                betas=[FALLBACK_BETA], fallbacks="default")
        except anthropic.APIStatusError as e:              # 4xx / 5xx（含鉴权、限流；SDK 已经自己重试过）
            return dict(raw="", out=None, call=dict(call, latency_s=round(time.monotonic() - t0, 3),
                                                    error=f"{type(e).__name__} {e.status_code}: {e.message}"))
        except anthropic.APIConnectionError as e:          # 网络不通、超时
            return dict(raw="", out=None, call=dict(call, latency_s=round(time.monotonic() - t0, 3), error=f"{type(e).__name__}: {e}"))
        u = resp.usage
        call.update(latency_s=round(time.monotonic() - t0, 3), served_model=resp.model, request_id=getattr(resp, "_request_id", None),
                    stop_reason=resp.stop_reason, input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                    fallback=any(getattr(it, "type", None) == "fallback_message" for it in (getattr(u, "iterations", None) or [])))
        if resp.stop_reason == "refusal":
            cat = getattr(resp.stop_details, "category", None) if resp.stop_details else None
            return dict(raw="", out=None, call=dict(call, error=f"refusal ({cat})"))
        if resp.stop_reason == "max_tokens":
            return dict(raw="", out=None, call=dict(call, error="max_tokens"))
        raw = next((b.text for b in resp.content if b.type == "text"), "")
        try:
            out = json.loads(raw)
        except ValueError:
            return dict(raw=raw, out=None, call=dict(call, error="bad_json"))
        return dict(raw=raw, out=out, call=call)

    def plan(self, instruction: str, cat: dict) -> dict:
        system = PLAN_SYSTEM.format(catalog=json.dumps(cat, ensure_ascii=False, indent=1))
        return self._ask(system, instruction, plan_schema(cat), "choose_recipe")

    def recover(self, sit: dict, options: list[str]) -> dict:
        system = RECOVERY_SYSTEM.format(options="\n".join(f"- {o}：{RECOVERY_TEXT.get(o, o)}" for o in options))
        return self._ask(system, json.dumps(sit, ensure_ascii=False, indent=1), recovery_schema(options), "choose_recovery")


PLANNERS = {"keyword": KeywordPlanner, "claude": ClaudePlanner}


def get_planner(name: str):
    if name not in PLANNERS:
        raise SystemExit(f"没有规划器 {name!r}，可选 {sorted(PLANNERS)}")
    return PLANNERS[name]()


def recover(planner, sit: dict, options: list[str]) -> dict:
    """让规划器在 options 里选一个。没给出有效答案（网络、拒答、格式）时按规矩选，并且记下来是规矩选的。"""
    res = planner.recover(sit, options)
    problems = check_recovery(res["out"], options) if res["out"] is not None else [res["call"].get("error") or "没有输出"]
    if problems:
        return dict(option=policy_choice(sit, options), why=None, by="policy", problems=problems, call=res["call"], raw=res["raw"])
    return dict(option=res["out"]["option"], why=res["out"]["why"], by="task_layer", problems=[], call=res["call"], raw=res["raw"])
