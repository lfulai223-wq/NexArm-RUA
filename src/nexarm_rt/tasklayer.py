"""任务层：一句话 → 按顺序做哪几份配方；一件失败时，在配方允许的选项里选一个。

大模型在这里只输出名字：配方 id 从库里列出来的清单里选，恢复办法从配方的 task_layer_options 里选。
它不输出坐标、关节、速度、力度。指令里有配方表达不了的部分（库里没有的物体、没有配方的去向、速度/位置要求……），
整句不执行，不"尽量做"。模型的输出先过 check_plan，过不了也不执行。
每次调用都记下：要的模型和实际答的模型、耗时、token、原始输出、库的哈希（库一变，模型看到的清单就变了）。

规划器接口一样，同一套评测（scripts/eval_task_layer.py）可以直接比：
- keyword：确定性基线。按物体叫法在句子里出现的先后排；不联网、不花钱。恢复时用队列原来的规矩（还有次数就重来）。
- claude：Anthropic API。要 anthropic 包（pip install -e '.[llm]'）和凭据；模型 id 由 RT_TASK_MODEL 给，默认 claude-opus-5-5。
- deepseek：DeepSeek API（OpenAI 兼容格式）。要 openai 包（pip install -e '.[deepseek]'）和环境变量 DEEPSEEK_API_KEY；
  模型 id 由 RT_DEEPSEEK_MODEL 给，默认 deepseek-flash；思考开关 RT_DEEPSEEK_THINKING=on|off，默认 on。
  它的 JSON 模式不按 schema 约束：同一份 schema 写成文字接在系统提示后面，库外的 id、多余字段全靠 check_plan 拦。
- scripted：测试用，回放写好的输出。
claude 和 deepseek 前面那段系统提示逐字相同（plan_system / recovery_system），改提示要过 tests 里的金哈希。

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

# DeepSeek 的 JSON 模式（response_format = json_object）只保证输出是 JSON，不按 schema 约束；文档要求提示里有 "json" 这个词、并给格式示例。
# 这一段只接在 deepseek 的系统提示后面，内容是 claude 经 output_config 拿到的同一份 schema（含配方 id 枚举），写成文字。
# 用拼接 + json.dumps 拼，不用 .format（schema 里全是花括号）。示例是占位符：照抄 "<配方 id>" 过不了 check_plan，照抄 "<选项之一>" 过不了 check_recovery。
DEEPSEEK_JSON_HEAD = "\n\n输出格式（json）：只输出一个 JSON 对象，不要别的文字，不要代码块。它要符合这个 JSON Schema：\n"
DEEPSEEK_JSON_EXAMPLE = "\n格式示例（只示意结构）：\n"
DEEPSEEK_PLAN_EXAMPLE = {"recipes": ["<配方 id>"], "unsupported": [], "clarify": ""}
DEEPSEEK_RECOVERY_EXAMPLE = {"option": "<选项之一>", "why": "<一句话>"}

# ---------- DeepSeek 的设置（文档 https://api-docs.deepseek.com/ ，2026-12-18 读） ----------
DEEPSEEK_BASE_URL = "https://api.deepseek.com"     # 常量，不从环境变量读：钥匙只会发到这里（显式传给客户端，也盖过 OPENAI_BASE_URL）
DEEPSEEK_DEFAULT_MODEL = "deepseek-flash"          # 文档：由 DeepSeek-V4.1-Flash-1214 应答。别名会被改指到新版本，所以每次调用记 served_model 和 system_fingerprint
DEEPSEEK_MAX_TOKENS = 16000                        # 含思考的 token（文档：不设时思考模式默认 64K）；和 claude 规划器同一个上限
# 传给 openai 包的 timeout。它是 httpx 的逐项超时（连接、每一次读、每一次写各 60 秒），不是整次请求的总时限；
# DeepSeek 文档说非流式请求排队、推理时会一直回空行保活（推理 10 分钟还没开始服务端才断开），收到空行读超时就重新算，
# 所以一次请求可能远超 60 秒，再加上 SDK 重试最多 3 次。代码里没有总时限：`rt ask --recovery model` 时机械臂在 needs_decision 停着等，
# 等多久由服务端决定，要停就 Ctrl-C。（按 httpx 的文档和 DeepSeek 文档推的，openai 包没装、没实测。）
DEEPSEEK_TIMEOUT_S = 60.0
DEEPSEEK_MAX_RETRIES = 2                           # openai 包自己重试（限流、5xx、连不上、超时）；耗时记的是含重试的总时间
DEEPSEEK_THINKING = {"on": "enabled", "off": "disabled"}   # 发成 extra_body={"thinking": {"type": …}}
# 价格：美元 / 百万 token，来源和日期见下。高峰时段是 UTC 周一到周五 01:00–04:00、06:00–10:00，
# 但中国法定节假日全天算低峰；其余时段（含周末）是低峰价，为高峰价的一半。代码不查节假日日历，花费估计一律按高峰价，当作上限。
DEEPSEEK_PRICE_SOURCE = "https://api-docs.deepseek.com/quick_start/pricing"
DEEPSEEK_PRICE_AS_OF = "2026-12-18"
DEEPSEEK_PEAK_HOURS_UTC = "Mon-Fri 01:00-04:00, 06:00-10:00 UTC, excluding Chinese public holidays"
DEEPSEEK_PRICES = {
    "deepseek-flash": dict(peak=dict(input_hit=0.006, input_miss=0.30, output=1.20),
                           off_peak=dict(input_hit=0.003, input_miss=0.15, output=0.60)),
    "deepseek-v4-pro": dict(peak=dict(input_hit=0.044, input_miss=1.32, output=3.96),
                            off_peak=dict(input_hit=0.022, input_miss=0.66, output=1.98)),
}
# 报错信息会进结果文件（仓库是公开的）：像钥匙的东西（sk-…、Bearer …、api key 后面的值、打了星号的片段）一律抹掉，再截到 300 字
_KEYLIKE = re.compile(r"(?i)bearer\s+\S+|(?<![A-Za-z0-9_])sk-[A-Za-z0-9._*\-]+|[A-Za-z0-9._\-]*\*{3,}[A-Za-z0-9._*\-]*")
_KEY_FIELD = re.compile(r"(?i)(api[ _-]?key[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9._*\-]{4,}")
MAX_ERROR_CHARS = 300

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


# ---------- 系统提示（claude 原样发；deepseek 在后面再接一段 JSON 格式说明） ----------

def plan_system(cat: dict) -> str:
    return PLAN_SYSTEM.format(catalog=json.dumps(cat, ensure_ascii=False, indent=1))


def recovery_system(options: list[str]) -> str:
    return RECOVERY_SYSTEM.format(options="\n".join(f"- {o}：{RECOVERY_TEXT.get(o, o)}" for o in options))


def deepseek_json_block(schema: dict, example: dict) -> str:
    return DEEPSEEK_JSON_HEAD + json.dumps(schema, ensure_ascii=False) + DEEPSEEK_JSON_EXAMPLE + json.dumps(example, ensure_ascii=False)


def deepseek_plan_system(cat: dict) -> str:
    return plan_system(cat) + deepseek_json_block(plan_schema(cat), DEEPSEEK_PLAN_EXAMPLE)


def deepseek_recovery_system(options: list[str]) -> str:
    return recovery_system(options) + deepseek_json_block(recovery_schema(options), DEEPSEEK_RECOVERY_EXAMPLE)


def prompt_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


# 只给 prompt_template_sha 用的占位库：把"库以外的部分"按发出去的样子拼一遍（不是真库，真库的变化记在 catalog_hash 里）
_TEMPLATE_CATALOG = {"objects": [{"id": "<object>", "names": ["<叫法>"], "material": "<材质>"}],
                     "recipes": [{"id": "<recipe>", "object": "<object>", "from_region": "start", "to_region": "pad",
                                  "what": "<what>", "says": ["<例句>"]}]}


def prompt_template_sha() -> str:
    """模型看到的、库以外的全部：两段系统提示和它们的拼法、恢复选项和原因码的解释、两份 schema（claude 经 output_config 拿到，
    deepseek 写成文字）、deepseek 的 JSON 说明、示例和拼法。用占位库和全部恢复选项真拼一遍再取哈希，所以改文字、改 schema、
    改拼法都会变。tests 里有它的金值，改提示要同时改金值、重跑一批评测。"""
    opts = list(RECOVERY_TEXT)
    parts = [REASON_TEXT, plan_system(_TEMPLATE_CATALOG), recovery_system(opts),
             plan_schema(_TEMPLATE_CATALOG), recovery_schema(opts),
             deepseek_plan_system(_TEMPLATE_CATALOG), deepseek_recovery_system(opts)]
    return prompt_sha(json.dumps(parts, ensure_ascii=False, sort_keys=True))


def deepseek_price(model: str) -> dict | None:
    """这个模型的价格（美元 / 百万 token）连同来源和日期；价格表里没有就是 None（不猜）。"""
    p = DEEPSEEK_PRICES.get(model)
    if p is None:
        return None
    return dict(model=model, unit="USD per 1M tokens", source=DEEPSEEK_PRICE_SOURCE, as_of=DEEPSEEK_PRICE_AS_OF,
                peak_hours=DEEPSEEK_PEAK_HOURS_UTC, peak=dict(p["peak"]), off_peak=dict(p["off_peak"]))


def redact(msg: str) -> str:
    """报错信息进结果文件之前：抹掉钥匙和像钥匙的片段，截到 MAX_ERROR_CHARS 字。"""
    msg = str(msg)
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        msg = msg.replace(key, "[redacted]")
    msg = _KEY_FIELD.sub(lambda m: m.group(1) + "[redacted]", msg)
    msg = _KEYLIKE.sub("[redacted]", msg)
    return msg[:MAX_ERROR_CHARS]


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
    """规划一句话。返回完整记录（也写进 runs/ask_*.json）；executable 为 False 时调用方一件都不能做。
    记录里的 out 只会是 dict 或 None：规划器回的 JSON 不是对象（列表、数字……）时 check_plan 照样拒，out 记 None，原文留在 raw。
    调用方（rt ask、rt trial run、评测脚本）因此可以直接 out.get(...)，不会在执行之前崩在一个列表上。"""
    cat = catalog()
    if len(instruction) > MAX_INSTRUCTION_CHARS:
        res = dict(raw="", out=None, call=dict(planner=planner.name, error=f"指令超过 {MAX_INSTRUCTION_CHARS} 字，没送给规划器"))
    else:
        res = planner.plan(instruction, cat)
    problems = check_plan(res["out"], cat) if res["out"] is not None else [res["call"].get("error") or "规划器没有输出"]
    out = res["out"] if isinstance(res["out"], dict) else None
    ok, why = verdict(out, problems)
    rec = dict(instruction=instruction, t_wall=datetime.now().isoformat(timespec="seconds"), planner=planner.name,
               catalog_hash=catalog_hash(cat), call=res["call"], raw=res["raw"], out=out, problems=problems,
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
    paid = True                         # 评测脚本见到 paid 就要 --yes
    max_tokens = 16000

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

    def ready(self):
        """第一次请求之前：import anthropic、建客户端、看它找没找到凭据。评测脚本在 --yes 之后、第一条请求之前调它；
        不查的话，没凭据要到发请求时才由 SDK 抛 TypeError（不是 API 错误），评测脚本会把每一条都记成 eval_error。
        建客户端只读环境变量和本机的 anthropic 配置文件，不联网；钥匙不读进这里、不记。"""
        if self._client is not None:
            return self._client
        anthropic = self._sdk()
        try:
            client = anthropic.Anthropic()
        except Exception as e:                              # 例：ANTHROPIC_CONFIG_DIR / ANTHROPIC_PROFILE 指的配置文件不在（CredentialsError）
            raise SystemExit(f"claude 规划器建不了 Anthropic 客户端（凭据配置有问题）：{redact(f'{type(e).__name__}: {e}')}") from None
        headers = getattr(client, "default_headers", None) or {}
        found = (getattr(client, "api_key", None) or getattr(client, "auth_token", None) or getattr(client, "credentials", None)
                 or headers.get("Authorization") or headers.get("X-Api-Key"))
        if not found:
            raise SystemExit("claude 规划器找不到 Anthropic 凭据（ANTHROPIC_API_KEY、ANTHROPIC_AUTH_TOKEN、ANTHROPIC_PROFILE 或本机的 anthropic 配置）："
                             "在自己的终端里设好再跑（不写进代码、配置文件、命令行参数，也不贴进对话）")
        self._client = client
        return client

    def _ask(self, system: str, user: str, schema: dict, purpose: str) -> dict:
        anthropic = self._sdk()
        client = self.ready()
        call = dict(planner=self.name, purpose=purpose, model=self.model, effort=self.effort, system_sha=prompt_sha(system))
        t0 = time.monotonic()
        try:
            resp = client.beta.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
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

    def plan_prompt(self, cat: dict) -> str:
        return plan_system(cat)

    def recovery_prompt(self, options: list[str]) -> str:
        return recovery_system(options)

    def plan(self, instruction: str, cat: dict) -> dict:
        return self._ask(self.plan_prompt(cat), instruction, plan_schema(cat), "choose_recipe")

    def recover(self, sit: dict, options: list[str]) -> dict:
        return self._ask(self.recovery_prompt(options), json.dumps(sit, ensure_ascii=False, indent=1), recovery_schema(options), "choose_recovery")


class DeepSeekPlanner:
    """DeepSeek API（OpenAI 兼容格式，用 openai 包）。JSON 模式只保证回的是 JSON：配方 id 是不是库里的、字段对不对，全靠 check_plan / check_recovery。

    钥匙只从环境变量 DEEPSEEK_API_KEY 读，而且只在 ready() 里读（第一次请求前）；建这个对象不读钥匙、不 import openai、不联网。
    报错不抛出，记在 call["error"] 里（和 claude 规划器一样）；只有配置问题（没钥匙、没装包、思考开关写错）是 SystemExit。"""
    name = "deepseek"
    paid = True

    def __init__(self, model: str | None = None, thinking: str | None = None, client=None) -> None:
        self.model = model or os.environ.get("RT_DEEPSEEK_MODEL") or DEEPSEEK_DEFAULT_MODEL   # 不读 RT_TASK_MODEL：那是 claude 的
        self.thinking = thinking or os.environ.get("RT_DEEPSEEK_THINKING") or "on"
        if self.thinking not in DEEPSEEK_THINKING:
            raise SystemExit(f"deepseek 规划器的思考开关只能是 on 或 off（RT_DEEPSEEK_THINKING），不是 {self.thinking!r}")
        self.max_tokens = DEEPSEEK_MAX_TOKENS
        self.sdk = None
        self._client = client

    @property
    def price(self) -> dict | None:
        return deepseek_price(self.model)

    def settings(self) -> dict:
        """评测结果文件里的 planner_config。"""
        return dict(model=self.model, thinking=self.thinking, max_tokens=self.max_tokens, timeout_s=DEEPSEEK_TIMEOUT_S,
                    max_retries=DEEPSEEK_MAX_RETRIES, base_url=DEEPSEEK_BASE_URL, sdk=self.sdk)

    def ready(self):
        """第一次请求之前：先查钥匙，再 import openai、建客户端。评测脚本在 --yes 之后、第一条请求之前调它，缺东西在花钱之前就停。"""
        if self._client is not None:
            return self._client
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise SystemExit("deepseek 规划器要环境变量 DEEPSEEK_API_KEY：在自己的终端里设好再跑（不写进代码、配置文件、命令行参数，也不贴进对话）")
        try:
            import openai
        except ImportError:
            raise SystemExit("deepseek 规划器要 openai 包：.venv/bin/pip install -e '.[deepseek]'") from None
        self._client = openai.OpenAI(api_key=key, base_url=DEEPSEEK_BASE_URL, timeout=DEEPSEEK_TIMEOUT_S, max_retries=DEEPSEEK_MAX_RETRIES)
        self.sdk = f"openai {getattr(openai, '__version__', '?')}"
        return self._client

    def plan_prompt(self, cat: dict) -> str:
        return deepseek_plan_system(cat)

    def recovery_prompt(self, options: list[str]) -> str:
        return deepseek_recovery_system(options)

    def _ask(self, system: str, user: str, purpose: str) -> dict:
        client = self.ready()
        head = dict(planner=self.name, purpose=purpose, model=self.model, thinking=self.thinking)
        t0 = time.monotonic()
        try:
            resp = client.chat.completions.create(
                model=self.model, max_tokens=self.max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_object"},
                extra_body={"thinking": {"type": DEEPSEEK_THINKING[self.thinking]}})
        except Exception as e:                              # 4xx / 5xx（SDK 已经重试过）、连不上、超时；Ctrl-C 照样往上抛
            code = getattr(e, "status_code", None)
            msg = (f"{type(e).__name__} {code}: {getattr(e, 'message', None) or e}" if code is not None
                   else f"{type(e).__name__}: {e}")
            return dict(raw="", out=None, call=dict(head, latency_s=round(time.monotonic() - t0, 3), system_sha=prompt_sha(system),
                                                    fallback=False, error=redact(msg)))
        choices = getattr(resp, "choices", None) or [None]
        ch = choices[0]
        msg = getattr(ch, "message", None)
        u = getattr(resp, "usage", None)
        det = getattr(u, "completion_tokens_details", None)
        reasoning = getattr(msg, "reasoning_content", None)
        call = dict(head, latency_s=round(time.monotonic() - t0, 3), served_model=getattr(resp, "model", None),
                    response_id=getattr(resp, "id", None), request_id=getattr(resp, "_request_id", None),
                    system_fingerprint=getattr(resp, "system_fingerprint", None), stop_reason=getattr(ch, "finish_reason", None),
                    input_tokens=getattr(u, "prompt_tokens", None), output_tokens=getattr(u, "completion_tokens", None),
                    reasoning_tokens=getattr(det, "reasoning_tokens", None),
                    cache_hit_tokens=getattr(u, "prompt_cache_hit_tokens", None), cache_miss_tokens=getattr(u, "prompt_cache_miss_tokens", None),
                    reasoning_chars=len(reasoning) if isinstance(reasoning, str) else 0, system_sha=prompt_sha(system), fallback=False)
        content = getattr(msg, "content", None)
        raw = content if isinstance(content, str) else ""
        fr = call["stop_reason"]
        if fr == "length":
            return dict(raw=raw, out=None, call=dict(call, error="max_tokens"))
        if fr == "content_filter":
            return dict(raw=raw, out=None, call=dict(call, error="refusal (content_filter)"))
        if fr != "stop":
            return dict(raw=raw, out=None, call=dict(call, error=f"stop_reason {fr}"))
        if not raw.strip():                                 # 文档：JSON 模式下回不出 JSON 时内容被换成空格，finish_reason 仍是 stop
            return dict(raw=raw, out=None, call=dict(call, error="empty_content"))
        try:
            out = json.loads(raw)
        except ValueError:
            return dict(raw=raw, out=None, call=dict(call, error="bad_json"))
        return dict(raw=raw, out=out, call=call)            # 不是 JSON 对象（列表、数字）也原样交出去，由 check_plan / check_recovery 拒

    def plan(self, instruction: str, cat: dict) -> dict:
        return self._ask(self.plan_prompt(cat), instruction, "choose_recipe")

    def recover(self, sit: dict, options: list[str]) -> dict:
        return self._ask(self.recovery_prompt(options), json.dumps(sit, ensure_ascii=False, indent=1), "choose_recovery")


PLANNERS = {"keyword": KeywordPlanner, "claude": ClaudePlanner, "deepseek": DeepSeekPlanner}


def get_planner(name: str):
    if name not in PLANNERS:
        raise SystemExit(f"没有规划器 {name!r}，可选 {sorted(PLANNERS)}")
    return PLANNERS[name]()


def recovery_decider(planner, with_verify: bool = True):
    """queue.run 的 decider：一件失败、配方说交给任务层时，把情况摘要交给规划器选。rt ask --recovery model 和 rt trial（规格里 recovery=model）共用。"""
    def decider(ex: dict, out: dict, events: list[dict], options: list[str]) -> dict:
        sit = situation(ex, out, events, with_verify=with_verify)
        return dict(recover(planner, sit, options), input=sit)
    return decider


def recover(planner, sit: dict, options: list[str]) -> dict:
    """让规划器在 options 里选一个。没给出有效答案（网络、拒答、格式）时按规矩选，并且记下来是规矩选的。"""
    res = planner.recover(sit, options)
    problems = check_recovery(res["out"], options) if res["out"] is not None else [res["call"].get("error") or "没有输出"]
    if problems:
        return dict(option=policy_choice(sit, options), why=None, by="policy", problems=problems, call=res["call"], raw=res["raw"])
    return dict(option=res["out"]["option"], why=res["out"]["why"], by="task_layer", problems=[], call=res["call"], raw=res["raw"])
