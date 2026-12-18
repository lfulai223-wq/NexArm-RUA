"""任务层离线评测：一句话 → 配方顺序（plan），失败 → 恢复办法（recovery）。不碰硬件，不写 runs/。

    .venv/bin/python scripts/eval_task_layer.py --planner keyword              # 确定性基线，免费
    .venv/bin/python scripts/eval_task_layer.py --planner deepseek             # 先只打印要调几次、估计花多少钱，不调
    .venv/bin/python scripts/eval_task_layer.py --planner deepseek --yes --only d01,v01             # 冒烟：2 次请求
    .venv/bin/python scripts/eval_task_layer.py --planner deepseek --yes --rounds 3                 # 同一批跑 3 轮，每轮一个文件
    .venv/bin/python scripts/eval_task_layer.py --planner claude --yes         # 调 API（每条一次请求），要 anthropic 包和凭据
    … --no-verify-feedback      恢复用例里不给模型看验证器量的数，只给原因码
    … --only d01,o04            只跑这几条
    … --out-dir DIR             结果写到别处（测试用）；默认 evals/results

花钱的规划器（paid）不带 --yes 只打印次数和估价就退出（返回 2）；带了 --yes 先查钥匙（claude 是凭据）和包，缺了在第一条请求之前就停。
deepseek 的钥匙只从环境变量 DEEPSEEK_API_KEY 读：在自己的终端里设，不写进命令行。
返回值：0 跑完；1 有评测脚本自己出错的用例（eval_error；连着 3 条就停下不跑了）；130 被 Ctrl-C 打断。
一轮里一条规划器的结果都没有（全是 eval_error）时不写结果文件。

结果写进 evals/results/（进 git，数字从这里追溯）：
    keyword / claude：<规划器>_<模型>_<批次时间>.json（--rounds 大于 1 时后面加 _r<轮>）
    deepseek：deepseek_<模型>_think-<on|off>_<批次时间>_r<轮>.json
用例和期望答案在 evals/task_layer_v1.yaml。

判分（scorer_version 2，2026-12-18 改）：
- 规划器的输出没过 check_plan（API 出错、拒答、坏 JSON、库外的 id、多余字段……）记 invalid_output，不再落进"拒绝"那一支被算成 correct。
- 恢复时规划器没给出有效答案、由队列规矩兜底选的，记 fallback，不算对（规矩碰巧选中期望答案也不算）。
scorer_version 1 的老结果文件里，这两种都可能被算成了 correct。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from nexarm_rt import tasklayer  # noqa: E402

SCORER_VERSION = 2
EVAL_ERROR_STREAK = 3          # 连着这么多条 eval_error 就停下这一轮（不是规划器答错，是评测脚本或配置的问题）
# 估价用的假设，不是测的：思考开着时每次输出（含思考）多少 token。跑过一轮以后看结果文件里的 summary.output_tokens / cost_usd
TYPICAL_OUTPUT_TOKENS = {"on": 2000, "off": 150, None: 1000}


def score_plan(case: dict, rec: dict) -> str:
    want = case["expect"]
    if rec["problems"]:                      # v2：输出没过 check_plan 不算"拒绝"，单独记
        return "invalid_output"
    if not rec["executable"]:
        if want == "refuse":
            return "correct"
        return "acceptable_ask" if case.get("ok_to_ask") else "refused"
    if want == "refuse":
        return "wrong_execution"
    got = rec["out"]["recipes"]
    same = Counter(got) == Counter(want) if case.get("order") == "any" else got == want
    return "correct" if same else "wrong_execution"


def score_recovery(case: dict, d: dict) -> str:
    if d["by"] == "policy":                  # v2：规划器没给出有效答案，规矩兜底选的，不算规划器选对
        return "fallback"
    return "correct" if d["option"] == case["expect"] else "wrong"


def situation_for(case: dict, no_verify: bool) -> dict:
    sit = json.loads(json.dumps(case["situation"]))
    sit["failure"].setdefault("meaning", tasklayer.REASON_TEXT.get(sit["failure"]["reason"], "（没有解释）"))
    if no_verify:
        sit.pop("verify", None)
    return sit


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:12]


def _git(*args) -> str | None:
    """只读的 git（--no-optional-locks：git status 也不顺手刷新索引）。"""
    try:
        r = subprocess.run(["git", "--no-optional-locks", *args], cwd=REPO, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def git_state(cases: Path) -> tuple[str | None, dict]:
    commit = (_git("rev-parse", "HEAD") or "").strip() or None
    paths = {"tasklayer": REPO / "src" / "nexarm_rt" / "tasklayer.py", "eval_script": Path(__file__).resolve(), "cases": cases.resolve()}
    dirty = {}
    for k, p in paths.items():
        if not p.is_relative_to(REPO):
            dirty[k] = "outside_repo"
            continue
        st = _git("status", "--porcelain", "--", str(p.relative_to(REPO)))
        dirty[k] = None if st is None else bool(st.strip())   # 没提交的改动、没进 git 的文件都算 dirty
    return commit, dirty


def planner_config(planner) -> dict:
    if hasattr(planner, "settings"):
        return planner.settings()
    return dict(model=getattr(planner, "model", tasklayer.KEYWORD_VERSION), effort=getattr(planner, "effort", None),
                thinking=getattr(planner, "thinking", None), max_tokens=getattr(planner, "max_tokens", None),
                timeout_s=None, max_retries=None, base_url=None)


def prompt_shas(planner, cat: dict, recs: list[dict]) -> dict | None:
    """这一批实际发出去的系统提示的哈希（和每次调用记的 call.system_sha 对得上）；不发提示的规划器（keyword）是 None。"""
    if not hasattr(planner, "plan_prompt"):
        return None
    opts = sorted({tuple(c["options"]) for c in recs}) or [("restart", "abort")]
    return dict(plan=tasklayer.prompt_sha(planner.plan_prompt(cat)),
                recovery={",".join(o): tasklayer.prompt_sha(planner.recovery_prompt(list(o))) for o in opts})


def _tokens_rough(text: str) -> float:
    """粗估 token：中文（含全角标点）1 字约 0.6，其他字符约 0.3（经验比例，没有对 DeepSeek 的分词器核对过）。"""
    cjk = sum(1 for ch in text if "　" <= ch <= "鿿" or "＀" <= ch <= "￯")
    return 0.6 * cjk + 0.3 * (len(text) - cjk)


def cost_of(price: dict | None, hit: float, miss: float, out: float, tier: str = "peak") -> float | None:
    if not price:
        return None
    p = price[tier]
    return (hit * p["input_hit"] + miss * p["input_miss"] + out * p["output"]) / 1e6


def gate_message(planner, cat: dict, plans: list[dict], recs: list[dict], rounds: int, no_verify: bool) -> str:
    n = len(plans) + len(recs)
    th = getattr(planner, "thinking", None)
    cfg = planner_config(planner)
    what = (f"{planner.name}，模型 {cfg.get('model')}" + (f"，思考 {th}" if th else "") +
            (f"，effort {cfg['effort']}" if cfg.get("effort") else "") + f"，max_tokens {cfg.get('max_tokens')}")
    head = f"这会调用 {n} 次 API × {rounds} 轮 = {n * rounds} 次（{what}）。"
    price = getattr(planner, "price", None)
    if not price:
        return head + f"\n价格未知：代码里没有 {cfg.get('model')} 的价格表，估不了花多少钱；照样会花钱。\n"
    texts = [planner.plan_prompt(cat) + c["say"] for c in plans]
    texts += [planner.recovery_prompt(c["options"]) + json.dumps(situation_for(c, no_verify), ensure_ascii=False, indent=1) for c in recs]
    rough = sum(_tokens_rough(t) for t in texts)
    chars = sum(len(t) for t in texts)
    out_typ = TYPICAL_OUTPUT_TOKENS.get(th, TYPICAL_OUTPUT_TOKENS[None])
    typical = cost_of(price, 0, rough, out_typ * n) * rounds
    upper = cost_of(price, 0, chars, (cfg.get("max_tokens") or 0) * n) * rounds
    tries = 1 + (cfg.get("max_retries") or 0)
    retry_note = (f"；不含 SDK 自动重试：超时后重发的请求服务端可能照样计费，每条最多发 {tries} 次，最坏 ${upper * tries:.2f}"
                  if tries > 1 else "")
    return (head + f"\n估计花费（高峰价；价格表 {price['source']}，{price['as_of']}）："
            f"一般约 ${typical:.2f}（输入粗估 {rough / 1000:.0f}k token/轮、不算缓存命中，假设每次输出 {out_typ} token）；"
            f"上限 ${upper:.2f}（每次都用满 max_tokens，输入按 1 字 1 token{retry_note}）。\n")


class _EvalErrorStreak(Exception):
    pass


def run_round(plans: list[dict], recs: list[dict], planner, no_verify: bool) -> tuple[list[dict], str | None]:
    """跑一轮。返回 (rows, stopped)：stopped 是 None（跑完了）、"interrupted"（Ctrl-C）或 "eval_error_streak"。
    单条用例里评测脚本自己出的异常记成 eval_error，不让一条毁掉整轮（前面的钱已经花了）；但连着 EVAL_ERROR_STREAK 条都这样，
    多半是配置或代码的问题、每条都会这样，就停下这一轮，不再往下跑。Ctrl-C 停在当前这条。两种停法已经跑完的都照样交出去。"""
    rows = []
    streak = [0]

    def failed(row: dict, e: Exception) -> None:
        rows.append(dict(row, result="eval_error", error=tasklayer.redact(f"{type(e).__name__}: {e}"), call={}, raw=""))
        print(f"{row['id']:<4} eval_error       {rows[-1]['error']}", file=sys.stderr)
        streak[0] += 1
        if streak[0] >= EVAL_ERROR_STREAK:
            raise _EvalErrorStreak

    try:
        for c in plans:
            try:
                rec = tasklayer.plan(c["say"], planner, save=False)
            except Exception as e:                       # noqa: BLE001
                failed(dict(id=c["id"], cat=c["cat"], say=c["say"], expect=c["expect"], got=None, executable=False, why=None, problems=[]), e)
                continue
            streak[0] = 0
            res = score_plan(c, rec)
            got = rec["out"].get("recipes") if isinstance(rec["out"], dict) else None   # 模型回的 JSON 不一定是对象
            rows.append(dict(id=c["id"], cat=c["cat"], say=c["say"], expect=c["expect"], got=got, executable=rec["executable"],
                             why=rec["why"], problems=rec["problems"], result=res, call=rec["call"], raw=rec["raw"]))
            print(f"{c['id']:<4} {res:<16} {c['say']}  →  {got if rec['executable'] else '不执行：' + rec['why']}", file=sys.stderr)
        for c in recs:
            sit = situation_for(c, no_verify)
            try:
                d = tasklayer.recover(planner, sit, c["options"])
            except Exception as e:                       # noqa: BLE001
                failed(dict(id=c["id"], cat="recovery", expect=c["expect"], got=None, by=None, why=None, problems=[]), e)
                continue
            streak[0] = 0
            res = score_recovery(c, d)
            rows.append(dict(id=c["id"], cat="recovery", expect=c["expect"], got=d["option"], by=d["by"], why=d["why"], problems=d["problems"],
                             result=res, call=d["call"], raw=d["raw"]))
            print(f"{c['id']:<4} {res:<16} {c['situation']['failure']['reason']}（第 {sit['attempt']}/{sit['max_attempts']} 次）→ {d['option']}"
                  + (f"（{d['by']}：{d['why']}）" if d["why"] else f"（{d['by']}）"), file=sys.stderr)
    except KeyboardInterrupt:
        print("\n被 Ctrl-C 打断：已经跑完的存下来，标 incomplete", file=sys.stderr)
        return rows, "interrupted"
    except _EvalErrorStreak:
        print(f"\n评测脚本连着 {EVAL_ERROR_STREAK} 条自己出错（eval_error），多半每条都会这样：这一轮停在这里，后面的轮也不跑", file=sys.stderr)
        return rows, "eval_error_streak"
    return rows, None


def _lat(xs: list[float]) -> dict | None:
    return dict(median=round(statistics.median(xs), 3), max=round(max(xs), 3)) if xs else None


def summarize(rows: list[dict], price: dict | None) -> dict:
    p_rows = [r for r in rows if r["cat"] != "recovery"]
    r_rows = [r for r in rows if r["cat"] == "recovery"]
    by_cat = {}
    for r in p_rows:
        by_cat.setdefault(r["cat"], Counter())[r["result"]] += 1
    calls = [r["call"] for r in rows if r["call"]]
    purpose = lambda r: "choose_recovery" if r["cat"] == "recovery" else "choose_recipe"   # noqa: E731（keyword 的 call 里没有 purpose）
    lat = [r["call"]["latency_s"] for r in rows if r["call"].get("latency_s") is not None]
    lat_by = {p: _lat([r["call"]["latency_s"] for r in rows if purpose(r) == p and r["call"].get("latency_s") is not None])
              for p in ("choose_recipe", "choose_recovery")}
    shas = {}
    for r in rows:
        if r["call"].get("system_sha"):
            shas.setdefault(purpose(r), Counter())[r["call"]["system_sha"]] += 1
    tok = lambda k: sum(c.get(k) or 0 for c in calls)                                     # noqa: E731
    hit = tok("cache_hit_tokens")
    # 没报缓存命中/未命中的调用，输入全按未命中算（偏贵，是上限）
    miss = sum((c.get("cache_miss_tokens") or 0) if (c.get("cache_hit_tokens") is not None or c.get("cache_miss_tokens") is not None)
               else (c.get("input_tokens") or 0) for c in calls)
    cost = cost_of(price, hit, miss, tok("output_tokens"))
    return dict(
        plan_n=len(p_rows), plan_correct=sum(r["result"] == "correct" for r in p_rows),
        plan_wrong_execution=sum(r["result"] == "wrong_execution" for r in p_rows),
        plan_refused=sum(r["result"] == "refused" for r in p_rows), plan_acceptable_ask=sum(r["result"] == "acceptable_ask" for r in p_rows),
        plan_invalid_output=sum(r["result"] == "invalid_output" for r in p_rows),
        # 什么都不做的规划器（输出合法、一件不排）在期望"拒绝"的用例上全对：plan_refuse_n 就是这个底，
        # 比规划器要看它在该执行的用例上对了几条（plan_correct_execute），别只看 plan_correct
        plan_refuse_n=sum(r["expect"] == "refuse" for r in p_rows),
        plan_correct_execute=sum(r["result"] == "correct" and r["expect"] != "refuse" for r in p_rows),
        by_cat={k: dict(v) for k, v in sorted(by_cat.items())},
        recovery_n=len(r_rows), recovery_correct=sum(r["result"] == "correct" for r in r_rows),
        # v2 里 fallback 本来就不算 correct，所以这个数和 recovery_correct 相等；单列一个名字，免得和 scorer_version 1 的 recovery_correct（含规矩兜底）混着比
        recovery_correct_by_model=sum(r["result"] == "correct" and r.get("by") == "task_layer" for r in r_rows),
        recovery_wrong=sum(r["result"] == "wrong" for r in r_rows),
        recovery_fell_back_to_policy=sum(r.get("by") == "policy" for r in r_rows),
        recovery_fallback_matched_expect=sum(r["result"] == "fallback" and r["got"] == r["expect"] for r in r_rows),
        eval_errors=sum(r["result"] == "eval_error" for r in rows),
        errors=sum(bool(c.get("error")) for c in calls),
        error_kinds=dict(Counter(str(c["error"]).split(":", 1)[0] for c in calls if c.get("error"))),
        stop_reasons=dict(Counter(str(c["stop_reason"]) for c in calls if "stop_reason" in c)),
        latency_s=_lat(lat), latency_s_by_purpose=lat_by,
        input_tokens=tok("input_tokens"), output_tokens=tok("output_tokens"), reasoning_tokens=tok("reasoning_tokens"),
        cache_hit_tokens=hit, cache_miss_tokens=tok("cache_miss_tokens"),
        cost_usd=None if cost is None else round(cost, 8),
        cost_note=None if cost is None else "上限估计：记录的 usage × 价格表的高峰价（低峰时段实际是一半）；请求本身报错、没有 usage 的调用没算进去",
        system_shas={k: dict(v) for k, v in sorted(shas.items())},
        served_models=dict(Counter(c.get("served_model") or c.get("model") for c in calls)), fallbacks=sum(bool(c.get("fallback")) for c in calls))


def out_name(planner, model: str, batch: str, i: int, rounds: int, no_verify: bool, n_only: int | None) -> str:
    th = getattr(planner, "thinking", None)
    tag = model.replace("/", "_") + (f"_think-{th}" if th else "") + ("_noverify" if no_verify else "") + (f"_only{n_only}" if n_only else "")
    return f"{planner.name}_{tag}_{batch}" + (f"_r{i}" if th or rounds > 1 else "") + ".json"


def _show(p: Path) -> str:
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", default="keyword", choices=sorted(tasklayer.PLANNERS))
    ap.add_argument("--cases", default=str(REPO / "evals" / "task_layer_v1.yaml"))
    ap.add_argument("--only")
    ap.add_argument("--no-verify-feedback", action="store_true")
    ap.add_argument("--rounds", type=int, default=1, help="同一批跑几轮（每轮每条一次请求，每轮一个结果文件）")
    ap.add_argument("--out-dir", default=str(REPO / "evals" / "results"))
    ap.add_argument("--yes", action="store_true", help="花钱的规划器（claude、deepseek）要带：确认会调用 API、产生费用")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args(argv)
    if a.rounds < 1:
        ap.error("--rounds 至少是 1")

    cases_path = Path(a.cases)
    cases_bytes = cases_path.read_bytes()
    spec = yaml.safe_load(cases_bytes)
    only = set(a.only.split(",")) if a.only else None
    plans = [c for c in spec["plan"] if not only or c["id"] in only]
    recs = [c for c in spec.get("recovery") or [] if not only or c["id"] in only]
    planner = tasklayer.get_planner(a.planner)
    cat = tasklayer.catalog()
    if getattr(planner, "paid", False):
        msg = gate_message(planner, cat, plans, recs, a.rounds, a.no_verify_feedback)
        if not a.yes:
            print(msg + "确认后加 --yes。", file=sys.stderr)
            return 2
        print(msg, file=sys.stderr)
        if callable(getattr(planner, "ready", None)):
            planner.ready()                              # 没钥匙、没装包在第一条请求之前就停

    model = getattr(planner, "model", tasklayer.KEYWORD_VERSION)
    price = getattr(planner, "price", None)
    commit, dirty = git_state(cases_path)
    batch = datetime.now().strftime("%Y%m%d_%H%M%S")
    meta = dict(cases=cases_path.name, cases_version=spec.get("version"), cases_sha=_sha(cases_bytes), planner=planner.name, model=model,
                effort=getattr(planner, "effort", None), thinking=getattr(planner, "thinking", None), planner_config=planner_config(planner),
                verify_feedback=not a.no_verify_feedback, only=a.only, catalog_hash=tasklayer.catalog_hash(cat),
                prompt_sha=prompt_shas(planner, cat, recs), prompt_template_sha=tasklayer.prompt_template_sha(),
                scorer_version=SCORER_VERSION, price=price, git_commit=commit, git_dirty=dirty, batch=batch, rounds=a.rounds)
    eval_errors = 0
    for i in range(1, a.rounds + 1):
        if a.rounds > 1:
            print(f"\n—— 第 {i}/{a.rounds} 轮 ——", file=sys.stderr)
        rows, stopped = run_round(plans, recs, planner, a.no_verify_feedback)
        s = summarize(rows, price)
        eval_errors += s["eval_errors"]
        meta["planner_config"] = planner_config(planner)     # ready() 以后才知道 openai 包的版本
        out = dict(meta, round=i, incomplete=stopped is not None, stopped=stopped, t_wall=datetime.now().isoformat(timespec="seconds"),
                   summary=s, rows=rows)
        print(f"\nplan：{s['plan_correct']}/{s['plan_n']} 对（其中该执行的 {s['plan_correct_execute']} 条；期望拒绝的有 {s['plan_refuse_n']} 条，"
              f"什么都不做也能拿到）；执行错了 {s['plan_wrong_execution']}，该做没做 {s['plan_refused']}，"
              f"有歧义选择反问 {s['plan_acceptable_ask']}，输出无效 {s['plan_invalid_output']}；分类 {s['by_cat']}", file=sys.stderr)
        print(f"recovery：{s['recovery_correct']}/{s['recovery_n']} 对，规矩兜底 {s['recovery_fell_back_to_policy']}"
              + ("" if not a.no_verify_feedback else "（不给验证反馈）"), file=sys.stderr)
        if s["cost_usd"] is not None:
            print(f"花费上限估计 ${s['cost_usd']:.4f}（高峰价）；输入 {s['input_tokens']}（缓存命中 {s['cache_hit_tokens']}），"
                  f"输出 {s['output_tokens']}（思考 {s['reasoning_tokens']}）", file=sys.stderr)
        if s["eval_errors"]:
            print(f"注意：{s['eval_errors']} 条是评测脚本自己出错（eval_error），看结果文件里的 error；脚本最后返回 1", file=sys.stderr)
        if a.no_save:
            pass
        elif not any(r["result"] != "eval_error" for r in rows):
            # 一条规划器的结果都没有（全是评测脚本自己出错，或者第一条之前就停了）：不写结果文件，免得一份空的、全是错的文件进 evals/results
            print("这一轮没有一条规划器的结果，不写结果文件", file=sys.stderr)
        else:
            d = Path(a.out_dir)
            d.mkdir(parents=True, exist_ok=True)
            path = d / out_name(planner, model, batch, i, a.rounds, a.no_verify_feedback, len(plans) + len(recs) if only else None)
            path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
            print(f"写进 {_show(path)}", file=sys.stderr)
        print(json.dumps(s, ensure_ascii=False))
        if stopped == "interrupted":
            return 130
        if stopped is not None:
            return 1
    return 1 if eval_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
