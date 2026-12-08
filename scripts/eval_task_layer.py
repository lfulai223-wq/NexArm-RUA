"""任务层离线评测：一句话 → 配方顺序（plan），失败 → 恢复办法（recovery）。不碰硬件，不写 runs/。

    .venv/bin/python scripts/eval_task_layer.py --planner keyword              # 确定性基线，免费
    .venv/bin/python scripts/eval_task_layer.py --planner claude --yes         # 调 API（每条一次请求），要 anthropic 包和凭据
    … --no-verify-feedback      恢复用例里不给模型看验证器量的数，只给原因码
    … --only d01,o04            只跑这几条

结果写进 evals/results/<规划器>_<模型>_<时间>.json（进 git，数字从这里追溯）。用例和期望答案在 evals/task_layer_v1.yaml。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from nexarm_rt import tasklayer  # noqa: E402


def score_plan(case: dict, rec: dict) -> str:
    want = case["expect"]
    if not rec["executable"]:
        if want == "refuse":
            return "correct"
        return "acceptable_ask" if case.get("ok_to_ask") else "refused"
    if want == "refuse":
        return "wrong_execution"
    got = rec["out"]["recipes"]
    same = Counter(got) == Counter(want) if case.get("order") == "any" else got == want
    return "correct" if same else "wrong_execution"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", default="keyword", choices=sorted(tasklayer.PLANNERS))
    ap.add_argument("--cases", default=str(REPO / "evals" / "task_layer_v1.yaml"))
    ap.add_argument("--only")
    ap.add_argument("--no-verify-feedback", action="store_true")
    ap.add_argument("--yes", action="store_true", help="claude 规划器要带：确认会调用 API、产生费用")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args(argv)

    spec = yaml.safe_load(Path(a.cases).read_text())
    only = set(a.only.split(",")) if a.only else None
    plans = [c for c in spec["plan"] if not only or c["id"] in only]
    recs = [c for c in spec.get("recovery") or [] if not only or c["id"] in only]
    planner = tasklayer.get_planner(a.planner)
    if a.planner != "keyword" and not a.yes:
        print(f"这会调用 {len(plans) + len(recs)} 次 API（模型 {getattr(planner, 'model', '?')}）。确认后加 --yes。", file=sys.stderr)
        return 2

    rows = []
    for c in plans:
        rec = tasklayer.plan(c["say"], planner, save=False)
        res = score_plan(c, rec)
        rows.append(dict(id=c["id"], cat=c["cat"], say=c["say"], expect=c["expect"], got=(rec["out"] or {}).get("recipes"),
                         executable=rec["executable"], why=rec["why"], result=res, call=rec["call"], raw=rec["raw"]))
        print(f"{c['id']:<4} {res:<16} {c['say']}  →  {(rec['out'] or {}).get('recipes') if rec['executable'] else '不执行：' + rec['why']}",
              file=sys.stderr)
    for c in recs:
        sit = json.loads(json.dumps(c["situation"]))
        sit["failure"].setdefault("meaning", tasklayer.REASON_TEXT.get(sit["failure"]["reason"], "（没有解释）"))
        if a.no_verify_feedback:
            sit.pop("verify", None)
        d = tasklayer.recover(planner, sit, c["options"])
        res = "correct" if d["option"] == c["expect"] else "wrong"
        rows.append(dict(id=c["id"], cat="recovery", expect=c["expect"], got=d["option"], by=d["by"], why=d["why"], problems=d["problems"],
                         result=res, call=d["call"], raw=d["raw"]))
        print(f"{c['id']:<4} {res:<16} {c['situation']['failure']['reason']}（第 {sit['attempt']}/{sit['max_attempts']} 次）→ {d['option']}"
              + (f"（{d['by']}：{d['why']}）" if d["why"] else f"（{d['by']}）"), file=sys.stderr)

    p_rows = [r for r in rows if r["cat"] != "recovery"]
    by_cat = {}
    for r in p_rows:
        by_cat.setdefault(r["cat"], Counter())[r["result"]] += 1
    lat = [r["call"]["latency_s"] for r in rows if r["call"].get("latency_s") is not None]
    calls = [r["call"] for r in rows]
    summary = dict(
        plan_n=len(p_rows), plan_correct=sum(r["result"] == "correct" for r in p_rows),
        plan_wrong_execution=sum(r["result"] == "wrong_execution" for r in p_rows),
        plan_refused=sum(r["result"] == "refused" for r in p_rows), plan_acceptable_ask=sum(r["result"] == "acceptable_ask" for r in p_rows),
        by_cat={k: dict(v) for k, v in sorted(by_cat.items())},
        recovery_n=len(rows) - len(p_rows), recovery_correct=sum(r["result"] == "correct" for r in rows if r["cat"] == "recovery"),
        recovery_fell_back_to_policy=sum(r.get("by") == "policy" for r in rows if r["cat"] == "recovery" and a.planner != "keyword"),
        errors=sum(bool(c.get("error")) for c in calls),
        latency_s=dict(median=round(statistics.median(lat), 3), max=round(max(lat), 3)) if lat else None,
        input_tokens=sum(c.get("input_tokens") or 0 for c in calls), output_tokens=sum(c.get("output_tokens") or 0 for c in calls),
        served_models=dict(Counter(c.get("served_model") or c.get("model") for c in calls)), fallbacks=sum(bool(c.get("fallback")) for c in calls))
    out = dict(cases=Path(a.cases).name, cases_version=spec.get("version"), planner=a.planner, model=getattr(planner, "model", tasklayer.KEYWORD_VERSION),
               effort=getattr(planner, "effort", None), verify_feedback=not a.no_verify_feedback, only=a.only,
               catalog_hash=tasklayer.catalog_hash(tasklayer.catalog()), t_wall=datetime.now().isoformat(timespec="seconds"),
               summary=summary, rows=rows)
    s = summary
    print(f"\nplan：{s['plan_correct']}/{s['plan_n']} 对；执行错了 {s['plan_wrong_execution']}，该做没做 {s['plan_refused']}，"
          f"有歧义选择反问 {s['plan_acceptable_ask']}；分类 {s['by_cat']}", file=sys.stderr)
    print(f"recovery：{s['recovery_correct']}/{s['recovery_n']} 对" + ("" if not a.no_verify_feedback else "（不给验证反馈）"), file=sys.stderr)
    if not a.no_save:
        d = REPO / "evals" / "results"
        d.mkdir(parents=True, exist_ok=True)
        tag = out["model"].replace("/", "_") + ("_noverify" if a.no_verify_feedback else "") + (f"_only{len(plans) + len(recs)}" if only else "")
        path = d / f"{a.planner}_{tag}_{datetime.now():%Y%m%d_%H%M%S}.json"
        path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
        print(f"写进 {path.relative_to(REPO)}", file=sys.stderr)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
