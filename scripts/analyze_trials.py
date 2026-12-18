"""评测试验的汇总：读 runs/trials/<规格>/ 里的记录，按预先登记的口径算数。不碰硬件，不改记录。

    .venv/bin/python scripts/analyze_trials.py --spec evals/t1_1212/spec.json                 # 真机记录（默认只算 p2 后端的）
    .venv/bin/python scripts/analyze_trials.py --spec evals/t1_1212/spec.json --compare evals/t0_1212/a_spec.json
    … --backend mock        拿模拟后端的记录试脚本（结果不是评测数字，文件名里带后端名）
    … --no-save             只打印
    … --condition ID        只算这一组条件（condition_id）；--compare-condition ID 是 --compare 那份规格的

口径（和 evals/<规格>/prereg.md 一致，改口径要改那份文件并写明日期）：
  - 每个试验编号只算**第一条**"开始了、没作废"的记录；后面再跑的不算，列在 extra 里。没开始的（没确认、排不出计划）不算试验。
  - **不同条件的记录不合在一起算**（2026-12-18）：记录的身份是（试验编号，condition_id）——规划器及其配置、恢复方式、验证、次数、复查、
    验证器和定位器的版本（trial.ARM_KEYS）。一份规格名下有几组条件的记录时每组各报一份并提醒；"第一条"是每组里的第一条。
    这之前写的记录没有记条件，按当时的固定做法推（trial.record_conditions，标 legacy）。速度、提交、库的哈希不拆组，不一样时提醒。
  - 作废的列出原因，不进分母。作废只限设备故障，由本人在试验结束时当场定。
  - 成功 = trial.summarize 的 strict，用这个脚本运行时的判定代码重算；和记录里存的不一样时列在 rejudged 里。
  - rt trial look 只在定格子时用；第一次算数的试验开始以后再用的次数会列出来。
  - 按件、按次验证的比例（放好了几件、验证器对标注）只报数不配区间：同一次试验里的几件不独立。
  - 区间是 Clopper–Pearson 95%（只用在按试验算的比例上）；两组比较是 Fisher 精确检验（成功率）和 Mann–Whitney 精确检验（耗时）；p ≥ 0.05 不说"显著"。

结果写进 <规格所在目录>/results/analysis_<后端>_<时间>.json（进 git，数字从这里追溯）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from nexarm_rt import config, stats, trial  # noqa: E402

ANALYSIS_VERSION = 2        # 2（2026-12-18）：按条件分组，结果和每一行带条件


class MixedConditions(ValueError):
    """这份规格名下有几组条件的记录，又没说算哪一组。analyze 不替人挑，也不合在一起算。"""


def load_records(spec: dict, backend: str, runs: Path | None = None) -> dict:
    """{试验编号: [记录, …]}（按文件名里的时间排），只留指定后端、同一个规格种子的。每条带上它的条件（_cid、_conditions）；
    arms：这些记录分属哪几组条件。"""
    d = (runs or config.runs_dir()) / "trials" / spec["id"]
    out: dict = {t["id"]: [] for t in spec["trials"]}
    skipped = []
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            # 半截的记录：不让整份汇总跟着出错，也不悄悄跳过——列出来，并且在最前面提醒（它可能就是该算数的那一条）
            skipped.append(dict(file=p.name, why="读不出来（文件不完整？）", unreadable=True))
            continue
        why = (f"后端是 {rec.get('backend')}" if rec.get("trial") in out and rec.get("backend") != backend else trial.record_mismatch(spec, rec))
        if why:
            skipped.append(dict(file=p.name, why=why))
            continue
        cond = trial.record_conditions(rec)
        out[rec["trial"]].append(dict(rec, _file=p.name, _sha256=hashlib.sha256(p.read_bytes()).hexdigest(), _conditions=cond, _cid=trial.condition_id(cond)))
    # 写到一半留下的临时文件：旁边那条记录是旧的（多半是开始时留的底），完整的内容可能在这里面
    skipped += [dict(file=p.name, why="写到一半留下的临时文件（旁边那条记录可能是旧的）", unreadable=True) for p in sorted(d.glob("*.json.tmp"))] if d.exists() else []
    return dict(by_trial=out, skipped=skipped, arms=trial.arms([r for recs in out.values() for r in recs]))


def pick(recs: list[dict]) -> dict:
    """一个试验编号下算哪条：第一条开始了、没作废的。"""
    counted, void, not_started, extra = None, [], [], []
    for r in recs:
        sm = trial.summarize(r)
        r["_summary"] = sm
        if not sm["started"]:
            not_started.append(dict(file=r["_file"], stopped=r.get("stopped")))
        elif sm["void"]:
            void.append(dict(file=r["_file"], why=r.get("void")))
        elif counted is None:
            counted = r
        else:
            extra.append(dict(file=r["_file"], strict=sm["strict"]))
    return dict(counted=counted, void=void, not_started=not_started, extra=extra)


PROVENANCE = ("libraries_hash", "machine_hash", "catalog_hash")       # 不拆组的出处：一组里不一样时提醒（旧记录没有，是 None）


def rate(k: int, n: int) -> dict:
    lo, hi = stats.clopper_pearson(k, n)
    return dict(k=k, n=n, rate=round(k / n, 3) if n else None, ci95=[round(lo, 3), round(hi, 3)])


def sig(p: float | None) -> float | None:
    """p 值存 4 位有效数字（原来四舍五入到小数点后 4 位，10/10 对 0/10 的 1.08e-5 存成了 0.0）。"""
    return None if p is None else float(f"{p:.4g}")


def share(k: int, n: int) -> dict:
    """按件、按次验证的比例：同一次试验里的几件不独立，只报数，不配区间。"""
    return dict(k=k, n=n, rate=round(k / n, 3) if n else None)


def verdict_class(v: str | None) -> str:
    return "pass" if v == "pass" else "fail" if v == "fail" else "other"


def analyze(spec: dict, backend: str, runs: Path | None = None, condition: str | None = None) -> dict:
    """一组条件的汇总。condition 不给：记录都是同一组时照算；有几组就不算（MixedConditions），由调用方每组各算一次。"""
    loaded = load_records(spec, backend, runs)
    arms = loaded["arms"]
    if condition is None and len(arms) > 1:
        raise MixedConditions(f"{spec['id']} 名下有 {len(arms)} 组条件的记录（{' '.join(a['condition_id'] for a in arms)}），不合在一起算：给 condition")
    by_trial = loaded["by_trial"] if condition is None else {k: [r for r in v if r["_cid"] == condition] for k, v in loaded["by_trial"].items()}
    rows, voids, extras, not_started, rejudged = [], [], [], [], []
    for t in spec["trials"]:
        got = pick(by_trial[t["id"]])
        voids += [dict(trial=t["id"], **v) for v in got["void"]]
        extras += [dict(trial=t["id"], **v) for v in got["extra"]]
        not_started += [dict(trial=t["id"], **v) for v in got["not_started"]]
        r = got["counted"]
        if r is None:
            continue
        sm = r["_summary"]
        if (r.get("summary") or {}).get("strict") != sm["strict"]:
            rejudged.append(dict(trial=t["id"], file=r["_file"], stored=(r.get("summary") or {}).get("strict"), now=sm["strict"]))
        rows.append(dict(trial=t["id"], file=r["_file"], sha256=r["_sha256"], started=r.get("started"), disturbance=sm["disturbance"]["type"],
                         applied=sm["disturbance"]["applied"], strict=sm["strict"], failed_checks=[k for k, v in sm["checks"].items() if not v],
                         placed=sm["placed"], expected_placed=sm["expected_placed"], false_completions=sm["false_completions"],
                         stopped=r.get("stopped"), interventions=r.get("interventions") or None,
                         external=bool(sm.get("external")), self_report_correct=sm.get("self_report_correct"),
                         script_sha256=(r.get("runner") or {}).get("script_sha256"), code_sha256=(r.get("runner") or {}).get("code_sha256"),
                         code_files=(r.get("runner") or {}).get("code_files"), code_links=(r.get("runner") or {}).get("code_links") or [],
                         machine_s=(sm["seconds"] or {}).get("machine"), human_s=(sm["seconds"] or {}).get("human"), skill_calls=sm["skill_calls"],
                         faults=sm["faults"], refusals=sm["refusals"], model_calls=sm["model_calls"], verify_vs_label=sm["verify_vs_label"],
                         code=(r.get("code") or {}).get("head"), dirty=bool((r.get("code") or {}).get("dirty")), speed_k=r.get("speed_k"),
                         **{k: v for k, v in trial.condition_brief(r["_conditions"]).items() if k != "legacy"},
                         **{k: r["_conditions"].get(k) for k in PROVENANCE}))

    n = len(rows)
    ok = [r for r in rows if r["strict"]]
    by_type = {}
    for d in trial.D_TYPES:
        sub = [r for r in rows if r["disturbance"] == d]
        if sub:
            by_type[d] = dict(rate(sum(r["strict"] for r in sub), len(sub)), applied=sum(bool(r["applied"]) for r in sub) if d != "D0" else None)
    # 干扰下的恢复：只算干扰真的做了的那些试验（没做成的在 not_applied 里，照实列）
    hit = [r for r in rows if r["disturbance"] != "D0" and r["applied"]]
    vl = [x | dict(trial=r["trial"]) for r in rows for x in r["verify_vs_label"]]
    table = Counter((x["label"], verdict_class(x["verdict"])) for x in vl)
    bad = [x for x in vl if x["label"] != "on_slot"]            # 人说没放好的
    good = [x for x in vl if x["label"] == "on_slot"]
    out = dict(
        analysis_version=ANALYSIS_VERSION, spec=spec["id"], spec_seed=spec["seed"], task=spec.get("task"), backend=backend,
        # 这一份算的是哪一组条件。conditions 是这一组第一条算数的记录里记的全文（出处那几项各次试验可能不一样，见 provenance）
        condition=next((a for a in arms if a["condition_id"] == (condition or (arms[0]["condition_id"] if arms else None))), None),
        conditions=next((r["_conditions"] for want in ([rows[0]["file"]] if rows else [None]) for recs in by_trial.values() for r in recs
                         if r.get("started_run") and want in (None, r["_file"])), None),
        other_conditions=[a for a in arms if condition is not None and a["condition_id"] != condition],
        provenance={k: sorted({str(r[k]) for r in rows if r[k] is not None}) for k in PROVENANCE},
        made=datetime.now().isoformat(timespec="seconds"), judge=dict(record_version=trial.RECORD_VERSION, code=trial.git_state()["head"]),
        planned=len(spec["trials"]), counted=n, missing=[t["id"] for t in spec["trials"] if t["id"] not in {r["trial"] for r in rows}],
        strict_success=rate(len(ok), n), by_disturbance=by_type,
        recovery_under_disturbance=dict(rate(sum(r["strict"] for r in hit), len(hit)),
                                        not_applied=[r["trial"] for r in rows if r["disturbance"] != "D0" and not r["applied"]]),
        objects_placed=share(sum(r["placed"] for r in rows), sum(r["expected_placed"] for r in rows)),
        false_completion=dict(trials=rate(sum(bool(r["false_completions"]) for r in rows), n), objects=sum(len(r["false_completions"]) for r in rows)),
        failed_checks=dict(Counter(c for r in rows for c in r["failed_checks"])),
        stopped=dict(Counter(r["stopped"] for r in rows if r["stopped"])),
        interventions=[dict(trial=r["trial"], what=r["interventions"]) for r in rows if r["interventions"]],
        # A 组（外部脚本）没有验证器：这一栏里的"判定"是脚本自己最后说的放没放好，kind 标出来，文字里也换说法
        external=any(r["external"] for r in rows), scripts=sorted({str(r["code_sha256"] or r["script_sha256"]) for r in rows if r["external"]}),
        # 冻结的代码改没改：所有开始了的 A 组记录都拿来对，作废的、重复跑的也算（只看算数的那几条，第一条作废以后改的代码就看不出来）
        frozen_code=frozen_code([dict(started=r.get("started"), code_files=(r.get("runner") or {}).get("code_files"),
                                      code_links=(r.get("runner") or {}).get("code_links") or [],
                                      code_sha256=(r.get("runner") or {}).get("code_sha256"), script_sha256=(r.get("runner") or {}).get("script_sha256"))
                                 for recs in by_trial.values() for r in recs if r.get("runner") and r.get("started_run")]),
        verifier=dict(
            kind="self_report" if any(r["external"] for r in rows) else "verifier",
            checks=len(vl), table={f"{lab}/{v}": c for (lab, v), c in sorted(table.items())},
            caught=share(sum(verdict_class(x["verdict"]) != "pass" for x in bad), len(bad)),           # 人说没放好，验证器也没放行
            false_pass=[x for x in bad if verdict_class(x["verdict"]) == "pass"],
            false_fail=share(sum(verdict_class(x["verdict"]) != "pass" for x in good), len(good))),    # 人说放好了，验证器不认
        machine_s=dict(all=stats.quantiles([r["machine_s"] for r in rows if r["machine_s"] is not None]),
                       strict=stats.quantiles([r["machine_s"] for r in ok if r["machine_s"] is not None])),
        skill_calls=stats.quantiles([r["skill_calls"] for r in rows if r["skill_calls"] is not None]),
        safety=dict(faults=sum(r["faults"] for r in rows), refusals=dict(Counter(str(x.get("reason") if isinstance(x, dict) else x) for r in rows for x in r["refusals"]))),
        model_calls=sum(r["model_calls"] for r in rows),
        code=dict(heads=sorted({str(r["code"]) for r in rows}), dirty_trials=[r["trial"] for r in rows if r["dirty"]], speed_k=sorted({str(r["speed_k"]) for r in rows})),
        void=voids, extra=extras, not_started=not_started, rejudged=rejudged, skipped_files=loaded["skipped"], trials=rows)
    out["looks"] = looks(spec, rows, runs, backend)
    out["warnings"] = warnings(out)
    return out


def looks(spec: dict, rows: list[dict], runs: Path | None, backend: str) -> dict:
    """rt trial look（不动机械臂看一眼每件认不认得出）用了几次；落在算数的试验期间的单独列出来——摆好以后先看一遍等于筛掉了认不出的情况。"""
    # 所有规格名下的都算：文档里给的 look 命令用的是热身规格（同样的物体、同样的格子），只看本规格的目录就永远数不到
    d = (runs or config.runs_dir()) / "trials"
    seen, bad = [], []
    for p in sorted(d.glob("*/looks/look_*.json")) if d.exists() else []:
        try:
            k = json.loads(p.read_text())
        except (OSError, ValueError):
            bad.append(str(p.relative_to(d)))       # 半截的文件：不让整份汇总跟着出错，列出来
            continue
        if k.get("backend") == backend and {o["object"] for o in k.get("objects") or []} & set(spec["objects"]):
            seen.append(dict(t=k["t"], spec=k.get("spec"), trial=k.get("trial")))
    seen.sort(key=lambda x: x["t"])
    first = min((r["started"] for r in rows if r["started"]), default=None)
    return dict(total=len(seen), during_eval=[x for x in seen if first is not None and x["t"] >= first], unreadable=bad)


def frozen_code(rows: list[dict]) -> dict:
    """A 组冻结的代码在试验之间变没变。以第一次试验开始时目录里的代码文件为准（那就是冻结的那一批）：
    changed = 那一批里后来内容变了或者没了的文件——冻结的代码改过；new = 后来才出现的代码文件（脚本运行时自己写出来的 .py / .sh 就是这种），
    单独列，不算改过；unreadable = 读不了、没法比的；links = 指向目录的符号链接（里面的代码没有算进哈希）。
    老记录（code_files 只是文件名的列表）没有逐个文件的哈希，退回去比整批的哈希。"""
    rows = sorted(rows, key=lambda r: r["started"] or "")
    if not rows:
        return dict(changed=[], new=[], unreadable=[], links=[], by="none")
    if not all(isinstance(r.get("code_files"), dict) for r in rows):
        shas = sorted({str(r["code_sha256"] or r["script_sha256"]) for r in rows})
        return dict(changed=["（整批哈希不一样）"] if len(shas) > 1 else [], new=[], unreadable=[], links=[], by="whole_hash")
    base = rows[0]["code_files"]
    changed = sorted({f for r in rows[1:] for f, h in base.items() if r["code_files"].get(f) != h})
    new = sorted({f for r in rows[1:] for f in r["code_files"] if f not in base})
    return dict(changed=changed, new=new, unreadable=sorted({f for r in rows for f, h in r["code_files"].items() if h is None}),
                links=sorted({x for r in rows for x in r["code_links"]}), by="files")


def warnings(res: dict) -> list[str]:
    w = []
    if res.get("other_conditions"):
        w.append(f"这份规格名下还有 {len(res['other_conditions'])} 组别的条件的记录（"
                 + "；".join(f"{a['condition_id']} {a['planner']}（{a['model']}）恢复 {a['recovery']}，{a['records']} 条" for a in res["other_conditions"])
                 + "）。它们没有算进这一份：不同条件的试验不合在一起报。")
    diff = {k: v for k, v in (res.get("provenance") or {}).items() if len(v) > 1}
    if diff:
        w.append(f"这一组的试验之间出处不一样（库、machine.yaml 或模型看到的清单变过）：{diff}")
    bad = [x["file"] for x in res["skipped_files"] if x.get("unreadable")]
    if bad:
        w.append(f"有 {len(bad)} 个记录文件读不出来（不完整？），没有算进去：{' '.join(bad)}。它可能是某次试验该算数的第一条记录，要人看一下。")
    if res["missing"]:
        w.append(f"规格里有 {len(res['missing'])} 个试验还没有算数的记录：{' '.join(res['missing'])}。现在的数字是中途的，不是预先登记的那个 n。")
    if len(res["code"]["heads"]) > 1:
        w.append(f"试验不是从同一个提交跑的：{res['code']['heads']}")
    if res["code"]["dirty_trials"]:
        w.append(f"这些试验跑的时候代码或库有没提交的改动：{' '.join(res['code']['dirty_trials'])}")
    if len(res["code"]["speed_k"]) > 1:
        w.append(f"试验的速度倍率不一样：{res['code']['speed_k']}")
    if res["extra"]:
        w.append(f"有 {len(res['extra'])} 条重复跑的记录没算进去（每个试验只算第一条）。")
    if res["rejudged"]:
        w.append(f"有 {len(res['rejudged'])} 条记录用现在的判定代码重算以后结论变了，见 rejudged。")
    if res["recovery_under_disturbance"]["not_applied"]:
        w.append(f"这些试验的干扰没做成（没轮到那一步，或者本人跳过了）：{' '.join(res['recovery_under_disturbance']['not_applied'])}")
    if res["looks"].get("unreadable"):
        w.append(f"有 {len(res['looks']['unreadable'])} 个 rt trial look 的记录读不出来，没有数进去：{' '.join(res['looks']['unreadable'])}")
    if res["looks"]["during_eval"]:
        w.append(f"第一次算数的试验开始以后还用过 {len(res['looks']['during_eval'])} 次 rt trial look（哪份规格名下的都算；预先登记里说算数的试验不先看）。")
    if len(res["void"]) > 2:
        over = sorted(res["void"], key=lambda v: v["file"].split("_", 1)[1])[2:]
        w.append(f"作废了 {len(res['void'])} 条。预先登记：最多重跑 2 次，超过以后的作废不再重跑（n 就少于计划的数）。"
                 f"第 3 条起作废的试验 {' '.join(sorted({v['trial'] for v in over}))} 如果有重跑的记录，按登记不该算进去——现在算进去了，报数时要手动去掉并说明。")
    fc = res.get("frozen_code") or {}
    if fc.get("changed"):
        w.append(f"A 组冻结的代码在试验之间改过：{' '.join(fc['changed'])}。按预先登记改了就是另一个系统，这些试验不能合在一起报。")
    if fc.get("new"):
        w.append(f"A 组目录里在第一次试验之后多出了代码文件：{' '.join(fc['new'])}。脚本运行时自己写出来的不算改过；是人或 agent 后加的就算，要对着会话记录看一下。")
    if fc.get("unreadable"):
        w.append(f"A 组目录里这些代码文件读不了，改没改过比不出来：{' '.join(fc['unreadable'])}")
    if fc.get("links"):
        w.append(f"A 组目录里有指向目录的符号链接：{' '.join(fc['links'])}。里面的代码没有算进冻结的哈希，改没改过这里看不到。")
    if res["backend"] not in config.REAL_BACKENDS:
        w.append(f"这是 {res['backend']} 后端的记录，不是真机数字。")
    return w


def compare(a: dict, b: dict) -> dict:
    """两份汇总的比较。只在两边都有数的时候算。"""
    sa, sb = a["strict_success"], b["strict_success"]
    ta = [r["machine_s"] for r in a["trials"] if r["strict"] and r["machine_s"] is not None]
    tb = [r["machine_s"] for r in b["trials"] if r["strict"] and r["machine_s"] is not None]
    p = stats.fisher_two_sided(sa["k"], sa["n"], sb["k"], sb["n"]) if sa["n"] and sb["n"] else None
    mw = stats.mann_whitney_exact(ta, tb)
    note = []
    if a.get("task") != b.get("task"):
        note.append(f"两边的任务不一样（{a.get('task')} 和 {b.get('task')}），成功率不是同一个任务上的对比，只能分开报。")
    return dict(a=a["spec"], b=b["spec"], strict=dict(a=sa, b=sb, fisher_p=sig(p), significant=p is not None and p < 0.05),
                machine_s_strict=dict(a=stats.quantiles(ta), b=stats.quantiles(tb), mann_whitney=dict(mw, p=sig(mw["p"])),
                                      significant=mw["p"] is not None and mw["p"] < 0.05),
                notes=note)


def text(res: dict) -> str:
    s = res["strict_success"]
    lines = [f"## {res['spec']}（{res['backend']}，算数的 {res['counted']}/{res['planned']}）", ""]
    if res.get("conditions"):
        lines.append(f"- {trial.condition_text(res['conditions'])}")
    lines += [f"- {w}" for w in res["warnings"]] + ([""] if res["warnings"] else [])
    if not res["counted"]:
        return "\n".join([*lines, "还没有算数的记录。"])

    def pr(r: dict) -> str:
        return f"{r['k']}/{r['n']}" + (f"（95% 区间 {r['ci95'][0]:.3f}–{r['ci95'][1]:.3f}）" if r["n"] and "ci95" in r else "")      # 存的就是 3 位，不再取整一次

    lines += [f"- 严格成功：{pr(s)}",
              # 做成几次也写出来：干扰没做成的那次是照 D0 跑的，只写 1/2 看不出来
              "- 按干扰：" + "，".join(f"{d} {v['k']}/{v['n']}" + ("" if v.get("applied") is None else f"（干扰做成 {v['applied']} 次）")
                                   for d, v in res["by_disturbance"].items()),
              f"- 干扰做成了的试验里恢复：{pr(res['recovery_under_disturbance'])}",
              f"- 该放好的物体放好了：{pr(res['objects_placed'])}（按件；同一次试验里的几件不独立，不配区间）",
              f"- 虚报完成（系统说放好了、实际没有）：{res['false_completion']['trials']['k']} 次试验、{res['false_completion']['objects']} 件",
              (f"- 脚本自己的说法对人工标注（{res['verifier']['checks']} 次；这一组没有验证器，脚本的说法不决定成功）：人说没放好的 {pr(res['verifier']['caught'])} 它也没说放好；"
               f"人说放好了的 {pr(res['verifier']['false_fail'])} 它没说放好；它说放好了其实没有的 {len(res['verifier']['false_pass'])} 次" if res.get("external") else
               f"- 验证器对人工标注（{res['verifier']['checks']} 次验证）：人说没放好的 {pr(res['verifier']['caught'])} 没被放行；"
               f"人说放好了的 {pr(res['verifier']['false_fail'])} 被判不过；放行了没放好的 {len(res['verifier']['false_pass'])} 次")]
    if res["machine_s"]["all"]:
        m, ms = res["machine_s"]["all"], res["machine_s"]["strict"]
        lines.append(f"- 机器用时（不含等人）：全部中位数 {m['median']} 秒（{m['min']}–{m['max']}）" + (f"；成功的中位数 {ms['median']} 秒（n = {ms['n']}）" if ms else ""))
    lines += [f"- 没过的检查：{res['failed_checks'] or '无'}；中途停下：{res['stopped'] or '无'}；计划外插手：{len(res['interventions'])} 次",
              f"- 安全：故障 {res['safety']['faults']} 次，拒绝 {res['safety']['refusals'] or '无'}；模型调用 {res['model_calls']} 次",
              f"- 作废 {len(res['void'])} 条，重复跑没算的 {len(res['extra'])} 条", "",
              "| 试验 | 干扰 | 做成 | 严格 | 放好 | 没过的检查 | 机器秒 |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['trial']} | {r['disturbance']} | {'—' if r['disturbance'] == 'D0' else '是' if r['applied'] else '否'} | {'是' if r['strict'] else '否'} "
              f"| {r['placed']}/{r['expected_placed']} | {' '.join(r['failed_checks']) or '—'} | {r['machine_s']} |" for r in res["trials"]]
    return "\n".join(lines)


def compare_text(c: dict) -> str:
    st, tm = c["strict"], c["machine_s_strict"]
    lines = [f"## 比较：{c['a']} 对 {c['b']}", ""] + [f"- {n}" for n in c["notes"]]
    lines.append(f"- 严格成功 {st['a']['k']}/{st['a']['n']} 对 {st['b']['k']}/{st['b']['n']}，Fisher 精确检验 p = {st['fisher_p']}"
                 + ("" if st["fisher_p"] is None else "（p < 0.05）" if st["significant"] else "（没到 0.05，不能说显著）"))
    if tm["a"] and tm["b"]:
        p = tm["mann_whitney"]["p"]
        lines.append(f"- 成功试验的机器用时中位数 {tm['a']['median']} 秒对 {tm['b']['median']} 秒，Mann–Whitney p = {p}"
                     + ("" if p is None else "（p < 0.05）" if tm["significant"] else "（没到 0.05，不能说显著）"))
    return "\n".join(lines)


def by_condition(spec: dict, backend: str, runs: Path | None = None, condition: str | None = None) -> list[dict]:
    """这份规格的汇总，每组条件一份（通常就一份）。condition 给了就只算那一组；没有那一组的记录就停下，不拿别的组顶上。"""
    arms = load_records(spec, backend, runs)["arms"]
    if condition is not None:
        if condition not in {a["condition_id"] for a in arms}:
            raise SystemExit(f"{spec['id']}（{backend}）没有条件 {condition} 的记录。有的：{' '.join(a['condition_id'] for a in arms) or '（还没有开始了的记录）'}")
        return [analyze(spec, backend, runs, condition)]
    if len(arms) <= 1:
        return [analyze(spec, backend, runs)]
    return [analyze(spec, backend, runs, a["condition_id"]) for a in arms]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--compare", help="另一份规格：两组的成功率和耗时比较")
    ap.add_argument("--backend", default="p2", choices=sorted(config.BACKENDS))
    ap.add_argument("--runs", help="记录所在的 runs 目录（默认是这个仓库的 runs/）")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--condition", help="只算这一组条件（condition_id）。规格名下有几组条件的记录时，不给就每组各报一份")
    ap.add_argument("--compare-condition", help="--compare 那份规格算哪一组条件")
    a = ap.parse_args(argv)

    runs = Path(a.runs) if a.runs else None
    spec = trial.load_spec(a.spec)
    got = by_condition(spec, a.backend, runs, a.condition)
    if len(got) > 1:
        note = (f"{spec['id']} 名下有 {len(got)} 组条件的记录。下面每组各报一份，**不合在一起算**；只看一组：--condition "
                + " / ".join(r["condition"]["condition_id"] for r in got))
        print(f"## 注意\n\n- {note}\n")
        if a.compare:
            raise SystemExit("两组比较要先说清是哪一组条件：加 --condition")
    print("\n\n".join(text(r) for r in got))
    res = got[0]
    out = dict(res) if len(got) == 1 else dict(analysis_version=ANALYSIS_VERSION, spec=spec["id"], backend=a.backend, made=res["made"],
                                               mixed_conditions=True, warnings=[note], arms=got)
    if a.compare:
        others = by_condition(trial.load_spec(a.compare), a.backend, runs, a.compare_condition)
        if len(others) > 1:
            raise SystemExit(f"{others[0]['spec']} 名下有 {len(others)} 组条件的记录，比较要说清是哪一组：--compare-condition "
                             + " / ".join(r["condition"]["condition_id"] for r in others))
        other = others[0]
        print("\n" + text(other))
        out["compare"] = dict(compare(res, other), other=other)
        print("\n" + compare_text(out["compare"]))
    if not a.no_save:
        d = Path(a.spec).resolve().parent / "results"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"analysis_{a.backend}_{datetime.now():%Y%m%d_%H%M%S}.json"
        f.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
        print(f"\n写到 {f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
