"""scripts/analyze_trials.py 和 stats.py：评测数字的口径。记录是模拟后端上真跑出来的，不手写。"""

import importlib.util
import json
import time
from pathlib import Path

import pytest

from nexarm_rt import config, library, stats, tasklayer, trial
from nexarm_rt.backends import get_backend

from test_trial import Person, Stops, go, spec_with

_spec = importlib.util.spec_from_file_location("analyze_trials", config.REPO / "scripts" / "analyze_trials.py")
at = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(at)


# ---------- 统计量：和 docs/eval-plan.md 第 4 节预先算的数对得上 ----------

def test_clopper_pearson_matches_the_plan():
    assert [round(x, 2) for x in stats.clopper_pearson(10, 10)] == [0.69, 1.0]
    assert [round(x, 2) for x in stats.clopper_pearson(8, 10)] == [0.44, 0.97]
    assert [round(x, 3) for x in stats.clopper_pearson(0, 10)] == [0.0, 0.308]
    assert stats.clopper_pearson(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        stats.clopper_pearson(11, 10)


def test_fisher_matches_the_plan():
    assert round(stats.fisher_two_sided(9, 10, 3, 10), 3) == 0.020
    assert round(stats.fisher_two_sided(10, 10, 5, 10), 3) == 0.033
    assert round(stats.fisher_two_sided(7, 10, 2, 10), 2) == 0.07
    assert round(stats.fisher_two_sided(8, 10, 4, 10), 2) == 0.17
    assert stats.fisher_two_sided(5, 10, 5, 10) == 1.0 and stats.fisher_two_sided(0, 0, 0, 0) == 1.0


def test_mann_whitney_exact():
    full = stats.mann_whitney_exact([float(i) for i in range(10)], [float(i) for i in range(10, 20)])
    assert full["u"] == 0 and full["p"] == pytest.approx(2 / 184756)                    # 完全分开：约 1.1e-5
    assert stats.mann_whitney_exact([1, 2, 3], [1, 2, 3])["p"] == 1.0                   # 并列用平均秩
    assert stats.mann_whitney_exact([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])["p"] == pytest.approx(0.1)   # 3 对 3 最小也只有 0.1
    assert stats.mann_whitney_exact([], [1.0])["p"] is None
    assert stats.mann_whitney_exact([float(i) for i in range(12)], [float(i) for i in range(12)])["p"] is None    # 太多不列举，也不拿近似顶上


def test_quantiles():
    assert stats.quantiles([]) is None
    assert stats.quantiles([3.0, 1.0, 2.0, 4.0]) == dict(n=4, median=2.5, q1=1.75, q3=3.25, min=1.0, max=4.0)


# ---------- 汇总 ----------

def several(dtypes, **over):
    """几次试验的一份规格（每次的顺序都一样，只有干扰不同）。"""
    rows = [dict(spec_with(d)["trials"][0], id=f"t{i:02d}") for i, d in enumerate(dtypes, 1)]
    return dict(spec_with("D0"), types=list(dtypes), trials=rows, **over)


def run(spec, tid, person, tmp_path, monkeypatch):
    """在一张新的模拟桌子上跑规格里的一次试验。"""
    n = len(list(config.runs_dir().glob("mock_world_shared_*"))) if config.runs_dir().exists() else 0
    monkeypatch.setenv("RT_MOCK_SHARED", f"{spec['id']}_{tid}_{n}")
    monkeypatch.setenv("RT_MOCK_SCENARIO", "four")      # 四件都在桌上；三件的规格（t1_1212_bcd）里没有的那件一直放着不动
    person.objects = sorted(spec["objects"])
    return go(spec, person, tmp_path, tid=tid)


def test_counts_only_the_first_started_non_void_record_of_each_trial(tmp_path, monkeypatch):
    spec = several(("D0", "D4", "D0", "D2"))
    run(spec, "t01", Person(start=""), tmp_path, monkeypatch)                       # 没确认：不算试验
    run(spec, "t01", Person(label="2"), tmp_path, monkeypatch)                      # 第一条算数的：人说都偏了 → 没成
    run(spec, "t01", Person(), tmp_path, monkeypatch)                               # 再跑一次成了：不算
    run(spec, "t02", Person(), tmp_path, monkeypatch)                               # D4：报了没放好 → 成
    run(spec, "t03", Stops("clear_pad", 2, KeyboardInterrupt()), tmp_path, monkeypatch)
    trial.mark_void(spec, "t03", "相机掉线")                                          # 作废：不进分母
    res = at.analyze(spec, "mock")
    assert (res["planned"], res["counted"], res["missing"]) == (4, 2, ["t03", "t04"])
    assert res["strict_success"]["k"] == 1 and res["strict_success"]["n"] == 2
    assert [(r["trial"], r["strict"]) for r in res["trials"]] == [("t01", False), ("t02", True)]
    assert [(x["trial"], x["strict"]) for x in res["extra"]] == [("t01", True)]
    assert [(x["trial"], x["why"]) for x in res["void"]] == [("t03", "相机掉线")] and [x["trial"] for x in res["not_started"]] == ["t01"]
    d4 = res["by_disturbance"]["D4"]
    assert res["by_disturbance"]["D0"]["n"] == 1 and (d4["k"], d4["n"], d4["applied"]) == (1, 1, 1)
    assert res["recovery_under_disturbance"]["k"] == 1 and res["recovery_under_disturbance"]["n"] == 1
    # 虚报：t01 四件系统都说放好了、人说偏了。验证器对标注：t01 四次"偏了/通过"；t02 三次"对/通过"，被拿走的那件一次"不在/不过"（重来时起点区找不到它，到不了验证）
    assert res["false_completion"]["trials"]["k"] == 1 and res["false_completion"]["objects"] == 4
    assert res["verifier"]["table"] == {"not_on_pad/fail": 1, "on_pad_off/pass": 4, "on_slot/pass": 3}
    assert res["verifier"]["caught"]["k"] == 1 and res["verifier"]["caught"]["n"] == 5 and len(res["verifier"]["false_pass"]) == 4
    assert res["objects_placed"]["k"] == 3 and res["objects_placed"]["n"] == 7
    assert any("还没有算数的记录" in w for w in res["warnings"]) and any("不是真机数字" in w for w in res["warnings"])
    assert any("重复跑" in w for w in res["warnings"]) and res["machine_s"]["strict"]["n"] == 1
    assert at.analyze(spec, "p2")["counted"] == 0                                    # 真机口径下，模拟后端的记录一条都不算
    assert "| t01 | D0 |" in at.text(res) and "还没有算数的记录" in at.text(at.analyze(spec, "p2"))


def test_look_finds_each_object_without_moving_and_its_use_during_the_eval_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("RT_MOCK_SHARED", "look")
    monkeypatch.setenv("RT_MOCK_SCENARIO", "four")
    sc = library.scene("desk_v1")
    be = get_backend("mock", tmp_path / "be", sc)
    spec = several(("D0",))
    blocked = trial.look(spec, None, be, sc)                                         # 机械臂不在拍照姿态：不看，也不去动它
    assert blocked["ok"] is False and blocked["error"] == "view_blocked" and not (trial.record_dir("unit") / "looks").exists()
    be.view("start")
    out = trial.look(spec, spec["trials"][0], be, sc)
    assert out["all_good"] and [(r["object"], r["cell"], r["found"], r["reachable"]) for r in out["objects"]] == \
        [("cup", "A", True, True), ("medbox_a", "B", True, True), ("plush", "C", True, True), ("toner", "D", True, True)]
    who = Person()
    w = who.world()
    w["objects"]["cup"]["region"] = "taken"
    w["objects"]["plush"]["x"] = 500.0                                               # 摆到手教覆盖范围外面去了
    who.save(w)
    out = trial.look(spec, None, be, sc)
    by = {r["object"]: r for r in out["objects"]}
    assert not out["all_good"] and (by["cup"]["found"], by["cup"]["why_not"]) == (False, "not_found") and by["plush"]["reachable"] is False
    assert json.loads(open(out["file"]).read())["objects"] == out["objects"] and be.arm_state()["pose"] == "park"
    assert at.analyze(spec, "mock")["looks"] == dict(total=2, during_eval=[], unreadable=[])
    half = trial.record_dir("unit") / "looks" / "look_20990101_000000.json"
    half.write_text('{"objects": [')                                                 # 写到一半的：汇总照出，列出来（第四轮审查：原来直接出错）
    res = at.analyze(spec, "mock")
    assert res["looks"]["total"] == 2 and [Path(x).name for x in res["looks"]["unreadable"]] == [half.name]
    half.unlink()        # 还没有算数的试验：都是之前看的
    time.sleep(1.05)                                                                 # 时间记到秒：之前看的和试验开始错开
    run(spec, "t01", Person(), tmp_path, monkeypatch)
    time.sleep(1.05)
    be2 =get_backend("mock", tmp_path / "be2", sc)
    be2.view("start")                                                                # 试验开始以后又看了一次
    trial.look(spec, None, be2, sc)
    res = at.analyze(spec, "mock")
    assert res["looks"]["total"] == 3 and len(res["looks"]["during_eval"]) == 1 and any("rt trial look" in w for w in res["warnings"])
    # 文档里给的 look 命令用的是热身规格：记在另一份规格名下的也要数到（审查指出原来只看本规格的目录，永远是 0）
    time.sleep(1.05)
    trial.look(dict(spec, id="warm"), None, be2, sc)
    res = at.analyze(spec, "mock")
    assert res["looks"]["total"] == 4 and [x["spec"] for x in res["looks"]["during_eval"]] == ["unit", "warm"]
    assert at.analyze(spec, "p2")["looks"]["total"] == 0                             # 别的后端上看的不算


def test_rejudges_with_the_current_code_and_says_when_the_verdict_changed(tmp_path, monkeypatch):
    spec = several(("D0",))
    rec = run(spec, "t01", Person(), tmp_path, monkeypatch)
    f = next(trial.record_dir("unit").glob("t01_*.json"))
    stored = json.loads(f.read_text())
    f.write_text(json.dumps(dict(stored, summary=dict(stored["summary"], strict=False))))      # 记录里存的结论和现在重算的不一样
    res = at.analyze(spec, "mock")
    assert rec["summary"]["strict"] and res["strict_success"]["k"] == 1 and res["rejudged"] == [dict(trial="t01", file=f.name, stored=False, now=True)]
    f.write_text(json.dumps(dict(stored, spec_seed=99)))                                       # 别的种子生成的规格跑出来的：不算
    again = at.analyze(spec, "mock")
    assert again["counted"] == 0 and again["skipped_files"][0]["why"] == "规格种子不一样"
    f.write_text(json.dumps(dict(stored, row=dict(stored["row"], order=stored["row"]["order"][::-1]))))      # 同名同种子、试验卡不一样（规格重新生成过）
    again = at.analyze(spec, "mock")
    assert again["counted"] == 0 and "试验卡" in again["skipped_files"][0]["why"]


def test_p_values_keep_significant_digits_and_bounds_are_rounded_once():
    assert at.sig(None) is None and at.sig(0.019769) == 0.01977 and at.sig(1.0825e-05) == 1.083e-05
    side = lambda name, k: dict(spec=name, task="T0", strict_success=at.rate(k, 10), trials=[])      # noqa: E731
    c = at.compare(side("b", 10), side("a", 0))
    assert c["strict"]["fisher_p"] == pytest.approx(1.083e-05, rel=1e-3) and c["strict"]["significant"]          # 原来存成 0.0
    assert "p = 1.083e-05（p < 0.05）" in at.compare_text(c)
    assert at.rate(9, 10)["ci95"] == [0.555, 0.997]                                  # 打印时不再取整一次（原来印成 0.56）


def test_more_than_two_voided_trials_is_flagged(tmp_path, monkeypatch):
    spec = several(("D0", "D0", "D0"))
    for tid in ("t01", "t02", "t03"):
        run(spec, tid, Stops("clear_pad", 1, KeyboardInterrupt()), tmp_path, monkeypatch)
        trial.mark_void(spec, tid, "串口掉线")
        run(spec, tid, Person(), tmp_path, monkeypatch)
    res = at.analyze(spec, "mock")
    assert res["counted"] == 3 and len(res["void"]) == 3
    assert any("最多重跑 2 次" in w and "t03" in w and "t01" not in w for w in res["warnings"])


def test_compare_two_groups_and_main_writes_next_to_the_spec(tmp_path, monkeypatch, capsys):
    a, b = several(("D0", "D0")), several(("D0", "D0"), task="T0")
    b["id"] = "other"
    for tid in ("t01", "t02"):
        run(a, tid, Person(), tmp_path, monkeypatch)
        run(b, tid, Person(label="3"), tmp_path, monkeypatch)
    for name, spec in (("ea", a), ("eb", b)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "spec.json").write_text(json.dumps(spec))
    capsys.readouterr()
    assert at.main(["--spec", str(tmp_path / "ea/spec.json"), "--compare", str(tmp_path / "eb/spec.json"), "--backend", "mock"]) == 0
    out = json.loads(next((tmp_path / "ea/results").glob("analysis_mock_*.json")).read_text())
    c = out["compare"]
    assert (c["strict"]["a"]["k"], c["strict"]["b"]["k"]) == (2, 0) and c["strict"]["fisher_p"] == pytest.approx(0.3333, abs=1e-4)
    assert c["strict"]["significant"] is False and "任务不一样" in c["notes"][0] and c["machine_s_strict"]["mann_whitney"]["p"] is None
    printed = capsys.readouterr().out
    assert "没到 0.05，不能说显著" in printed and "严格成功：2/2（95% 区间 0.158–1.000）" in printed and "验证器对人工标注" in printed
    assert at.main(["--spec", str(tmp_path / "ea/spec.json"), "--backend", "mock", "--no-save"]) == 0
    assert len(list((tmp_path / "ea/results").glob("*.json"))) == 1


# ---------- 登记进仓库的那两份规格 ----------

def test_the_registered_specs_are_what_their_seeds_generate():
    """规格文件是预先登记的一部分：手改过、或者生成器变了没重新登记，这里会不过。"""
    def seeded(spec, made):
        """登记的是第 1 版规格：由种子定的部分（试验卡和别的字段）要和现在生成的逐字相同。第 2 版多了 recovery、少了那四个没人读的字段；
        旧文件里那四个字段的值要和代码实际做的一样（不然文件说的和跑的不是一回事）。"""
        assert spec["spec_version"] == 1 and made["spec_version"] == trial.SPEC_VERSION == 2
        assert {k: spec[k] for k in trial.LEGACY_KNOBS} == trial.fixed_knobs() and trial.knob_problems(spec) == []
        assert trial.spec_arm(spec) == trial.spec_arm(made) == ("keyword", "policy") and not set(trial.LEGACY_KNOBS) & set(made)
        drop = ("spec_version", "recovery", *trial.LEGACY_KNOBS)
        return {k: v for k, v in spec.items() if k not in drop} == {k: v for k, v in made.items() if k not in drop}

    t1 = trial.load_spec(config.REPO / "evals/t1_1212/spec.json")
    types = [t for t in trial.D_TYPES for _ in range(2)]
    assert seeded(t1, trial.make_spec("t1_1212_bcd", 20261212, ["medbox_a", "cup", "toner"], list("BCD"), types, pose_object="toner"))
    # 热身规格也登记了（2026-12-12 减到三件、三格时一起重新生成的，见 evals/t1_1212/prereg.md 第 2 节）
    warm = trial.load_spec(config.REPO / "evals/t1_1212/warmup_spec.json")
    assert seeded(warm, trial.make_spec("t1_warm_1212_bcd", 20261211, ["medbox_a", "cup", "toner"], list("BCD"), ["D0", "D2", "D3"], pose_object="toner",
                                        task="T1-warmup"))
    t0 = trial.load_spec(config.REPO / "evals/t0_1212/b_spec.json")
    assert seeded(t0, trial.make_spec("t0b_1212", 20261213, ["medbox_a"], list("ABCD"), ["D0"] * 10, task="T0"))


def test_the_registered_t1_spec_runs_through_on_mock_when_everything_works(tmp_path, monkeypatch):
    """十次试验的每一种干扰都走得通：模拟后端上系统不出错、人照提示做，十次都该是严格成功。"""
    spec = trial.load_spec(config.REPO / "evals/t1_1212/spec.json")
    for t in spec["trials"]:
        run(spec, t["id"], Person(), tmp_path, monkeypatch)
    res = at.analyze(spec, "mock")
    assert res["strict_success"]["k"] == 10 and res["strict_success"]["n"] == 10 and not res["missing"]
    assert {d: (v["k"], v["n"]) for d, v in res["by_disturbance"].items()} == {d: (2, 2) for d in trial.D_TYPES}
    assert res["recovery_under_disturbance"]["k"] == 8 and res["recovery_under_disturbance"]["n"] == 8 and res["false_completion"]["objects"] == 0
    assert res["objects_placed"]["k"] == 28 and res["objects_placed"]["n"] == 28          # 三件 × 10，两次 D4 各有一件本来就该报"没放好"


# ---------- 条件：不同条件的记录不合在一起算 ----------

def scripted(monkeypatch, spec):
    """同一份规格换一个规划器（测试用的 scripted，排出来的顺序和 keyword 一样）：试验卡逐字相同，条件不同。"""
    plans = {t["instruction"]: {"recipes": [f"{o.split('_')[0]}_to_pad" for o in t["order"]], "unsupported": [], "clarify": ""} for t in spec["trials"]}
    monkeypatch.setitem(tasklayer.PLANNERS, "scripted", lambda: tasklayer.ScriptedPlanner(plans=plans))
    return dict(spec, planner="scripted")


def legacy(path):
    """把一条记录改回这次改动之前的样子：没有 conditions、condition_id。"""
    rec = json.loads(path.read_text())
    path.write_text(json.dumps({k: v for k, v in rec.items() if k not in ("conditions", "condition_id")}, ensure_ascii=False))


def test_two_arms_under_one_spec_id_are_reported_apart_never_pooled(tmp_path, monkeypatch, capsys, rt):
    spec = several(("D0", "D0"))
    other = scripted(monkeypatch, spec)
    run(spec, "t01", Person(label="2"), tmp_path, monkeypatch)                      # keyword 组：t01 没成
    time.sleep(1.05)
    a = run(other, "t01", Person(), tmp_path, monkeypatch)                          # 另一组：同一个试验编号，不是"重复跑"
    run(other, "t02", Person(), tmp_path, monkeypatch)
    kw, sc = trial.condition_id(trial.planned_conditions(spec)), a["condition_id"]
    assert kw != sc and a["conditions"]["planner"] == dict(name="scripted") and trial.record_mismatch(spec, a) is None
    assert "另一组条件" in trial.record_mismatch(spec, a, kw) and trial.record_mismatch(spec, a, sc) is None
    with pytest.raises(at.MixedConditions):                                         # 不给条件就不算：不替人挑，也不合并
        at.analyze(spec, "mock")
    k, s = at.by_condition(spec, "mock")
    assert (k["condition"]["condition_id"], k["counted"], k["strict_success"]["k"], k["missing"], k["extra"]) == (kw, 1, 0, ["t02"], [])
    assert (s["condition"]["condition_id"], s["counted"], s["strict_success"]["k"], s["missing"]) == (sc, 2, 2, [])
    assert [(r["planner"], r["model"], r["recovery"], r["condition_id"]) for r in s["trials"]] == [("scripted", None, "policy", sc)] * 2
    assert k["trials"][0]["planner"] == "keyword" and k["trials"][0]["model"] == tasklayer.KEYWORD_VERSION
    assert any("别的条件" in w and sc in w for w in k["warnings"]) and [x["condition_id"] for x in s["other_conditions"]] == [kw]
    assert at.by_condition(spec, "mock", condition=sc)[0]["counted"] == 2
    with pytest.raises(SystemExit, match="没有条件"):
        at.by_condition(spec, "mock", condition="0000000000")
    f = tmp_path / "e" / "spec.json"
    f.parent.mkdir()
    f.write_text(json.dumps(spec))
    capsys.readouterr()
    assert at.main(["--spec", str(f), "--backend", "mock"]) == 0
    printed = capsys.readouterr().out
    assert "不合在一起算" in printed and printed.count("## unit（mock") == 2 and f"条件 {kw}：规划器 keyword" in printed and f"条件 {sc}：规划器 scripted" in printed
    saved = json.loads(next((f.parent / "results").glob("analysis_mock_*.json")).read_text())
    assert saved["mixed_conditions"] and [x["condition"]["condition_id"] for x in saved["arms"]] == [kw, sc] and "strict_success" not in saved
    with pytest.raises(SystemExit, match="--condition"):                            # 比较也一样：先说清是哪一组
        at.main(["--spec", str(f), "--compare", str(f), "--backend", "mock", "--no-save"])
    with pytest.raises(SystemExit, match="--compare-condition"):
        at.main(["--spec", str(f), "--condition", kw, "--compare", str(f), "--backend", "mock", "--no-save"])
    assert at.main(["--spec", str(f), "--condition", kw, "--compare", str(f), "--compare-condition", sc, "--backend", "mock", "--no-save"]) == 0
    assert "严格成功 0/1 对 2/2" in capsys.readouterr().out                           # 同一份规格的两组直接比
    # 进度也按组：默认看这份规格现在跑会落在的那一组，另一组跑过的不算"跑过了"
    st = rt("trial", "status", "--spec", str(f), "--backend", "mock")
    assert (st["done"], st["of"], st["condition"]["condition_id"], st["condition"]["current"]) == (1, 2, kw, True)
    assert [(r["records"], r["other_conditions"]) for r in st["trials"]] == [(1, 1), (0, 1)] and st["trials"][1]["counted"] is None
    assert [(x["condition_id"], x["planner"], x["done"], x["records"], x["current"]) for x in st["arms"]] == [(kw, "keyword", 1, 1, True), (sc, "scripted", 2, 2, False)]
    st = rt("trial", "status", "--spec", str(f), "--backend", "mock", "--condition", sc)
    assert (st["done"], st["condition"]["planner"], st["condition"]["current"]) == (2, "scripted", False)
    with pytest.raises(SystemExit, match="没有条件"):
        rt("trial", "status", "--spec", str(f), "--backend", "mock", "--condition", "0000000000")


def test_records_from_before_conditions_were_recorded_form_their_own_legacy_arm(tmp_path, monkeypatch, capsys):
    spec = several(("D0", "D0"))
    run(spec, "t01", Person(), tmp_path, monkeypatch)
    run(spec, "t02", Person(label="2"), tmp_path, monkeypatch)
    before = at.analyze(spec, "mock")
    for p in trial.record_dir("unit").glob("t0*.json"):
        legacy(p)
    res = at.analyze(spec, "mock")                                                  # 只有旧记录：照旧是一份，数字和带条件时一样
    old = res["condition"]["condition_id"]
    assert res["condition"] == dict(condition_id="6b152fd10c", planner="keyword", model="keyword-v1", recovery="policy", legacy=True, records=2)
    assert res["conditions"] == dict(planner=dict(name="keyword", model="keyword-v1"), **trial.LEGACY, legacy=True)
    assert all(res[k] == before[k] for k in ("counted", "strict_success", "by_disturbance", "objects_placed", "false_completion", "verifier"))
    assert [(r["trial"], r["strict"], r["planner"], r["recovery"]) for r in res["trials"]] == [("t01", True, "keyword", "policy"), ("t02", False, "keyword", "policy")]
    assert "旧记录" in at.text(res) and not any("条件" in w for w in res["warnings"]) and res["provenance"]["libraries_hash"] == []
    # 现在同样的设置再跑：验证器、定位器的版本旧记录没记，不当成同一组（不是"重复跑"，也不补进旧的那一组）
    time.sleep(1.05)
    new = run(spec, "t02", Person(), tmp_path, monkeypatch)
    assert new["condition_id"] != old and new["conditions"]["verifier_version"] and new["conditions"]["locator_version"]
    o, n = at.by_condition(spec, "mock")
    assert (o["condition"]["legacy"], o["counted"], o["strict_success"]["k"], o["extra"]) == (True, 2, 1, [])
    assert (n["condition"]["legacy"], n["counted"], n["strict_success"]["k"], n["missing"]) == (False, 1, 1, ["t01"])
    # A 组（外部脚本）的旧记录：一组，和现在的外部记录同一个记号（它冻结的代码改没改由 frozen_code 查，不拆组）
    ext = dict(runner=dict(kind="external"), plan=dict(planner="external"), started_run=True)
    assert trial.record_conditions(ext) == dict(runner="external", legacy=True)
    assert trial.record_condition_id(ext) == trial.condition_id(trial.conditions(dict(spec, runner=dict(kind="external")))) != old
