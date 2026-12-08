"""抓法规则库：规则是不是解释得了现在物体库里写的抓法；查表的规矩；一次运行怎么变成一条证据。不碰硬件。"""

import json
import math
import re

import pytest
import yaml

from nexarm_rt import config, library, strategy
from nexarm_rt.backends.p2 import LAUNCHER, P2Backend
from nexarm_rt.runlog import RunLog

from test_p2_adapter import pytestmark as _needs_p2
from test_p2_adapter import testbox  # noqa: F401  （假硬件上的"新物体"）

has_p2 = _needs_p2


def test_rules_reproduce_every_grasp_written_in_the_object_library():
    """现有四个物体、每个摆法：规则给的抓法（怎么下去、怎么合爪、悬停多高）和物体库里手写的一样。规则库是从它们总结出来的，对不上就是总结错了。"""
    seen = 0
    for oid in library.list_ids("objects"):
        od = library.obj(oid)
        for pose in (list(od.get("poses") or {}) or [None]):
            var = (od.get("poses") or {}).get(pose) if od.get("poses") else {}
            fields = P2Backend._variant_fields(od, var, pose)
            e = strategy.explain(od, pose, None, fields)
            assert e["agrees"], (oid, pose, e["method"], e["pinned"])
            if e["method"]["descent"] == "table":            # 离桌面的余量也来自规则
                assert fields["table_clearance"] == e["params"]["clearance_k"], (oid, pose)
            if e["method"]["descent"] == "guarded":          # 往下探的开始高度、松手高度也来自规则
                assert fields["grasp_k"] == e["params"]["start_k"], (oid, pose)
                if "place_k" in e["params"]:                     # 软物体那条规则不管松手高度（挂件用示范的）
                    assert fields["place_k"] == e["params"]["place_k"], (oid, pose)
            seen += 1
    assert seen >= 6


def test_thresholds_are_the_same_numbers_as_the_code_they_mirror():
    from nexarm_rt import register

    assert strategy.ELONG_MIN == pytest.approx(math.exp(register.AXIS_MIN_ELONG))
    k_range = re.search(r"^K_RANGE = \(([-\d.]+), ([-\d.]+)\)", LAUNCHER.read_text(), re.M)
    assert float(k_range.group(2)) == strategy.NORMAL_K_MAX
    from nexarm_rt.backends import p2

    assert float(k_range.group(1)) == p2.GRASP_K_MIN


def test_first_matching_rule_decides_and_unknown_facts_match_nothing():
    soft = strategy.resolve(dict(native=False, rigidity="soft", has_demo=True, tall_at_demo=False, elongated=False))
    assert soft["method"] == dict(close="full", descent="table", hover="normal", orient="unreliable")
    assert soft["by"]["descent"] == "soft_table_depth@1" and soft["params"] == {"clearance_k": 0.06}
    assert "soft_guarded_descent@1" not in soft["rules"]                       # 真机试了 1 次更浅，退掉了
    assert soft["by"]["close"] == "soft_full_close@1" and "demo_close_to_command@1" not in soft["rules"]      # 软的排在前面，后面那条没用上
    assert "soft_limited_close@1" not in soft["rules"]                         # 被换掉的规则不再参与选择
    none = strategy.resolve(dict(native=False, rigidity=None, has_demo=None, tall_at_demo=None, elongated=None))
    assert none["method"] == dict(hover="normal") and set(none["missing"]) == {"descent", "close", "orient"}
    new = strategy.resolve(dict(native=False, rigidity="rigid", has_demo=False, elongated=True))                  # 没示范的新物体
    assert new["method"] == dict(descent="guarded", close="limited", hover="normal", orient="short_side")
    assert new["params"] == dict(start_k=0.35, place_k=0.0)


def test_facts_say_where_each_value_came_from():
    cup = library.obj("cup")
    f, src = strategy.facts(cup, "lying", dict(length=60.0, width=44.0))
    assert f == dict(native=False, rigidity="rigid", has_demo=False, tall_at_demo=None, elongated=False, pose="lying")
    assert src["material"] == "user" and src["elongated"] == "measured" and src["rigidity"] == "derived:material"
    assert strategy.facts(cup, None)[0]["has_demo"] is None                  # 认不出摆法：不知道有没有示范，不瞎猜
    assert strategy.facts(library.obj("toner"), "upright")[0]["tall_at_demo"] is True


def test_cli_lists_rules_with_evidence_and_answers_for_an_object(rt):
    rules = rt("lib", "rules")
    assert [r["rule"] for r in rules][:6] == ["native_p2@1", "soft_full_close@1", "soft_table_depth@1", "soft_guarded_descent@1", "soft_limited_close@1", "no_demo_guarded@1"]
    assert all(r["n"] == 0 for r in rules) and rules[3]["status"] == rules[4]["status"] == "retired"
    got = rt("lib", "strategy", "--object", "plush")
    assert got["method"]["close"] == "full" and got["by"]["close"] == "soft_full_close@1" and got["sources"]["material"] == "user"
    assert got["method"]["descent"] == "table"


def _table_at(monkeypatch, k):
    """假装这个位置量过桌面：桌面比抓取层低 −k 个 UP（None = 没有数据）。测试库里不带真机量的桌面点。"""
    from nexarm_rt import tablemap

    monkeypatch.setattr(tablemap, "table_k", lambda scene, x, y: None if k is None else dict(k=k, nearest_px=5.0, n_points=4))


def _soft_testbox(sandbox):
    p = next(sandbox.rglob("objects/testbox/object.yaml"))
    od = yaml.safe_load(p.read_text())
    od.update(material="soft", material_source="user", registered=dict(demo="2026-12-06T00:00:00"),
              grip=dict(mode="full"), grasp=dict(mode="table", clearance_k=0.06, k_up=0.2), place=dict(k_up=0.3))
    p.write_text(yaml.safe_dump(od, allow_unicode=True, sort_keys=False))


def _table_under_the_probe(rt, monkeypatch):
    """假串口默认没有桌面，往下探会走到上限。先空探一次读出开始高度，再把"桌面"放在它下面约 0.4 个 UP（和 test_p2_adapter 里的做法一样）。"""
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(3)][2]
    assert out["result"]["reason"] == "no_contact"
    rows = [json.loads(line) for line in (RunLog.current().dir / "p2/commands.jsonl").read_text().splitlines()]
    start = next(r["result"]["joints"] for r in rows if r["words"][0] == "descend")
    monkeypatch.setenv("RT_P2_FAKE_SHOULDER_FLOOR", f"{start[1] - 40}@{start[0]}")   # 只在这个物体底下（停靠姿态在放置垫上方，肩关节比这里低）
    rt("run", "next")
    rt("run", "stop")


@has_p2
def test_a_run_becomes_one_record_under_the_rules_it_used(rt, monkeypatch, testbox, sandbox):  # noqa: F811
    _soft_testbox(sandbox)
    _table_at(monkeypatch, -0.15)                      # 桌面在抓取层下 0.15：抓取高度应该是 −0.15 + 0.06 = −0.09，比示范的 0.2 深
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1900")
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(5)]
    assert [o.get("result", {}).get("status") for o in outs] == ["succeeded"] * 5, json.dumps(outs, ensure_ascii=False)[-1500:]
    run_dir = RunLog.current().dir
    pick = next(e["payload"] for e in RunLog.current().read_events() if e["kind"] == "skill_result" and e["payload"]["skill"] == "pick")
    st = pick["detail"]["strategy"]
    assert st["agrees"] and st["rules"][:2] == ["soft_full_close@1", "soft_table_depth@1"] and st["facts"]["rigidity"] == "soft"
    (rec,) = strategy.collect(run_dir)
    assert rec["rules_source"] == "run" and rec["rules"] == st["rules"] and rec["observed"] == dict(descent="fixed", close="full")
    assert rec["pick"]["depth"]["source"] == "table" and rec["pick"]["depth"]["k"] == pytest.approx(-0.09) and rec["pick"]["depth"]["demo_k"] == 0.2
    assert json.loads((run_dir / "p2/adapter.json").read_text())["grasp_k"] == pytest.approx(-0.09)
    assert rec["pick"]["status"] == "succeeded" and rec["place"]["status"] == "succeeded"
    assert (rec["pick"]["gripper"], rec["pick"]["command"]) == (1900, 2100)            # 软的：一路合到上限，顶住也不停
    assert rec["outcome"] == "not_verified" and rec["object"] == "testbox" and rec["located"]["length"] > 0
    assert "/" not in json.dumps({k: v for k, v in rec.items() if k != "t"})          # 记录里不带本机路径

    # 只收真机的运行；假硬件、模拟后端的不算证据
    assert strategy.sync()["added"] == 0
    monkeypatch.setattr(config, "is_real", lambda name: name in ("p2", "p2fake"))
    assert strategy.sync()["waiting"] == [run_dir.name]                               # 最新的一次还没结束：先不收
    rt("run", "stop")
    rt("run", "start", "--recipe", "testbox_to_pad")
    assert strategy.sync()["added"] == 1 and strategy.sync()["added"] == 0            # 不是最新的了：收进来，而且只收一次
    row = next(r for r in strategy.stats() if r["rule"] == "soft_full_close@1")
    assert (row["n"], row["picked"], row["placed"], row["verified"], row["objects"]) == (1, 1, 1, 0, ["testbox"])


@has_p2
@pytest.mark.parametrize("table, why", [(None, "没有桌面高度"), (0.3, "已经不比"), (-0.5, "低于允许的下限")])
def test_table_depth_falls_back_to_the_demonstrated_height_and_says_so(rt, monkeypatch, testbox, sandbox, table, why):  # noqa: F811
    """按桌面高度下降用不了的三种情况（没数据 / 算出来比示范还高 / 低于下限）：用示范的高度，写明原因；这次抓取不记到"按桌面高度"那条规则名下。"""
    _soft_testbox(sandbox)
    _table_at(monkeypatch, table)
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1900")
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(3)][2]
    assert out["result"]["status"] == "succeeded"
    ad = json.loads((RunLog.current().dir / "p2/adapter.json").read_text())
    assert ad["grasp_k"] == 0.2 and ad["depth"]["source"] == "demo" and why in ad["depth"]["why"] and ad["grasp_mode"] == "fixed"
    (rec,) = strategy.collect(RunLog.current().dir)
    assert rec["rules"] == [] and rec["observed"]["descent"] == "fixed" and rec["pick"]["depth"]["source"] == "demo"


@has_p2
def test_a_grasp_the_rules_would_not_have_chosen_is_recorded_but_counts_for_no_rule(rt, monkeypatch, testbox):  # noqa: F811
    """测试盒没填材质、没有示范，物体库里写的是项目二的"顶住就停"：规则会选往下探。记录留着，但不记到任何规则名下。"""
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1800")
    rt("run", "start", "--recipe", "testbox_to_pad")
    [rt("run", "next") for _ in range(3)]
    (rec,) = strategy.collect(RunLog.current().dir)
    assert rec["rules"] == [] and rec["method"] is None and rec["note"] and rec["observed"] == dict(descent="fixed", close="p2")
    assert rec["facts"]["has_demo"] is False and rec["pick"]["status"] == "succeeded"


@has_p2
def test_full_close_calls_a_thin_pinch_held_and_a_closed_gripper_empty(rt, monkeypatch, testbox, sandbox):  # noqa: F811
    """软物体合到底：读数停在 2085（越过项目二的"夹住"上限 2080，但没到真正夹空的 2094 以上）算夹住，而且搬运不因为它报掉了；一路合到底才算夹空。
    （2026-12-07 真机上 2090、2085 被这样判成夹住但没夹起来；本人考虑过改成 1949，撤回了，标准仍是 2091。）"""
    _soft_testbox(sandbox)
    _table_at(monkeypatch, -0.15)
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "2085")
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(4)]
    assert [o["result"]["status"] for o in outs] == ["succeeded"] * 4, json.dumps(outs, ensure_ascii=False)[-1500:]
    monkeypatch.delenv("RT_P2_FAKE_GRIP_STOP")
    rt("run", "stop")
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(3)][2]
    assert out["result"]["reason"] == "empty_grasp"


@has_p2
def test_probing_down_can_be_followed_by_a_full_close(rt, monkeypatch, testbox, sandbox):  # noqa: F811
    """往下探之后可以接"夹到底"（适配器支持；软物体那条规则 2026-12-07 真机试了 1 次后退掉了，物体库里现在没有物体这样写）。"""
    p = next(sandbox.rglob("objects/testbox/object.yaml"))
    od = yaml.safe_load(p.read_text())
    od.update(grip=dict(mode="full"), grasp=dict(mode="guarded", start_k=0.3), place=dict(k_up=0.3))
    p.write_text(yaml.safe_dump(od, allow_unicode=True, sort_keys=False))
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1900")
    _table_under_the_probe(rt, monkeypatch)
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(3)][2]
    assert out["result"]["status"] == "succeeded"
    (rec,) = strategy.collect(RunLog.current().dir)
    assert rec["observed"] == dict(descent="guarded", close="full") and rec["pick"]["command"] == 2100


@has_p2
def test_a_grasp_of_the_wrong_object_can_be_marked_and_stops_counting_as_evidence(rt, monkeypatch, testbox, sandbox):  # noqa: F811
    """真机 12-08 00:12："金属杯"那一件夹走的是挂件，记录却算成杯子的成功抓取。本人事后标：只往运行日志追加一条 operator 事件，
    记录从日志重算、原位替换，不手写；标了之后这条不算任何规则的证据。"""
    _soft_testbox(sandbox)
    _table_at(monkeypatch, -0.15)
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1900")
    monkeypatch.setattr(config, "is_real", lambda name: name in ("p2", "p2fake"))
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(5)]
    assert [o.get("result", {}).get("status") for o in outs] == ["succeeded"] * 5
    run = RunLog.current().run_id
    rt("run", "stop")
    rt("run", "start", "--recipe", "testbox_to_pad")                 # 让上一次不是最新的，sync 才收
    assert strategy.sync()["added"] == 1
    path = strategy.records_path()
    path.write_text(path.read_text() + json.dumps({"run": "r_other", "call": "c_0001", "rules": []}) + "\n")   # 后面还有别的记录
    (rec,) = [r for r in strategy.read_records() if r["run"] == run]
    assert rec["rules"] and rec["outcome"] == "not_verified" and rec["wrong_object"] is None
    used = rec["rules"][0]
    assert next(r for r in strategy.stats() if r["rule"] == used)["n"] == 1
    n_events = len((sandbox / "runs" / run / "events.jsonl").read_text().splitlines())

    with pytest.raises(SystemExit, match="不是夹错"):
        rt("lib", "wrong-object", "--run", run, "--actual", "testbox", "--why", "测试")
    with pytest.raises(SystemExit, match="物体库里没有"):
        rt("lib", "wrong-object", "--run", run, "--actual", "剪刀", "--why", "测试")
    with pytest.raises(SystemExit, match="要给 --run"):
        rt("lib", "wrong-object", "--run", run, "--actual", "挂件")
    out = rt("lib", "wrong-object", "--run", run, "--actual", "挂件", "--why", "手腕相机照片里夹爪里是挂件")
    assert out["actual"] == "plush" and out["recorded_as"] == "testbox" and out["no_longer_evidence_for"] == rec["rules"] and out["record_replaced"]

    evs = (sandbox / "runs" / run / "events.jsonl").read_text().splitlines()
    assert len(evs) == n_events + 1                                       # 原来的事件一条没动，只追加了一条
    ev = json.loads(evs[-1])
    assert ev["kind"] == "operator" and ev["payload"]["action"] == "wrong_object" and ev["payload"]["actual"] == "plush"
    rows = strategy.read_records()
    assert [r["run"] for r in rows] == [run, "r_other"]                   # 原位替换，没有多出一行
    new = rows[0]
    assert new["schema"] == 3 and new["outcome"] == "wrong_object" and new["rules"] == [] and new["wrong_object"]["actual"] == "plush"
    assert new["pick"] == rec["pick"] and "挂件" not in new["note"] and "plush" in new["note"]
    assert next(r for r in strategy.stats() if r["rule"] == used)["n"] == 0
    assert strategy.sync()["added"] == 0                                  # 已经在文件里：不会再收一次
