"""闭环在模拟后端上的行为：选配方 → 执行 → 验证 → 失败后按规则处理。"""

import json

import pytest

from nexarm_rt import config
from nexarm_rt.runlog import KINDS, RunLog


def start(rt, monkeypatch, scenario, recipe="medbox_to_pad"):
    monkeypatch.setenv("RT_MOCK_SCENARIO", scenario)
    return rt("run", "start", "--recipe", recipe, "--instruction", "把药盒放到垫子上", "--why", "目的地是垫子")


def test_nominal_succeeds_first_attempt(rt, monkeypatch):
    start(rt, monkeypatch, "nominal")
    out = rt("run", "all")
    assert out["phase"] == "succeeded" and out["attempt"] == 1
    assert out["verify"]["verdict"] == "pass"
    s = rt("log")
    assert s["skill_calls"] == 5 and s["by_status"] == {"succeeded": 5} and s["verifications"] == ["pass"]
    assert s["llm_calls"] == 1 and s["faults"] == 0


def test_step_by_step_matches_run_all(rt, monkeypatch):
    start(rt, monkeypatch, "nominal")
    names = []
    for _ in range(10):
        out = rt("run", "next")
        names.append(out.get("result", {}).get("skill", "verify"))
        if out["phase"] != "running":
            break
    assert names == ["view", "locate", "pick", "place", "view", "verify"] and out["phase"] == "succeeded"


def test_empty_grasp_retries_and_succeeds(rt, monkeypatch):
    start(rt, monkeypatch, "empty_grasp_once")
    out = rt("run", "all")
    assert out["phase"] == "succeeded" and out["attempt"] == 2
    assert rt("log")["by_status"] == {"succeeded": 7, "failed": 1}   # 第一次 2 成 1 败，第二次 5 步全成


def test_verifier_catches_object_taken_back_then_retry_succeeds(rt, monkeypatch):
    """技能说放好了，东西却被拿回了原处：验证器判失败，系统重试，第二次成功。"""
    start(rt, monkeypatch, "returned_once")
    out = rt("run", "all")
    assert out["phase"] == "succeeded" and out["attempt"] == 2
    assert rt("log")["verifications"] == ["fail", "pass"]


def test_verifier_ignores_skill_claims(rt, monkeypatch):
    """place 声称成功（claims.object_at_slot = true），实际掉了：验证器必须判 fail。"""
    start(rt, monkeypatch, "lie_placed")
    out = rt("run", "all")
    evs = RunLog.current().read_events()
    place = next(e["payload"] for e in evs if e["kind"] == "skill_result" and e["payload"]["skill"] == "place")
    assert place["status"] == "succeeded" and place["claims"]["object_at_slot"] is True
    first_verify = next(e["payload"] for e in evs if e["kind"] == "verify")
    assert first_verify["verdict"] == "fail" and first_verify["reason"] == "object_missing"
    assert out["phase"] == "needs_decision" and out["reason"] == "not_found"     # 重试时起点区也找不到了，交给任务层


def test_misplaced_measured_and_handed_to_task_layer(rt, monkeypatch):
    start(rt, monkeypatch, "misplaced")
    out = rt("run", "all")
    assert out["phase"] == "needs_decision" and out["options"] == ["restart", "abort"]
    m = out["verify"]["measured"]
    assert out["verify"]["reason"] == "placement_off" and 20 < abs(m["across_mm"]) < 24 and abs(m["along_mm"]) < 1
    assert rt("run", "next")["event"] == "blocked"                               # 没做决定之前不会再动
    with pytest.raises(SystemExit):
        rt("run", "resume", "restart")                                           # 这不是要人放行的情况
    assert rt("run", "decide", "abort", "--why", "偏差超差，交给人看")["phase"] == "aborted"


def test_attempts_exhausted(rt, monkeypatch):
    start(rt, monkeypatch, "always_empty")
    out = rt("run", "all")
    assert out["phase"] == "failed" and out["event"] == "attempts_exhausted" and out["attempt"] == 3


def test_fault_goes_to_operator_and_blocks_motion(rt, monkeypatch):
    """运动故障：状态 unknown，不自动重试；在人放行并 recover 之前，会动的技能都被拒绝。"""
    start(rt, monkeypatch, "fault_on_pick")
    out = rt("run", "all")
    assert out["phase"] == "needs_operator" and out["status"] == "unknown"
    assert rt("run", "status")["pending_unknown"] is True
    assert rt("skill", "park")["reason"] == "pending_unknown"
    with pytest.raises(SystemExit):
        rt("run", "decide", "restart")                                           # 任务层无权放行
    assert rt("skill", "recover")["status"] == "succeeded"
    assert rt("run", "resume", "restart", "--why", "检查过，舵机正常")["phase"] == "running"
    assert rt("run", "all")["phase"] == "succeeded"
    assert rt("log")["operator_events"] == 1


def test_stop_file_refuses_motion(rt, monkeypatch):
    start(rt, monkeypatch, "nominal")
    rt("run", "stop")
    out = rt("run", "next")
    assert out["result"]["status"] == "refused" and out["phase"] == "needs_operator" and out["reason"] == "stop_requested"


def test_camera_moved_goes_to_operator(rt, monkeypatch):
    start(rt, monkeypatch, "camera_moved")
    out = rt("run", "all")
    assert out["phase"] == "needs_operator" and out["reason"] == "camera_moved"


def test_stale_and_superseded_observation_refused(rt, monkeypatch, sandbox):
    start(rt, monkeypatch, "nominal")
    rt("run", "next")
    rt("run", "next")
    obs = config.runs_dir() / RunLog.current().run_id / "observations.jsonl"
    row = json.loads(obs.read_text())
    row["t_mono_ns"] -= int(3600e9)
    obs.write_text(json.dumps(row) + "\n")
    assert rt("skill", "pick", "--target", "obs_0001")["reason"] == "stale_observation"
    assert rt("skill", "pick", "--target", "obs_0009")["reason"] == "unknown_observation"


def test_reverse_recipe(rt, monkeypatch):
    start(rt, monkeypatch, "on_pad", recipe="medbox_to_start")
    assert rt("run", "all")["phase"] == "succeeded"


def test_event_log_schema(rt, monkeypatch):
    start(rt, monkeypatch, "empty_grasp_once")
    rt("run", "all")
    evs = RunLog.current().read_events()
    assert [e["seq"] for e in evs] == list(range(1, len(evs) + 1))
    assert all(set(e) == {"v", "run_id", "seq", "t_wall", "t_mono_ns", "kind", "call_id", "parent", "payload"} for e in evs)
    assert {e["kind"] for e in evs} <= set(KINDS) and evs[0]["kind"] == "instruction"
    assert all(a["t_mono_ns"] <= b["t_mono_ns"] for a, b in zip(evs, evs[1:]))
    calls = [e["call_id"] for e in evs if e["kind"] == "skill_call"]
    results = [e["call_id"] for e in evs if e["kind"] == "skill_result"]
    assert calls == results and len(set(calls)) == len(calls)
