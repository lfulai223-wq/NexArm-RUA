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


def test_round_object_is_not_judged_on_angle(sandbox, rt):
    """物体库里写了 yaw_free 的物体，验证器不查角度（圆杯子的轮廓角度没有意义）；没写的照查。"""
    import yaml

    from nexarm_rt import library, verify
    from nexarm_rt.backends.base import Detection, Observation

    class Fake:
        name = "fake"

        def arm_state(self):
            return dict(ok=True, pose=library.scene("desk_v1")["regions"]["pad"]["view_pose"])     # 在放置垫的拍照姿态（2026-12-12 起是 park）

        def observe(self, region, objects):
            return Observation(True, detections=[Detection(objects[0], region, dict(x=391.8, y=98.0, yaw=80.0), True)])

    sc = library.scene("desk_v1")
    goal = dict(type="object_at_slot", object="medbox_a", slot="pad_1")
    assert verify.verify_goal(goal, Fake(), sc)["reason"] == "placement_off"
    p = sandbox / "lib/objects/medbox_a/object.yaml"
    d = yaml.safe_load(p.read_text())
    d["shape"] = {"yaw_free": True}
    p.write_text(yaml.safe_dump(d, allow_unicode=True))
    got = verify.verify_goal(goal, Fake(), sc)
    assert got["verdict"] == "pass" and got["tolerance"]["angle_deg"] is None


def test_upright_tall_object_is_judged_at_its_base(sandbox, rt):
    """立着的高物体：观测里给了底的位置（base_px）就按底量，并写明量的是哪个点。数字是 2026-12-07 01:02 立着放下的瓶子。"""
    from nexarm_rt import library, verify
    from nexarm_rt.backends.base import Detection, Observation

    class Fake:
        name = "fake"
        extra: dict = {}

        def arm_state(self):
            return dict(ok=True, pose=library.scene("desk_v1")["regions"]["pad"]["view_pose"])     # 在放置垫的拍照姿态（2026-12-12 起是 park）

        def observe(self, region, objects):
            return Observation(True, detections=[Detection(objects[0], region, dict(x=387.7, y=86.3, yaw=16.3), True, extra=dict(self.extra))])

    sc = library.scene("desk_v1")
    goal = dict(type="object_at_slot", object="medbox_a", slot="pad_1")
    got = verify.verify_goal(goal, Fake(), sc)
    assert got["reason"] == "placement_off" and got["measured"]["point"] == "center" and abs(got["measured"]["across_mm"]) > 15
    Fake.extra = {"base_px": {"x": 387.9, "y": 98.8}}
    got = verify.verify_goal(goal, Fake(), sc)
    assert got["verdict"] == "pass" and got["measured"]["point"] == "base" and abs(got["measured"]["across_mm"]) < 5


def test_locate_splits_an_object_that_touches_a_bigger_one():
    """登记过的小物体贴着一个大物体：和空桌面做差后连成一块，直接找不到；按形状拆开后能找回来，并标明是拆出来的。"""
    import cv2
    import numpy as np

    from nexarm_rt import register

    rng = np.random.default_rng(0)
    empty = (np.full((360, 640, 3), (120, 170, 200), np.float32) + rng.normal(0, 2, (360, 640, 3))).clip(0, 255).astype(np.uint8)
    alone = empty.copy()
    cv2.circle(alone, (200, 200), 15, (60, 60, 70), -1)
    fp = register.candidates(alone, empty)[0]
    app = register.build_appearance([fp])
    both = empty.copy()
    cv2.rectangle(both, (300, 120), (400, 170), (230, 160, 40), -1)          # 大的：蓝盒子
    cv2.circle(both, (350, 186), 15, (60, 60, 70), -1)                       # 小的贴在它下沿（重叠得再多，中间没有"腰"就拆不开）
    assert all(not register.match(c, app)["match"] for c in register.candidates(both, empty))      # 连成一块，对不上
    got = register.locate(both, empty, app)
    assert got is not None and got.get("split") and abs(got["center"][0] - 350) < 6 and abs(got["center"][1] - 186) < 6, got
    assert register.locate(alone, empty, app).get("split") is None           # 单独放着时不走拆分
    # 那一整块如果本身就是库里另一个登记过的物体，就不拆开找（2026-12-07 真机：躺着的瓶子被拆开，瓶口那块被当成杯子抓走）
    whole = register.build_appearance([c for c in register.candidates(both, empty) if c["area"] > 3000])
    assert register.locate(both, empty, app, rivals=[whole]) is None


def test_detection_centre_must_lie_in_the_region_itself():
    from nexarm_rt import register

    start = {"x": [236, 379], "y": [143, 266]}
    assert register.in_bounds([329.3, 227.3], start) and register.in_bounds([385, 140], start)
    assert not register.in_bounds([404.0, 107.4], start)          # 2026-12-06 真机：这是放置垫上的杯子
