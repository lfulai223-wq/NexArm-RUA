"""rt queue：按顺序抓放几个物体。模拟后端上测规矩（确认一次、最多试 2 次、失败跳过、要人处理就停、多件默认不验证），假硬件上测一遍通路。"""

import json

import pytest

from nexarm_rt import cli, config, queue
from nexarm_rt.runlog import RunLog

from test_p2_adapter import p2_words
from test_p2_adapter import pytestmark as has_p2
from test_p2_adapter import testbox  # noqa: F401


def events(run_id):
    return RunLog(config.runs_dir() / run_id).read_events()


def test_names_resolve_to_objects_and_recipes_or_the_queue_refuses(rt):
    got = queue.resolve(["药盒", "medbox_a", "杯子"])
    assert [(g["object"], g["recipe"]) for g in got] == [("medbox_a", "medbox_to_pad"), ("medbox_a", "medbox_to_pad"), ("cup", "cup_to_pad")]
    with pytest.raises(SystemExit, match="没有这个叫法"):
        queue.resolve(["药盒", "手机"])


def test_multi_item_default_is_no_verification_and_says_so(rt):
    out = rt("queue", "药盒", "药盒", "--yes")
    assert out["ok"] and out["counts"] == {"done_unverified": 2} and out["verify"] is False
    assert len({i["run_id"] for i in out["items"]}) == 2                                    # 每一件是一次自己的运行
    for i in out["items"]:
        evs = events(i["run_id"])
        assert not [e for e in evs if e["kind"] == "verify"]                                # 没调验证器
        assert [e["payload"]["skill"] for e in evs if e["kind"] == "skill_result"] == ["view", "locate", "pick", "place"]
        chk = [e["payload"] for e in evs if e["kind"] == "source_check"]                    # 放完在原地复查了起点区：已经没有它
        assert [(c["verdict"], c["region"]) for c in chk] == [("left", "start")] and i["source_check"] == "left"
    assert json.loads(open(out["summary_file"]).read())["items"][0]["phase"] == "done_unverified"
    assert rt("log")["phase"] == "done_unverified"


def test_verify_flag_runs_the_verifier(rt):
    out = rt("queue", "药盒", "--yes", "--verify")
    assert out["counts"] == {"succeeded": 1} and out["items"][0]["verify"] == "pass" and out["items"][0]["across_mm"] == 0.0


def test_one_automatic_retry_then_skip_and_carry_on(rt, monkeypatch):
    monkeypatch.setenv("RT_MOCK_SCENARIO", "empty_grasp_once")
    out = rt("queue", "药盒", "--yes")
    assert out["items"][0]["phase"] == "succeeded" and out["items"][0]["attempts"] == 2      # 夹空一次，自动重来一次，成了
    monkeypatch.setenv("RT_MOCK_SCENARIO", "always_empty")
    out = rt("queue", "药盒", "药盒", "--yes")
    assert [(i["phase"], i["attempts"], i["reason"]) for i in out["items"]] == [("failed", 2, "empty_grasp")] * 2   # 配方写的是 3 次，队列收紧到 2 次；第二件照跑
    assert out["ok"] and out["stopped"] is None


def test_keep_order_retries_not_found_on_the_spot_then_skips(rt):
    out = rt("queue", "杯子", "药盒", "--yes", "--keep-order")    # 模拟的桌面上没有杯子
    assert [(i["phase"], i.get("reason")) for i in out["items"]] == [("aborted", "not_found"), ("done_unverified", None)]
    evs = [e["payload"] for e in events(out["items"][0]["run_id"]) if e["kind"] == "executor"]
    assert [e["event"] for e in evs] == ["start", "step_ok", "needs_decision", "restart", "step_ok", "needs_decision", "abort"]
    assert evs[3]["by"] == evs[-1]["by"] == "policy" and not [e for e in events(out["items"][0]["run_id"]) if e["kind"] == "llm_call"]


def test_anything_that_needs_a_person_stops_the_whole_queue(rt, monkeypatch):
    monkeypatch.setenv("RT_MOCK_SCENARIO", "fault_on_pick")
    out = rt("queue", "药盒", "药盒", "药盒", "--yes")
    assert not out["ok"] and out["stopped"] == "needs_operator"
    assert [i["phase"] for i in out["items"]] == ["needs_operator", "not_run", "not_run"]
    monkeypatch.setenv("RT_MOCK_SCENARIO", "nominal")
    with pytest.raises(SystemExit, match="等人处理"):           # 上一次还没由人放行：新的队列不开始（不能靠另开一次运行绕过去）
        cli.main(["queue", "药盒", "--yes"])
    rt("run", "resume", "abort", "--why", "测试")
    assert rt("queue", "药盒", "--yes")["ok"]


def test_an_unreadable_arm_is_reported_as_such_and_stops_the_queue(rt, monkeypatch):
    """真机 12-07 22:51、22:55：从臂的串口不在，每一件都报 gripper_not_open、各试 2 次跳过，0.3 秒走完，看不出是线的问题。
    读不到就说读不到：开始前读不到，队列不开始；半路读不到（线掉了），安全门报 arm_unreadable，交给人，整个队列停下。"""
    from nexarm_rt.backends.mock import MockBackend

    real = MockBackend.arm_state
    gone = dict(ok=False, pose="unknown", gripper="unknown", detail={"error": "命令没有返回 JSON：could not open port"})
    monkeypatch.setattr(MockBackend, "arm_state", lambda self: dict(gone))
    before = set(config.runs_dir().glob("r_*")) if config.runs_dir().exists() else set()
    out = rt("queue", "药盒", "药盒", "--yes")
    assert out["started"] is False and out["reason"] == "arm_unreadable" and "could not open port" in out["error"]
    assert set(config.runs_dir().glob("r_*")) == before                    # 一次运行都没开

    reads = {"n": 0}

    def drops_after_the_first_read(self):
        reads["n"] += 1
        return real(self) if reads["n"] == 1 else dict(gone)

    monkeypatch.setattr(MockBackend, "arm_state", drops_after_the_first_read)
    out = rt("queue", "药盒", "药盒", "--yes")
    assert out["stopped"] == "needs_operator" and [(i["phase"], i.get("reason")) for i in out["items"]] == [
        ("needs_operator", "arm_unreadable"), ("not_run", None)]
    gate = [e["payload"] for e in events(out["items"][0]["run_id"]) if e["kind"] == "gate"]
    assert gate[-1]["refusal"] == "arm_unreadable" and gate[-1]["checks"][-1] == {"check": "gripper_not_holding", "passed": False}


def test_nothing_moves_without_the_one_confirmation(rt, monkeypatch):
    before = set(config.runs_dir().glob("r_*")) if config.runs_dir().exists() else set()
    out = rt("queue", "药盒")                                   # 测试里没有终端：等于没同意
    assert out == dict(ok=False, started=False, reason="not_confirmed", plan=out["plan"]) and out["plan"][0]["recipe"] == "medbox_to_pad"
    assert set(config.runs_dir().glob("r_*")) == before


def test_real_backend_needs_the_terminal_confirmation_and_the_motion_flag(monkeypatch):
    monkeypatch.setenv("RT_BACKEND", "p2")
    with pytest.raises(SystemExit, match="--allow-motion"):
        cli.main(["queue", "药盒"])
    with pytest.raises(SystemExit, match="不接受 --yes"):
        cli.main(["queue", "药盒", "--yes", "--allow-motion"])


@has_p2
def test_queue_on_fake_hardware_ends_after_the_release(rt, monkeypatch, testbox):  # noqa: F811
    monkeypatch.setenv("RT_BACKEND", "p2fake")
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1800")
    monkeypatch.setenv("RT_P2_FAKE_FRONT_AFTER", str(config.lib_dir() / "scenes/desk_v1/empty_start.png"))   # 放下之后起点区是空的
    out = rt("queue", "测试盒", "--yes", "--no-verify")
    assert out["counts"] == {"done_unverified": 1} and out["items"][0]["source_check"] == "left", out
    rows, sent = p2_words(config.runs_dir() / out["items"][0]["run_id"])
    assert sent[sent.index("carry"):] == ["carry", "rtlocate"]               # 放下之后只在原地拍一张复查起点区，没有再动、没有去拍垫子
    assert rows[-1]["words"][6] == "0"                                        # 复查只认整块轮廓（后面还跟着支架相机竖直线的消失点）
    assert rows[-2]["words"][0] == "rtstate"                                  # 拍之前读一次姿态：机械臂确实在拍照姿态
    carry = next(r for r in rows if r["words"][0] == "carry")
    assert "--to-start" not in carry["words"] and carry["result"]["at"] == "park", carry   # 松手后停在 park，不绕到起始姿势
    chk = [e["payload"] for e in events(out["items"][0]["run_id"]) if e["kind"] == "source_check"]
    assert [c["verdict"] for c in chk] == ["left"] and not [e for e in events(out["items"][0]["run_id"]) if e["kind"] == "verify"]
    from nexarm_rt import strategy

    assert [r["outcome"] for r in strategy.collect(config.runs_dir() / out["items"][0]["run_id"])] == ["not_verified"]   # 离开了起点区 ≠ 放好了


@has_p2
def test_fake_hardware_object_still_there_after_the_release_is_retried_then_given_up(rt, monkeypatch, testbox):  # noqa: F811
    # 假相机一直是同一张起点区照片：放下之后物体"还在原处"（真机 12-07 毛绒挂件夹空却判成夹住的样子）
    monkeypatch.setenv("RT_BACKEND", "p2fake")
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1800")
    out = rt("queue", "测试盒", "--yes", "--no-verify")
    assert [(i["phase"], i["attempts"], i["reason"]) for i in out["items"]] == [("aborted", 2, "still_at_source")], out
    rid = out["items"][0]["run_id"]
    rows, sent = p2_words(config.runs_dir() / rid)
    assert sent == ["rtlocate", "hover", "pick", "carry", "rtlocate"] * 2      # 第二次从 park 直接开始：没有发 park
    chk = [e["payload"] for e in events(rid) if e["kind"] == "source_check"]
    assert [c["verdict"] for c in chk] == ["still_there"] * 2 and chk[0]["moved_px"] is not None and chk[0]["moved_px"] < 5
    ex = [e["payload"] for e in events(rid) if e["kind"] == "executor"]
    assert [(e["event"], e.get("reason")) for e in ex if e["event"] in ("needs_decision", "restart", "abort")] == [
        ("needs_decision", "still_at_source"), ("restart", "still_at_source"), ("needs_decision", "still_at_source"), ("abort", "still_at_source")]
    from nexarm_rt import strategy

    recs = strategy.collect(config.runs_dir() / rid)                            # 抓取记录：两次都"放下"了，但其实没搬走
    assert [(r["outcome"], r["source_check"]["verdict"]) for r in recs] == [("not_moved", "still_there")] * 2


def test_speed_flag_is_passed_to_project_two_and_bounded(rt, monkeypatch):
    monkeypatch.delenv("AGENT_SPEED_K", raising=False)
    import os

    out = rt("queue", "药盒", "--yes", "--speed", "1.0")
    assert out["ok"] and os.environ["AGENT_SPEED_K"] == "1.0" and out["speed_k"] == 1.0
    assert RunLog(config.runs_dir() / out["items"][0]["run_id"]).meta()["speed_k"] == 1.0                # 用时只在同一个倍率下能比
    monkeypatch.delenv("AGENT_SPEED_K")
    for bad in ("1.2", "0.1"):
        with pytest.raises(SystemExit, match="0.3–1.0"):
            cli.main(["queue", "药盒", "--yes", "--speed", bad])
    assert "AGENT_SPEED_K" not in os.environ


def test_not_found_goes_to_the_back_of_the_queue_and_counts_against_the_two_tries(rt):
    out = rt("queue", "杯子", "药盒", "--yes")                  # 杯子不在：挪到队尾，最后再找一次，还是没有就跳过
    assert [(i["name"], i["phase"], i["attempts"]) for i in out["items"]] == [("杯子", "deferred", 1), ("药盒", "done_unverified", 1),
                                                                            ("杯子", "aborted", 1)]
    first, last = (events(out["items"][k]["run_id"]) for k in (0, 2))
    assert [e["payload"]["event"] for e in first if e["kind"] == "executor"] == ["start", "step_ok", "needs_decision", "abort"]
    assert [e["payload"].get("max_attempts") for e in last if e["kind"] == "executor"][0] == 1       # 用掉的一次带过去了
    assert out["defer"] and out["counts"] == {"aborted": 1, "deferred": 1, "done_unverified": 1}


def test_crowded_objects_are_found_once_the_neighbour_is_gone(rt, monkeypatch):
    # 杯子贴着药盒，药盒还在时杯子找不到（真机 12-07 01:46、03:32 的样子）。几件共用一张模拟桌子
    monkeypatch.setenv("RT_MOCK_SCENARIO", "crowded")
    monkeypatch.setenv("RT_MOCK_SHARED", "1")
    out = rt("queue", "杯子", "药盒", "--yes")
    assert [(i["name"], i["phase"]) for i in out["items"]] == [("杯子", "deferred"), ("药盒", "done_unverified"), ("杯子", "done_unverified")]
    for f in config.runs_dir().glob("mock_world_shared_*.json"):
        f.unlink()                                                 # 新的一张桌子
    out = rt("queue", "杯子", "药盒", "--yes", "--keep-order")     # 原来的规矩：当场重拍，还是连在一起，跳过
    assert [(i["name"], i["phase"], i["attempts"]) for i in out["items"]] == [("杯子", "aborted", 2), ("药盒", "done_unverified", 1)]


def test_without_verification_the_arm_rests_where_it_can_see_the_next_pickup(rt):
    out = rt("queue", "药盒", "--yes", "--no-verify")
    place = [e["payload"]["args"] for e in events(out["items"][0]["run_id"]) if e["kind"] == "skill_call" and e["payload"]["skill"] == "place"]
    assert place == [{"slot": "pad_1", "rest_at": "start"}]
    assert rt("skill", "state")["detail"]["pose"] == "park"        # 起点区的拍照姿态，不是起始姿势
    out = rt("queue", "药盒", "--yes", "--verify")                 # 要验证：照旧停在能看放置垫的地方
    place = [e["payload"]["args"] for e in events(out["items"][0]["run_id"]) if e["kind"] == "skill_call" and e["payload"]["skill"] == "place"]
    assert place == [{"slot": "pad_1"}]


def test_a_false_hold_is_caught_where_the_arm_rests_and_retried(rt, monkeypatch):
    # 真机 12-07 毛绒挂件：合爪判成夹住，其实是空的，后面照样"放下"。放完在原地复查起点区，它还在：算失败，按两次的规矩重来
    monkeypatch.setenv("RT_MOCK_SCENARIO", "false_hold_once")
    out = rt("queue", "药盒", "--yes", "--no-verify")
    it = out["items"][0]
    assert (it["phase"], it["attempts"], it["source_check"]) == ("done_unverified", 2, "left"), it
    evs = events(it["run_id"])
    res = [(e["payload"]["skill"], e["payload"]["status"]) for e in evs if e["kind"] == "skill_result"]
    assert res[:4] == [("view", "succeeded"), ("locate", "succeeded"), ("pick", "succeeded"), ("place", "succeeded")]   # 技能自己不知道
    chk = [e["payload"] for e in evs if e["kind"] == "source_check"]
    assert [c["verdict"] for c in chk] == ["still_there", "left"] and chk[0]["moved_px"] == 14.4         # 被碰歪了 (8, 12)
    ex = [(e["payload"]["event"], e["payload"].get("reason"), e["payload"].get("by")) for e in evs if e["kind"] == "executor"]
    assert ("needs_decision", "still_at_source", None) in ex and ("restart", "still_at_source", "policy") in ex
    assert rt("skill", "state")["detail"]["pose"] == "park"        # 复查不动机械臂：一直停在拍起点区的姿态


def test_a_false_hold_goes_to_the_back_of_the_queue_when_others_are_waiting(rt, monkeypatch):
    monkeypatch.setenv("RT_MOCK_SCENARIO", "false_hold_once")
    monkeypatch.setenv("RT_MOCK_SHARED", "1")
    out = rt("queue", "药盒", "杯子", "--yes")
    assert [(i["name"], i["phase"], i["reason"], i["attempts"]) for i in out["items"]] == [
        ("药盒", "deferred", "still_at_source", 1), ("杯子", "done_unverified", None, 1), ("药盒", "done_unverified", None, 1)]
    assert [i["source_check"] for i in out["items"]] == ["still_there", "left", "left"]
    for f in config.runs_dir().glob("mock_world_shared_*.json"):
        f.unlink()
    out = rt("queue", "药盒", "杯子", "--yes", "--keep-order")     # 原来的规矩：当场重来
    assert [(i["name"], i["phase"], i["attempts"]) for i in out["items"]] == [("药盒", "done_unverified", 2), ("杯子", "done_unverified", 1)]


def test_verified_runs_do_not_recheck_the_pickup_region(rt):
    out = rt("queue", "药盒", "--yes", "--verify")                 # 要验证：验证器去看放置垫，不另外复查起点区
    evs = events(out["items"][0]["run_id"])
    assert not [e for e in evs if e["kind"] == "source_check"] and out["items"][0]["source_check"] is None


def test_queue_reason_line_only_explains_the_final_failure():
    """汇总里"原因："那一行只说最后那次失败；最后那次没写说明、或者不是技能报的（放完复查），不拿前一次尝试的说明顶上。"""

    class Log:
        def __init__(self, ev):
            self.ev = ev

        def read_events(self):
            return [dict(kind="skill_result", payload=p) for p in self.ev]

    lag = dict(skill="pick", status="failed", reason="align_no_progress", detail=dict(why="机械臂没跟上：…"))
    nf = dict(skill="locate", status="failed", reason="not_found", detail={})
    ok = dict(skill="locate", status="succeeded", reason=None, detail={})
    assert queue._last_why(Log([ok, lag]), dict(last=dict(reason="align_no_progress", source="skill"))) == "机械臂没跟上：…"
    assert queue._last_why(Log([ok, lag, nf]), dict(last=dict(reason="not_found", source="skill"))) is None
    assert queue._last_why(Log([ok, lag]), dict(last=dict(reason="still_at_source", source="verify"))) is None
    assert queue._last_why(Log([]), dict(last=None)) is None
