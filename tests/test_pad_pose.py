"""垫面姿态与平面朝向独立。热身 t03 原始垫面读数为 lying，候选 inverted。"""

import pytest

from nexarm_rt.backends.mock import MockBackend


@pytest.mark.parametrize("extra, verdict, reason", [
    ({"pose": "upright"}, "pass", None),
    ({"pose": "inverted"}, "fail", "placement_pose_off"),
    ({"pose": "lying", "pose_read": "lying", "pose_rivals": ["inverted"]}, "fail", "placement_pose_off"),
    ({"pose": "upright", "pose_read": "inverted"}, "fail", "placement_pose_off"),
    ({"pose": "upright", "pose_rivals": ["inverted"]}, "uncertain", "placement_pose_uncertain"),
    ({"pose": "lying", "pose_rivals": ["upright"]}, "uncertain", "placement_pose_uncertain"),
    ({"pose": "upright", "split": True}, "uncertain", "placement_pose_uncertain"),
    ({}, "uncertain", "placement_pose_uncertain"),
])
def test_single_cup_queue_checks_actual_pad_pose(rt, monkeypatch, extra, verdict, reason):
    monkeypatch.setenv("RT_MOCK_SPAWN", "cup:start")
    observe = MockBackend.observe

    def pad(self, region, objects, **kw):
        ob = observe(self, region, objects, **kw)
        if region == "pad":
            ob.detections[0].pose_px["yaw"] += 80
            ob.detections[0].extra = extra
        return ob

    monkeypatch.setattr(MockBackend, "observe", pad)
    out = rt("queue", "金属杯", "--yes")
    [item] = out["items"]
    assert out["verify"] and item["verify"] == verdict
    assert item["reason"] == reason and item["attempts"] == 1
    assert item["phase"] == ("succeeded" if verdict == "pass" else "aborted")
