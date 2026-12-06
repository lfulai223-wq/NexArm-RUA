"""模拟后端：一张桌子、几个物体、一条机械臂的状态机。世界状态存在运行目录里，每条 rt 命令都是独立进程。

剧本（scenario）里的 events 让第 n 次某个操作出指定的毛病，用来测重试、验证器和安全门：
  pick:    empty_grasp | align_limit | motion_fault | timeout
  place:   dropped | misplace（带 dx、dy、dyaw）| lie（说放好了，其实掉了）| returned（放好后被人拿回原处）
  observe: camera_moved | not_found
  view:    pose_unrecognised
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

from .. import config
from ..contracts import Outcome
from .base import Backend, Detection, Observation

MOVED_PX = 5.0     # 物体离观测位置超过这么多，按"抓空"算


class MockBackend(Backend):
    name = "mock"
    real = False

    def __init__(self, run_dir: Path, scene: dict) -> None:
        self.scene = scene
        self.path = Path(run_dir) / "mock_world.json"
        if not self.path.exists():
            name = os.environ.get("RT_MOCK_SCENARIO", "nominal")
            f = config.lib_dir() / "scenes" / scene["id"] / "mock" / f"{name}.yaml"
            w = yaml.safe_load(f.read_text())
            w.setdefault("arm", {"pose": "table", "gripper": "open", "holding": None})
            w.setdefault("events", [])
            for item in filter(None, os.environ.get("RT_MOCK_SPAWN", "").split(",")):     # "物体:区域"，放在区域正中（空跑新配方用）
                oid, region = item.split(":")
                b = scene["regions"][region]["bounds_px"]
                w["objects"] = {oid: dict(region=region, x=sum(b["x"]) / 2, y=sum(b["y"]) / 2, yaw=0.0)}
            w.update(scenario=name, counts={}, home={k: dict(v) for k, v in w["objects"].items()})
            self._save(w)

    def _load(self) -> dict:
        return json.loads(self.path.read_text())

    def _save(self, w: dict) -> None:
        self.path.write_text(json.dumps(w, ensure_ascii=False, indent=1))

    def _event(self, w: dict, op: str) -> dict | None:
        n = w["counts"][op] = w["counts"].get(op, 0) + 1
        return next((e for e in w["events"] if e["op"] == op and e.get("nth", 1) == n), None)

    # ---- 接口 ----
    def arm_state(self) -> dict:
        a = self._load()["arm"]
        return dict(ok=True, pose=a["pose"], gripper=a["gripper"], detail={})

    def view(self, region: str) -> Outcome:
        w = self._load()
        ev = self._event(w, "view")
        if ev and ev["do"] == "pose_unrecognised":
            self._save(w)
            return Outcome.refuse("pose_unrecognised")
        w["arm"]["pose"] = self.scene["regions"][region]["view_pose"]
        self._save(w)
        return Outcome.ok(claims={"region_visible": region})

    def observe(self, region: str, objects: list[str]) -> Observation:
        w = self._load()
        ev = self._event(w, "observe")
        self._save(w)
        if w["arm"]["pose"] != self.scene["regions"][region]["view_pose"]:
            return Observation(False, "view_blocked")
        if ev and ev["do"] == "camera_moved":
            return Observation(False, "camera_moved", camera={"status": "moved", "shift_px": 9.0})
        dets = []
        b = self.scene["regions"][region]["bounds_px"]
        for oid in objects:
            o = w["objects"].get(oid)
            if not o or o["region"] != region or (ev and ev["do"] == "not_found"):
                continue
            reach = b["x"][0] <= o["x"] <= b["x"][1] and b["y"][0] <= o["y"] <= b["y"][1]
            dets.append(Detection(oid, region, dict(x=o["x"], y=o["y"], yaw=o["yaw"]), reach))
        return Observation(True, detections=dets, camera={"status": "ok", "shift_px": 0.0})

    def pick(self, obs_row: dict) -> Outcome:
        w = self._load()
        ev = self._event(w, "pick")
        do = ev["do"] if ev else None
        o = w["objects"].get(obs_row["object"])
        if do == "motion_fault":
            w["arm"]["pose"] = "unknown"
            self._save(w)
            return Outcome.unknown("motion_fault", motion={"fault": "tracking"})
        if do == "timeout":
            w["arm"]["pose"] = "unknown"
            self._save(w)
            return Outcome.unknown("timeout")
        if do == "align_limit":
            w["arm"]["pose"] = "park"
            self._save(w)
            return Outcome.fail("align_limit", detail={"align_calls": 4})
        p = obs_row["pose_px"]
        moved = (not o) or o["region"] != obs_row["region"] or abs(o["x"] - p["x"]) + abs(o["y"] - p["y"]) > MOVED_PX
        if do == "empty_grasp" or moved:
            w["arm"].update(pose="park", gripper="open", holding=None)
            self._save(w)
            return Outcome.fail("empty_grasp", claims={"object_in_gripper": False})
        w["arm"].update(pose="table", gripper="closed", holding=obs_row["object"])
        o["region"] = "gripper"
        self._save(w)
        return Outcome.ok(claims={"object_in_gripper": True}, detail={"align_calls": 1})

    def place(self, slot: str, picked_from: str | None) -> Outcome:
        w = self._load()
        ev = self._event(w, "place")
        do = ev["do"] if ev else None
        s = self.scene["slots"][slot]
        held = w["arm"]["holding"]
        if not held:
            self._save(w)
            return Outcome.refuse("not_holding")
        o = w["objects"][held]
        w["arm"].update(pose=s["leaves_arm_at"], gripper="open", holding=None)
        if do in ("dropped", "lie"):
            o["region"] = "lost"
            self._save(w)
            if do == "dropped":
                return Outcome.fail("dropped", retryable=False, claims={"object_at_slot": False})
            return Outcome.ok(claims={"object_at_slot": True})
        o.update(region=s["region"], x=s["pose_px"]["x"], y=s["pose_px"]["y"], yaw=s["pose_px"]["yaw"])
        if do == "misplace":
            o.update(x=o["x"] + ev.get("dx", 0), y=o["y"] + ev.get("dy", 0), yaw=o["yaw"] + ev.get("dyaw", 0))
        if do == "returned":
            o.update(w["home"][held])
        self._save(w)
        return Outcome.ok(claims={"object_at_slot": True})

    def park(self) -> Outcome:
        w = self._load()
        if w["arm"]["pose"] == "unknown":
            return Outcome.refuse("pose_unrecognised")
        w["arm"]["pose"] = "park"
        self._save(w)
        return Outcome.ok(claims={"arm_parked": True})

    def recover(self) -> Outcome:
        w = self._load()
        if w["arm"]["gripper"] == "closed":
            return Outcome.refuse("gripper_not_open")
        w["arm"]["pose"] = "park"     # 模拟里 recover 总能认出姿态
        self._save(w)
        return Outcome.ok(claims={"arm_parked": True})
