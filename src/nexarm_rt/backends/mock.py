"""模拟后端：一张桌子、几个物体、一条机械臂的状态机。世界状态存在运行目录里，每条 rt 命令都是独立进程。

剧本（scenario）里的 events 让第 n 次某个操作出指定的毛病，用来测重试、验证器和安全门：
  pick:    empty_grasp | align_limit | motion_fault | timeout | false_hold（判成夹住、其实没夹住：物体留在原处，可带 dx、dy 被碰歪）
  place:   dropped | misplace（带 dx、dy、dyaw）| lie（说放好了，其实掉了）| returned（放好后被人拿回原处）
  observe: camera_moved | not_found
  view:    pose_unrecognised
物体可以写 hidden_while: 另一个物体：那个物体还在同一个区域时找不到它（两个挨着、做差后连成一块，真机 2026-12-07 见过）。
RT_MOCK_SHARED=1：同一个 runs/ 下的几次运行共用一张桌子（rt queue 的每一件是一次运行，要测"搬走一件以后另一件才找得到"就得共用）。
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
        shared = os.environ.get("RT_MOCK_SHARED")
        self.path = config.runs_dir() / f"mock_world_shared_{shared}.json" if shared else Path(run_dir) / "mock_world.json"
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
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

    def observe(self, region: str, objects: list[str], whole_only: bool = False) -> Observation:      # 模拟里没有连成一块的问题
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
            if o.get("hidden_while") and (w["objects"].get(o["hidden_while"]) or {}).get("region") == region:
                continue
            reach = b["x"][0] <= o["x"] <= b["x"][1] and b["y"][0] <= o["y"] <= b["y"][1]
            dets.append(Detection(oid, region, dict(x=o["x"], y=o["y"], yaw=o["yaw"]), reach,
                                  extra={"pose": o.get("pose", "upright")} if oid == "cup" else {}))
        return Observation(True, detections=dets, camera={"status": "ok", "shift_px": 0.0})

    def region_clear(self, region: str) -> dict:
        w = self._load()
        there = sorted(oid for oid, o in w["objects"].items() if o["region"] == region)
        return dict(ok=True, clear=not there, objects=there)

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
        if do == "false_hold":
            # 真机 2026-12-07 毛绒挂件：合到底、读数判成夹住，其实夹爪里是空的；后面照样走完放下的动作。物体留在原处（可能被碰歪一点）
            w["arm"].update(pose="table", gripper="closed", holding=obs_row["object"], phantom=True)
            o.update(x=o["x"] + ev.get("dx", 0), y=o["y"] + ev.get("dy", 0))
            self._save(w)
            return Outcome.ok(claims={"object_in_gripper": True}, detail={"align_calls": 1})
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

    def place(self, slot: str, picked_from: str | None, rest_at: str | None = None) -> Outcome:
        w = self._load()
        ev = self._event(w, "place")
        do = ev["do"] if ev else None
        s = self.scene["slots"][slot]
        held = w["arm"]["holding"]
        if not held:
            self._save(w)
            return Outcome.refuse("not_holding")
        o = w["objects"][held]
        phantom = w["arm"].pop("phantom", False)
        w["arm"].update(pose=self.scene["regions"][rest_at]["view_pose"] if rest_at else s["leaves_arm_at"], gripper="open", holding=None)
        if phantom:                       # 手里其实是空的：动作照样走完、照样说放了（和真机一样，后端自己不知道）
            self._save(w)
            return Outcome.ok(claims={"object_at_slot": True})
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
