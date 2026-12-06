"""项目二适配器：把 view / observe / pick / place 翻译成项目二 agent/robot.py 的命令序列。

12-12 之前不迁移抓取代码：底下跑的是项目二已经验证过的命令和它自己的安全层（限位、限速、故障即停、覆盖范围）。
每条命令通过 p2_launch.py 在子进程里跑，输出全部落在 runs/<run_id>/p2/，项目二的目录一个字节不写。

抓取的步骤顺序照搬项目二 agent/auto_demo.py 的 DemoLoop._attempt（hover → 最多 4 次自动读尺对正 → pick）。
p2fake：同一套代码，串口和相机换成假的，只用来测试命令通路和写保护，测不了抓取成不成。
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from .. import config, library
from ..contracts import Outcome
from .base import Backend, Detection, Observation

LAUNCHER = Path(__file__).with_name("p2_launch.py")
ALIGN_MAX = 4        # 项目二的规程：每个药盒最多对正 4 次


class P2Backend(Backend):
    def __init__(self, run_dir: Path, scene: dict, fake: bool = False) -> None:
        m = config.machine()["p2"]
        self.scene, self.fake = scene, fake
        self.name, self.real = ("p2fake", False) if fake else ("p2", True)
        self.root = Path(m["root"]).expanduser()
        self.python = Path(m["python"]).expanduser()
        self.timeout = float(m.get("command_timeout_s", 120))
        self.flipped = {True: "true", False: "false", None: "null"}[m.get("follower_shoulder_flipped")]
        self.out = Path(run_dir) / "p2"
        if not self.root.exists() or not self.python.exists():
            raise SystemExit(f"找不到项目二或它的解释器（machine.yaml 的 p2 一节）：{self.root}、{self.python}")

    # ---- 跑一条项目二命令 ----
    def _cmd(self, *words: object) -> dict:
        self.out.mkdir(parents=True, exist_ok=True)
        argv = [str(self.python), str(LAUNCHER), "--p2-root", str(self.root), "--out", str(self.out),
                "--shoulder-flipped", self.flipped]
        if self.fake:
            argv.append("--fake")
            for flag, env in (("--fake-front", "RT_P2_FAKE_FRONT"), ("--fake-wrist", "RT_P2_FAKE_WRIST"),
                              ("--fake-grip-stop", "RT_P2_FAKE_GRIP_STOP")):
                if os.environ.get(env):
                    argv += [flag, os.environ[env]]
        cap = self._adapter().get("grip_cap")      # 当前目标物体的合爪方式；整个抓放过程每条命令都带同一个
        if cap is not None:
            argv += ["--grip-cap", str(cap)]
        w = [str(x) for x in words]
        if self.fake and w[0] not in ("rtstate", "rtguardprobe", "rtlocate"):
            w.append("--quiet")              # 真机上保留项目二的语音播报（动之前出声），假模式不出声
        argv += ["--", *w]
        t0 = time.monotonic()
        try:
            done = subprocess.run(argv, cwd=str(self.out), text=True, capture_output=True, timeout=self.timeout,
                                  env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, check=False)
            code, so, se = done.returncode, done.stdout, done.stderr
            res = self._last_json(so) or self._last_json(se)
            if res is None:
                res = {"ok": False, "_no_result": True, "error": "命令没有返回 JSON"}
            elif code and res.get("ok", True):
                res = dict(res, ok=False, error=res.get("error", f"命令退出码 {code}"))
        except subprocess.TimeoutExpired:
            code, se, res = None, "", {"ok": False, "_timeout": True, "error": f"命令超时（{self.timeout:.0f} 秒）"}
        with (self.out / "commands.jsonl").open("a") as f:
            f.write(json.dumps(dict(t=time.time(), words=w, returncode=code, seconds=round(time.monotonic() - t0, 2),
                                    result=res, stderr=se.strip()[-800:]), ensure_ascii=False) + "\n")
        return res

    @staticmethod
    def _last_json(text: str) -> dict | None:
        for line in reversed(text.splitlines()):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
        return None

    @staticmethod
    def _bad(r: dict) -> Outcome | None:
        """结果不确定的三种情况：超时、没有结果、运动故障。都不许自动重试。"""
        if r.get("_timeout"):
            return Outcome.unknown("timeout", detail={"error": r.get("error")})
        if r.get("_no_result"):
            return Outcome.unknown("no_result", detail={"error": r.get("error")})
        if r.get("fault"):
            return Outcome.unknown("motion_fault", motion={"fault": r["fault"], **{k: r[k] for k in ("joint", "lag", "miss", "bad_reads") if k in r}},
                                   detail={"error": r.get("error")})
        return None

    @staticmethod
    def _refused(r: dict) -> Outcome:
        """项目二自己拒绝了（没动）：认不出姿态、夹爪没张开、不在覆盖范围等。"""
        err = str(r.get("error", ""))
        if "覆盖" in err or "转得太多" in err:
            return Outcome.fail("out_of_coverage", retryable=False, detail={"error": err})
        if "夹爪没张开" in err:
            return Outcome.fail("gripper_not_open", retryable=False, detail={"error": err})
        if "认不出" in err or "不在 park" in err:
            return Outcome.fail("pose_unrecognised", retryable=False, detail={"error": err})
        if "先 pick" in err:
            return Outcome.fail("not_holding", retryable=False, detail={"error": err})
        return Outcome.fail("backend_refused", retryable=False, detail={"error": err})

    def _step(self, *words) -> tuple[dict, Outcome | None]:
        r = self._cmd(*words)
        bad = self._bad(r)
        if bad is None and not r.get("ok"):
            bad = self._refused(r)
        return r, bad

    def _adapter(self) -> dict:
        p = self.out / "adapter.json"
        return json.loads(p.read_text()) if p.exists() else {"look_seq": 0}

    # ---- 接口 ----
    def arm_state(self) -> dict:
        r = self._cmd("rtstate")
        if not r.get("ok"):
            return dict(ok=False, pose="unknown", gripper="unknown", detail=r)
        kind = r.get("pose_kind")
        pose = "start" if r.get("at_start") else {"park": "park", "table": "table", "high": "table", "bin": "carry"}.get(kind, "unknown")
        return dict(ok=True, pose=pose, gripper="open" if r.get("gripper_open") else "closed",
                    detail={k: r.get(k) for k in ("joints", "pose_kind", "nearest", "distance")})

    def view(self, region: str) -> Outcome:
        want = self.scene["regions"][region]["view_pose"]
        if want == "park":
            r, bad = self._step("park")
            return bad or Outcome.ok(claims={"region_visible": region}, detail={"at": r.get("at")})
        if self.arm_state().get("pose") == "start":
            return Outcome.ok(claims={"region_visible": region}, detail={"moved": False})
        r, bad = self._step("park")
        if bad:
            return bad
        r, bad = self._step("start")
        return bad or Outcome.ok(claims={"region_visible": region}, detail={"at": r.get("at")})

    def observe(self, region: str, objects: list[str]) -> Observation:
        known = self.scene.get("p2", {}).get("detects", [])
        oid = objects[0]
        if len(objects) != 1:
            return Observation(False, "unsupported_object", detail={"error": "项目二适配器一次只找一个物体"})
        od = library.obj(oid)
        if oid in known:
            r = self._cmd(*(("look", "--pad") if region == "pad" else ("look",)))
        else:
            # 新登记的物体：用登记的外观在做差结果里找（见 p2_launch.rtlocate），其余沿用项目二
            odir = config.lib_dir() / "objects" / oid
            empty = config.lib_dir() / "scenes" / self.scene["id"] / f"empty_{region}.png"
            if not (odir / "appearance.npz").exists() or not empty.exists():
                return Observation(False, "unsupported_object", detail={"error": f"{oid} 没有登记外观，或场景没有 {empty.name}"})
            b = self.scene["regions"][region]["bounds_px"]
            roi = [[b["x"][0], b["y"][0]], [b["x"][1], b["y"][0]], [b["x"][1], b["y"][1]], [b["x"][0], b["y"][1]]]
            r = self._cmd("rtlocate", odir / "appearance.npz", empty, json.dumps(roi))
        cam, img = r.get("camera_check") or {}, r.get("image")
        if not r.get("ok"):
            err = str(r.get("error", ""))
            code = "camera_moved" if cam.get("status") == "moved" else "view_blocked" if "起始姿势" in err else "camera_error"
            return Observation(False, code, image=img, camera=cam, detail={"error": err})
        grip = od.get("grip") or {}
        cap = {"force": "none", "width": grip.get("cap")}.get(grip.get("mode"))     # p2_default / 没写：不带开关，用项目二现在的设置
        ad = self._adapter()
        ad.update(look_seq=ad["look_seq"] + 1, look_region=region, grip_cap=cap, align=(od.get("align") or {}).get("mode", "p2_native"))
        (self.out / "adapter.json").write_text(json.dumps(ad))
        if not r.get("found"):
            return Observation(True, image=img, camera=cam, detail={"reason": r.get("reason")})
        c = r["center_ref"]
        det = Detection(oid, region, dict(x=float(c[0]), y=float(c[1]), yaw=float(r["angle_deg"])), bool(r.get("reachable")),
                        mm_per_px=(r.get("error") or {}).get("mm_per_px"),
                        extra={"p2_seq": ad["look_seq"], "snapped": bool(r.get("snapped")), "method": r.get("method")})
        return Observation(True, detections=[det], image=img, camera=cam)

    def pick(self, obs_row: dict) -> Outcome:
        # 项目二的 hover 用的是"上一次 look 的目标"。验证器或别的 locate 之后，旧句柄对应的目标已经被换掉了。
        if obs_row.get("extra", {}).get("p2_seq") != self._adapter()["look_seq"]:
            return Outcome.refuse("stale_observation")
        images: list[str] = []

        def soft(reason: str, **detail) -> Outcome:
            _, bad = self._step("park")          # 软失败：回 park 让出画面，再报告
            return bad or Outcome.fail(reason, evidence={"images": images}, detail=detail)

        _, bad = self._step("hover")
        if bad:
            return bad
        calls = 0
        mode = self._adapter().get("align", "p2_native")
        if mode not in ("p2_native", "none"):
            return Outcome.refuse("backend_refused", detail={"error": f"对正方式 {mode!r} 还没有实现"})
        # none：通用规则里的"直接下降"。只该用在比两指开口窄得多的物体上，见 docs/roadmap.md 2026-12-06 的统计。
        if mode == "p2_native" and not obs_row["extra"].get("snapped"):          # 放置垫上原样夹回时项目二不读尺、不对正
            for calls in range(1, ALIGN_MAX + 1):
                w, bad = self._step("wrist")
                if bad:
                    return bad
                images += [p for p in (w.get("auto_image"), w.get("raw")) if p]
                edges = w.get("auto_edges")
                if not isinstance(edges, dict) or not edges.get("ok"):
                    return soft("align_low_confidence", edges=edges)
                al = self._cmd("align", "--strict", edges["left"], edges["right"])
                bad = self._bad(al)
                if bad:
                    return bad
                if not al.get("ok"):
                    return soft("align_refused", error=al.get("error"))
                if al.get("aligned"):
                    break
                if not al.get("moved"):
                    return soft("align_no_progress")
            else:
                return soft("align_limit")
        p, bad = self._step("pick")
        if bad:
            return bad
        if p.get("holding") is False:
            return soft("empty_grasp", gripper=p.get("gripper"))
        # 12-04 起合爪有上限（GRIP_CAP），夹爪读数分不出夹没夹住：holding 是 null，这里如实写"不知道"
        return Outcome.ok(claims={"object_in_gripper": p.get("holding")}, evidence={"images": images},
                          detail={"align": mode, "align_calls": calls, "gripper": p.get("gripper"), "command": p.get("command"),
                                  "judged": p.get("holding") is not None})

    def place(self, slot: str, picked_from: str | None) -> Outcome:
        s = self.scene["slots"][slot]
        how = s.get("p2") or {}
        if "carry" in how:
            words = ["carry", *how["carry"]]
        elif how.get("carry_to_pose"):
            if picked_from != how.get("only_from_region"):
                return Outcome.refuse("backend_refused", detail={"error": f"项目二只支持从 {how.get('only_from_region')} 夹起后放到这个槽位"})
            words = ["carry", "--to-pose", s["pose_px"]["x"], s["pose_px"]["y"], s["pose_px"]["yaw"]]     # 数来自场景库，不来自任务层
        else:
            return Outcome.refuse("backend_refused", detail={"error": f"槽位 {slot} 没有项目二的放置方式"})
        r, bad = self._step(*words)
        if bad:
            return bad
        ev = {"images": [p for p in (r.get("check_image"),) if p]}
        if not r.get("placed"):
            return Outcome.fail("dropped", retryable=False, claims={"object_at_slot": False}, evidence=ev, detail={"reason": r.get("reason")})
        # placed 只表示路线走完了（项目二 12-04 起途中不再看夹爪读数），东西在不在槽位要验证器看
        return Outcome.ok(claims={"object_at_slot": "route_completed"}, evidence=ev,
                          detail={"at": r.get("at"), "seconds": r.get("seconds")}, motion={"max_lag_counts": r.get("max_lag")})

    def park(self) -> Outcome:
        r, bad = self._step("park")
        return bad or Outcome.ok(claims={"arm_parked": True})

    def recover(self) -> Outcome:
        r, bad = self._step("recover")
        return bad or Outcome.ok(claims={"arm_parked": True}, detail={k: r.get(k) for k in ("recovered_from", "nearest", "gripper_opened")})
