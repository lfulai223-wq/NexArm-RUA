#!/usr/bin/env python3
"""在子进程里运行项目二（~/nexarm-imitation）的一条 agent/robot.py 命令，但不让它往项目二的目录里写任何东西。

由 backends/p2.py 用项目二的解释器（商家 LeRobot 的虚拟环境）调用；只依赖标准库和项目二自己的模块。

做三件事：
  1. 把项目二写文件的路径（运行记录、状态、照片、会被刷新的标定文件）改指到 --out 目录；标定文件开工时拷一份过去。
  2. 装一道写保护：任何往项目二目录里写的调用直接抛异常。漏改了哪条路径会当场报错，而不是悄悄写进去。
  3. --fake 时把串口和相机换成假的，并且让真的串口、相机一打开就抛异常。测试只用这个模式。

不带 --fake 就是真机：要环境变量 RT_ALLOW_HARDWARE=1，并且肩关节换算的状态要和 machine.yaml 里确认过的一致。

项目二的代码没有许可证文件，是本人自己的项目；这里只是导入运行，没有拷贝它的代码。
来源：~/nexarm-imitation 提交 59d00d0 加工作区未提交改动（2026-12-06 读的版本）。
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True      # 必须在导入项目二的模块之前：不在它的目录里留 __pycache__

import argparse  # noqa: E402
import builtins  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402

# 项目二运行时会改写的标定文件（agent/calibration/ 下，都是已跟踪文件）
WRITABLE_CAL = ("stand_camera.json", "stand_reference.jpg", "pad_empty.png", "start_empty.png", "wrist_align.json", "along.json")


class P2WriteBlocked(PermissionError):
    pass


def install_write_guard(root: Path) -> None:
    root_s = os.path.realpath(root)

    def inside(path) -> bool:
        if isinstance(path, int):
            return False
        try:
            rp = os.path.realpath(os.fspath(path))
        except TypeError:
            return False
        return rp == root_s or rp.startswith(root_s + os.sep)

    def block(path, what: str):
        raise P2WriteBlocked(f"rt 写保护：拒绝对项目二目录做 {what}：{path}")

    real_open = builtins.open

    def guarded_open(file, mode="r", *a, **k):
        if any(c in mode for c in "wax+") and inside(file):
            block(file, f"open(mode={mode!r})")
        return real_open(file, mode, *a, **k)

    builtins.open = guarded_open
    io.open = guarded_open

    real_os_open = os.open

    def guarded_os_open(path, flags, *a, **k):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND) and inside(path):
            block(path, "os.open(写)")
        return real_os_open(path, flags, *a, **k)

    os.open = guarded_os_open

    def wrap1(mod, name):
        real = getattr(mod, name)

        def guarded(path, *a, **k):
            if inside(path):
                block(path, f"{mod.__name__}.{name}")
            return real(path, *a, **k)

        setattr(mod, name, guarded)

    for name in ("mkdir", "makedirs", "remove", "unlink", "rmdir", "utime", "truncate"):
        wrap1(os, name)

    def wrap2(mod, name):
        real = getattr(mod, name)

        def guarded(src, dst, *a, **k):
            if inside(dst) or (name in ("rename", "replace", "move") and inside(src)):
                block(dst, f"{mod.__name__}.{name}")
            return real(src, dst, *a, **k)

        setattr(mod, name, guarded)

    for name in ("rename", "replace", "link", "symlink"):
        wrap2(os, name)
    for name in ("copy", "copy2", "copyfile", "move", "copytree"):
        wrap2(shutil, name)
    wrap1(shutil, "rmtree")

    import cv2

    real_imwrite = cv2.imwrite

    def guarded_imwrite(path, *a, **k):
        if inside(path):
            block(path, "cv2.imwrite")
        return real_imwrite(path, *a, **k)

    cv2.imwrite = guarded_imwrite


def install_fakes(robot, out: Path, front: str | None, wrist: str | None, grip_stop: int | None = None) -> None:
    """假串口（读数 = 最后写下的指令，跨命令存在 --out 里）和假相机（读指定的图片文件）。真设备一碰就抛异常。"""
    import cv2

    pose_file = out / "fake_pose.json"

    class FakePort:
        def __init__(self, *_a) -> None: ...
        def open(self) -> None: ...
        def enter_bridge_mode(self) -> None: ...
        def set_motion_params(self, *_a) -> None: ...
        def set_torque(self, *_a) -> None: ...
        def send(self, *_a) -> None: ...
        def close(self) -> None: ...

        def write_positions(self, c) -> None:
            pose_file.write_text(json.dumps([int(v) for v in c]))

        def read_positions(self, timeout_s=0.1):
            if pose_file.exists():
                pose = json.loads(pose_file.read_text())
            else:
                pose = [*[int(v) for v in robot.PARK[:5]], int(robot.GRIP_OPEN)]
            if grip_stop is not None:          # 两指之间有个硬东西：夹爪读数合不过这个数
                pose = [*pose[:5], min(pose[5], grip_stop)]
            return types.SimpleNamespace(positions=pose)

    def fake_snap(cam_name: str, size=None):
        path = front if cam_name == "front" else wrist
        img = cv2.imread(path) if path else None
        if img is not None and size and (img.shape[1], img.shape[0]) != tuple(size):
            img = cv2.resize(img, tuple(size))
        return img

    def tripwire(what: str):
        def boom(*_a, **_k):
            raise RuntimeError(f"rt 假模式：不允许打开真的{what}")

        return boom

    robot.NexArmPort = FakePort
    robot.snap = fake_snap
    robot.snap_median = lambda cam_name, size, n=5: fake_snap(cam_name, size)
    robot.say = lambda *_a, **_k: None
    robot.apply_exposure = lambda *_a, **_k: None
    robot.time.sleep = lambda _s: None
    cv2.VideoCapture = tripwire("相机")
    try:
        import serial

        serial.Serial = tripwire("串口")
    except ImportError:
        pass


def rtstate(robot) -> None:
    """只读一次关节，按实测归类姿态（项目二的 classify_pose）。注意：项目二的 Arm() 一打开就会上力矩。"""
    arm = robot.Arm()
    try:
        p = arm.read()
    finally:
        arm.close()
    if p is None:
        print(json.dumps(dict(ok=False, error="读不到从臂位置")))
        return
    kind, dist, name = robot.classify_pose(p, robot.load_state())
    at_start = max(abs(p[i] - robot.START[i]) for i in range(5)) <= robot.PARK_TOL
    print(json.dumps(dict(ok=True, joints=[int(v) for v in p], pose_kind=kind, nearest=name, distance=round(float(dist)),
                          at_start=bool(at_start), gripper_open=bool(p[5] < robot.GRIP_OPEN + 40)), ensure_ascii=False))


def rtlocate(robot, vision, appearance: str, empty: str, roi_json: str) -> None:
    """支架相机找一个登记过的新物体（不是药盒）：和空桌面做差，按登记的外观挑出它，设成项目二 hover / pick 的目标。

    相机对齐、相机有没有被碰、可达范围都用项目二自己的函数，和它的 look 一致；只有"哪一块是物体"换成 nexarm_rt.register。
    抓取高度用的还是项目二为药盒手教的那一层，所以只适用于高度相近的物体。
    """
    import cv2
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from nexarm_rt import register

    app = dict(np.load(appearance))
    big = robot.snap("front", (1920, 1080))
    if big is None:
        return robot.out(ok=False, error="支架相机打不开")
    small = cv2.resize(big, (vision.W, vision.H), interpolation=cv2.INTER_AREA)
    A = vision.to_ref(small, vision.marker_corners_full(big))
    source = "markers" if A is not None else "cache"
    if A is None:
        A = vision.cached_affine()
        if A is None:
            return robot.out(ok=False, error="没有码也没有缓存的相机对齐")
    check = vision.camera_shift(big, A)
    if source == "cache" and check["status"] != "ok":
        return robot.out(ok=False, error="相机可能被碰过，或者没有基准照片", camera_check=check)
    inv = cv2.invertAffineTransform(A)
    roi = np.array([vision.apply(inv, np.array(p, float)) for p in json.loads(roi_json)])
    got = register.locate(small, cv2.imread(empty), app, roi)
    over = small.copy()
    cv2.polylines(over, [roi.astype(np.int32)], True, (255, 0, 255), 1)
    if got is not None:
        cv2.drawContours(over, [got["contour"]], -1, (0, 255, 0), 2)
    img = robot.save_img(over, "locate")
    if got is None:
        return robot.out(ok=True, found=False, align_source=source, camera_check=check, image=img)
    d = A[:, :2] @ np.array([np.cos(np.radians(got["angle"])), np.sin(np.radians(got["angle"]))])
    ang = float(((np.degrees(np.arctan2(d[1], d[0])) + 90) % 180) - 90)
    c = vision.apply(A, np.array(got["center"]))
    reach = bool(robot.GraspMap(robot.load()).inside(c))
    st = robot.load_state()
    st.update(target=dict(center_ref=[float(c[0]), float(c[1])], angle_ref=ang), offset=[0.0, 0.0])
    st.pop("align", None)
    robot.save_state(st)
    robot.out(ok=True, found=True, center_ref=[round(float(c[0]), 1), round(float(c[1]), 1)], angle_deg=round(ang, 1), reachable=reach,
              hist_score=got["hist_score"], length=round(got["length"], 1), width=round(got["width"], 1),
              align_source=source, method="register_diff", camera_check=check, image=img)


def guard_probe(root: Path) -> None:
    """测试用：逐种方式试着往项目二目录里写，报告是不是都被拦住了。"""
    import cv2
    import numpy as np

    target = root / "outputs" / "rt_guard_probe.tmp"
    tries = {
        "open_w": lambda: open(target, "w"),
        "open_a": lambda: open(str(target), "a"),
        "path_write_text": lambda: target.write_text("x"),
        "path_mkdir": lambda: (root / "rt_guard_probe_dir").mkdir(),
        "os_open": lambda: os.open(str(target), os.O_WRONLY | os.O_CREAT),
        "cv2_imwrite": lambda: cv2.imwrite(str(target.with_suffix(".png")), np.zeros((2, 2, 3), np.uint8)),
        "shutil_copy": lambda: shutil.copy2(__file__, target),
        "os_replace": lambda: os.replace(__file__ + ".nope", target),
    }
    blocked = {}
    for name, fn in tries.items():
        try:
            fn()
            blocked[name] = False
        except P2WriteBlocked:
            blocked[name] = True
    readable = bool((root / "agent" / "robot.py").read_text()[:1])      # 读不受影响
    print(json.dumps(dict(ok=all(blocked.values()) and readable, blocked=blocked, readable=readable)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p2-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--fake-front")
    ap.add_argument("--fake-wrist")
    ap.add_argument("--shoulder-flipped", choices=["true", "false", "null"], default="null")
    ap.add_argument("--grip-cap", help="none = 合到顶住为止再多压一点（固定力道）；整数 = 合到这个指令就停（软的物体）；不给 = 用项目二现在的设置")
    ap.add_argument("--fake-grip-stop", type=int)
    ap.add_argument("words", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    words = a.words[1:] if a.words[:1] == ["--"] else a.words
    root, out = Path(a.p2_root).expanduser().resolve(), Path(a.out).resolve()

    def refuse(msg: str) -> None:
        print(json.dumps(dict(ok=False, error=msg, refused_by="rt_launcher"), ensure_ascii=False))
        raise SystemExit(3)

    if not words:
        refuse("没有给命令")
    if out == root or str(out).startswith(str(root) + os.sep):
        refuse("--out 不能在项目二目录里")
    if not a.fake and a.shoulder_flipped == "null":
        refuse("machine.yaml 里 p2.follower_shoulder_flipped 还没确认（肩关节舵机现在是不是装反的）")
    if not a.fake and os.environ.get("RT_ALLOW_HARDWARE") != "1":
        refuse("真机模式需要本人设 RT_ALLOW_HARDWARE=1")

    cal = out / "calibration"
    cal.mkdir(parents=True, exist_ok=True)
    for name in WRITABLE_CAL:
        src = root / "agent" / "calibration" / name
        if src.exists() and not (cal / name).exists():
            shutil.copy2(src, cal / name)
    install_write_guard(root)

    if words[0] == "rtguardprobe":
        return guard_probe(root)

    sys.path.insert(0, str(root / "agent"))
    sys.argv = [str(root / "agent" / "robot.py"), *[w for w in words if words[0] not in ("rtstate", "rtlocate")]]
    import robot
    import vision

    if not a.fake:
        from nexarm_teleop import FOLLOWER_PORT, follower_fix

        active = follower_fix.shoulder_c(FOLLOWER_PORT) is not None
        if active != (a.shoulder_flipped == "true"):
            refuse(f"肩关节换算的状态和 machine.yaml 不一致：换算{'生效' if active else '没生效'}，"
                   f"machine.yaml 写的是{'装反' if a.shoulder_flipped == 'true' else '没装反'}。不敢动。")

    runs = out / "agent_runs"
    robot.RUNS, robot.STATE, robot.LOG = runs, runs / "state.json", runs / "log.jsonl"
    robot.ALIGN_CAL, robot.ALONG_CAL = cal / "wrist_align.json", cal / "along.json"
    vision.CAMERA_CACHE, vision.STAND_REF = cal / "stand_camera.json", cal / "stand_reference.jpg"
    vision.PAD_EMPTY, vision.START_EMPTY = cal / "pad_empty.png", cal / "start_empty.png"

    if a.grip_cap is not None:
        robot.GRIP_CAP = None if a.grip_cap == "none" else int(a.grip_cap)
    if a.fake:
        install_fakes(robot, out, a.fake_front, a.fake_wrist, a.fake_grip_stop)
    if words[0] == "rtstate":
        return rtstate(robot)
    if words[0] == "rtlocate":
        robot._CMD[:] = words
        return rtlocate(robot, vision, *words[1:4])
    robot.main()


if __name__ == "__main__":
    main()
