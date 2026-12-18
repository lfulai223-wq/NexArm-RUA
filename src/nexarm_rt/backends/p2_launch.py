#!/usr/bin/env python3
"""在子进程里运行项目二（~/nexarm-imitation）的一条 agent/robot.py 命令，但不让它往项目二的目录里写任何东西。

由 backends/p2.py 用项目二的解释器（商家 LeRobot 的虚拟环境）调用；只依赖标准库和项目二自己的模块。

做三件事：
  1. 把项目二写文件的路径（运行记录、状态、照片、会被刷新的标定文件）改指到 --out 目录；标定文件开工时拷一份过去。
  2. 装一道写保护：任何往项目二目录里写的调用直接抛异常。漏改了哪条路径会当场报错，而不是悄悄写进去。
  3. --fake 时把串口和相机换成假的，并且让真的串口、相机一打开就抛异常。测试只用这个模式。

除了项目二自己的命令，还有几条这里加的（都以 rt 开头）：rtstate 只读姿态；rtlocate 找登记过的新物体；rtsnap 只拍照存图（不开串口）；rtsay 用项目二的语音说一句话；
rttouch 量抓取位到桌面的差量（操作者逐步往下点）；rtguardprobe / rtleadprobe 是测试用的。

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


FAKE_RELEASED = "fake_released"        # 假模式：carry 放下过的标记（在 --out 里）
FAKE_GRIPPED = "fake_gripped"          # 假模式：grip close 合过爪的标记（手腕相机换成 --fake-wrist-after-grip 那张：拍参考画面时本人摆进了瓶子）
# 假桌面写成 FLOOR@BASE 时，只在底座读数离 BASE 不超过这么多计数（约 13°）的地方顶住肩关节。
# 肩关节读数不是高度：伸到放置垫那边肩关节本来就低（停靠姿态换到放置垫上方后，肩 1516，比起点区物体的抓取位还低），
# 全局的下限会把那边的停靠姿态也顶住，报"没走到终点"。150 是 Claude 定的，只用于假模式。
FAKE_FLOOR_BASE_TOL = 150


def _parse_servo(spec: str) -> tuple[list[int], list[int], list[int]]:
    """假舵机的 "U1:D1,…,U5:D5@S1,…,S5"：每个关节往大 / 往小走时的死区（计数），和目标被设成读数（卸力）时的下沉量（带符号）。"""
    db, _, sag = spec.partition("@")
    pairs = [tuple(int(v) for v in x.split(":")) for x in db.split(",")]
    sags = [int(v) for v in sag.split(",")] if sag else [0] * 5
    if len(pairs) != 5 or any(len(x) != 2 or min(x) < 0 for x in pairs) or len(sags) != 5:
        raise SystemExit(f"--fake-servo 要写成 U1:D1,…,U5:D5@S1,…,S5（5 个关节），收到 {spec!r}")
    return [x[0] for x in pairs], [x[1] for x in pairs], sags


def install_fakes(robot, out: Path, front: str | None, wrist: str | None, grip_stop: int | None = None,
                  shoulder_floor: str | int | None = None, front_after: str | None = None,
                  wrist_after_grip: str | None = None, wrist_shift: str | None = None, servo: str | None = None,
                  wrist_bump: str | None = None) -> None:
    """假串口（读数 = 最后写下的指令，跨命令存在 --out 里）和假相机（读指定的图片文件）。真设备一碰就抛异常。
    front_after：这次运行里 carry 放下过之后，支架相机换成这张（物体已经搬走的起点区）；不给就一直是 front（假世界里物体不会动）。
    shoulder_floor：FLOOR（到处都顶住）或 FLOOR@BASE（只在底座 BASE 附近顶住，见 FAKE_FLOOR_BASE_TOL）。
    wrist_after_grip：合过一次爪之后手腕相机读这张（拍参考画面：先拍空的，本人摆进瓶子、合爪）。
    wrist_shift："J00,J01,J10,J11,E0X,E0Y"：手腕相机的画面整体平移 E0 + J·offset 个像素（offset 是项目二目标的平移量，基准像素），
    让"按手腕相机对正"在假模式里有东西可对。后面可以再跟两个数 KX,KY：肩关节偏离指令平面每 1 计数，画面再平移多少像素。
    servo："U1:D1,…,U5:D5@S1,…,S5"，见 _parse_servo。不给 = 读数就是指令（以前的假舵机）。给了：
      读数离指令超过死区才跟，跟到离指令差一个死区的地方停（往大走落后 U，往小走落后 D）；一条指令要是把目标设成了当前读数、
      而原来的目标不在这里（扛着静差），这个关节先挪 S 个计数（卸了力往下沉）。
      真机 2026-12-08 23:2x 在夹取高度量到的就是这个样子（肩往上走不动、每条命令往下沉几个计数，见 docs/roadmap.md）。
      这时手腕画面按实际读数平移（抓取位上：把读数和指令的差换成实际挪了多少基准像素），不按指令。
    wrist_bump："N,DX,DY"：这个 --out 里第 N 次拍手腕之后（不含第 N 次），画面再多平移 (DX, DY) 像素——瓶子被碰动了，和机械臂无关。"""
    import cv2

    pose_file = out / "fake_pose.json"
    cmd_file = out / "fake_servo_cmd.json"          # 假舵机现在扛着的目标（只在 --fake-servo 时用）
    up = down = sag = None
    if servo:
        up, down, sag = _parse_servo(servo)

    def actual() -> list[int]:
        if pose_file.exists():
            return [int(v) for v in json.loads(pose_file.read_text())]
        return [*[int(v) for v in robot.PARK[:5]], int(robot.GRIP_OPEN)]
    floor = floor_base = None
    if shoulder_floor not in (None, ""):
        f, _, b = str(shoulder_floor).partition("@")
        floor, floor_base = int(f), (int(b) if b else None)

    class FakePort:
        def __init__(self, *_a) -> None:
            self.last_read: list[int] | None = None       # 最近一次读到的 5 个关节：写的指令和它整个一样 = 目标被设成了读数

        def enter_bridge_mode(self) -> None: ...
        def set_motion_params(self, *_a) -> None: ...
        def set_torque(self, *_a) -> None: ...
        def send(self, *_a) -> None: ...
        def close(self) -> None: ...
        def open(self) -> None: ...

        def write_positions(self, c) -> None:
            c = [int(v) for v in c]
            if up is not None:
                a = actual()
                prev = json.loads(cmd_file.read_text()) if cmd_file.exists() else a[:5]
                reset = self.last_read is not None and c[:5] == self.last_read[:5]
                for j in range(5):
                    # 目标被设成了当前读数、而舵机原来扛着的目标不在这里（有静差）：那点力卸掉了，关节沉一点。
                    # 项目二 Arm() 开串口、move() 的第一行、grip open 都是这样；保持上一条指令（install_hold）、并且之后的轨迹从那条指令出发时不会发生。
                    # "设成读数"按整条指令（5 个关节）和最近一次读数一样来认：轨迹往下走、某个关节正好经过读数那一格不算
                    #（2026-12-09 从抬高悬停直接回 park 时被误记成卸力；第一次只认开串口后的第一次写，审查指出那样会漏掉命令中途的重设）
                    if reset and c[j] == a[j] and prev[j] != a[j] and sag[j]:
                        with (out / "fake_servo_sag.jsonl").open("a") as f:
                            f.write(json.dumps(dict(joint=j, held=prev[j], reading=a[j], sag=sag[j])) + "\n")
                        a[j] += sag[j]
                for j in range(5):
                    d = c[j] - a[j]
                    if d > up[j]:
                        a[j] = c[j] - up[j]
                    elif -d > down[j]:
                        a[j] = c[j] + down[j]
                cmd_file.write_text(json.dumps(c[:5]))
                c = [*a[:5], c[5]]
            pose_file.write_text(json.dumps(c))

        def read_positions(self, timeout_s=0.1):
            pose = actual()
            if grip_stop is not None:          # 两指之间有个硬东西：夹爪读数合不过这个数
                pose = [*pose[:5], min(pose[5], grip_stop)]
            if floor is not None and (floor_base is None or abs(pose[0] - floor_base) <= FAKE_FLOOR_BASE_TOL):
                pose = [pose[0], max(pose[1], floor), *pose[2:]]       # 桌面：肩关节读数降不到这个数以下（指令照收，读数被顶住）
            self.last_read = [int(v) for v in pose[:5]]
            return types.SimpleNamespace(positions=pose)

    def fake_snap(cam_name: str, size=None):
        import numpy as np

        path = front if cam_name == "front" else wrist
        if cam_name == "front" and front_after and (out / FAKE_RELEASED).exists():
            path = front_after
        if cam_name == "wrist" and wrist_after_grip and (out / FAKE_GRIPPED).exists():
            path = wrist_after_grip
        img = cv2.imread(path) if path else None
        if img is not None and cam_name == "wrist" and wrist_shift:
            v = [float(x) for x in wrist_shift.split(",")]
            st = robot.load_state()
            off = np.asarray(st.get("offset", [0.0, 0.0]), float)
            q_sh = 0.0
            if up is not None and st.get("phase") == "grasp" and "target" in st:
                # 读数没走到指令：在指令平面里的那部分换成实际挪了多少基准像素，平面外的（肩关节往下沉）另算
                _, g0, _ = robot._target_poses(st)
                M = np.array([np.subtract(robot._target_poses(dict(st, offset=[*(off + 4 * np.eye(2)[k])]))[1][:4], g0[:4]) / 4.0
                              for k in range(2)]).T
                err = np.subtract(actual()[:4], g0[:4]).astype(float)
                d_ref = np.linalg.lstsq(M, err, rcond=None)[0]
                off = off + d_ref
                q_sh = float(err[1] - (M @ d_ref)[1])
            e = np.array(v[4:6]) + np.array(v[:4]).reshape(2, 2) @ off
            if len(v) >= 8:
                e = e + np.array(v[6:8]) * q_sh
            if wrist_bump:
                cnt = out / "fake_wrist_snaps"
                n = int(cnt.read_text()) + 1 if cnt.exists() else 1
                cnt.write_text(str(n))
                b = [float(x) for x in wrist_bump.split(",")]
                if n > int(b[0]):
                    e = e + np.array(b[1:3])
            img = cv2.warpAffine(img, np.float32([[1, 0, e[0]], [0, 1, e[1]]]), (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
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


def rtlocate(robot, vision, appearance: str, empty: str, roi_json: str, region: str = "", rivals_json: str = "[]", split: str = "1",
             vp_json: str = "", bounds_json: str = "") -> None:
    """支架相机找一个登记过的新物体（不是药盒）：和空桌面做差，按登记的外观挑出它，设成项目二 hover / pick 的目标。

    vp_json：场景库里支架相机竖直线的消失点（基准画面像素，JSON 的 [x, y]），换算成这张照片的相机像素交给 register 认"立着"。空的就不用。
    bounds_json：这个区域的 bounds_px（基准画面像素）。给了就只在范围里挑（中心换算成基准画面像素再比，和适配器报 outside_region 同一个判断）。

    相机对齐、相机有没有被碰、可达范围都用项目二自己的函数，和它的 look 一致；只有"哪一块是物体"换成 nexarm_rt.register。
    抓取高度用的还是项目二为药盒手教的那一层，所以只适用于高度相近的物体。
    """
    import cv2
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from nexarm_rt import register

    app = dict(np.load(appearance))
    got_front = _front(robot, vision)
    if got_front is None:
        return robot.out(ok=False, error="支架相机打不开")
    big, small, A, source, check = got_front
    if A is None:
        return robot.out(ok=False, error="没有码也没有缓存的相机对齐")
    if source == "cache" and check["status"] != "ok":
        return robot.out(ok=False, error="相机可能被碰过，或者没有基准照片", camera_check=check)
    inv = cv2.invertAffineTransform(A)
    roi = np.array([vision.apply(inv, np.array(p, float)) for p in json.loads(roi_json)])
    # region：只用这个区域的登记照片定尺寸范围；rivals：库里别的物体的外观，更像它们的块不算这个物体的（2026-12-07 认错物体之后加的）
    rivals = [dict(np.load(p)) for p in json.loads(rivals_json)]
    # split="0"：只认整块（放完复查用，见 register.locate）
    vp = vision.apply(inv, np.array(json.loads(vp_json), float)) if vp_json else None
    bounds = json.loads(bounds_json) if bounds_json else None
    inside = (lambda c, margin: register.in_bounds(vision.apply(A, np.array(c, float)), bounds, margin)) if bounds else None
    got = register.locate(small, cv2.imread(empty), app, roi, rivals=rivals, region=region or None, split=split != "0", vp=vp, inside=inside)
    raw = robot.save_img(small, "locate_raw")          # 没画线的原图：以后离线查认错的问题要用
    # 离线重放这一帧要的东西（2026-12-18 加；只加输出字段，定位本身和发给机械臂的东西都没变。只在假硬件 p2fake 上测过，2 月之前没上过真机）：
    # 实际用的对齐矩阵（相机像素 → 基准画面像素）、空桌面照片和外观文件的 sha256（rivals_sha256 和命令里对手的顺序一一对应）、定位器版本和当时的参数。
    # 注意 raw 是 JPEG：定位是在压缩之前的画面上做的，重放时差一点点是这个原因
    import hashlib

    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    replay = dict(affine=[[float(v) for v in row] for row in A],
                  inputs=dict(empty_sha256=sha(empty), appearance_sha256=sha(appearance), rivals_sha256=[sha(p) for p in json.loads(rivals_json)]),
                  locator=dict(version=register.VERSION, params=register.params()))
    over = small.copy()
    cv2.polylines(over, [roi.astype(np.int32)], True, (255, 0, 255), 1)
    if got is not None:
        cv2.drawContours(over, [got["contour"]], -1, (0, 255, 0), 2)
    img = robot.save_img(over, "locate")
    if got is None:
        return robot.out(ok=True, found=False, align_source=source, camera_check=check, image=img, raw=raw, **replay)
    base = register.base_point(got)
    base_ref = None if base is None else [round(float(v), 1) for v in vision.apply(A, np.array(base))]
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
              pose=got.get("pose"), pose_photo=got.get("pose_photo"), pose_rivals=got.get("pose_rivals", []), split=bool(got.get("split")),
              **({"merged": int(got["merged"])} if got.get("merged") else {}), **({"thin": True} if got.get("thin") else {}),
              align_source=source, method="register_diff", camera_check=check, image=img, raw=raw, base_ref=base_ref, **replay)


def rtlookpad(robot, vision, empty: str = "") -> None:
    """放置垫上找药盒、量放置偏差（项目二自己检测的药盒用）：原样跑项目二的 look --pad（robot._look_pad），只换两样（2026-12-12 本人定放置垫改在 park 拍）：

    - 空垫照片用场景库的那张（empty 参数；在 park 拍的，机械臂的影子在照片里），不用项目二在起始姿势拍的 calibration/pad_empty.png；
    - 不读从臂、不查"在起始姿势"（项目二那一句检查只为了确认手臂不挡垫子、和空垫照片同一个姿态）。机械臂在哪由调用方按实测姿态查：
      验证器（verify.verify_goal）和安全门都要求机械臂在场景库里放置垫的拍照姿态，适配器只在拍照姿态不是起始姿势时才用这条。
    只拍照，不开串口（在 camera_only 里；真机上串口被换成直接报错）。找药盒、量偏差、记下放置垫上的抓取目标都是项目二原来的代码。
    """
    if not empty or not Path(empty).exists():
        return robot.out(ok=False, error=f"没有空垫照片：{empty or '（没给）'}")
    vision.PAD_EMPTY = Path(empty)

    class _NoArm:
        """robot._look_pad 开头读一次关节只为查"在起始姿势"；这里不开串口，报起始姿势让那一句检查放行（姿态由调用方查过）。"""

        def read(self):
            return list(robot.START)

        def close(self):
            pass

    robot.Arm = _NoArm
    return robot._look_pad()


def _front(robot, vision):
    """支架相机拍一张，做相机对齐和"相机有没有被碰"的检查（都是项目二自己的函数）。返回 (原图, 640×360 小图, 对齐矩阵或 None, 来源, 检查结果)。"""
    import cv2

    big = robot.snap("front", (1920, 1080))
    if big is None:
        return None
    small = cv2.resize(big, (vision.W, vision.H), interpolation=cv2.INTER_AREA)
    A = vision.to_ref(small, vision.marker_corners_full(big))
    source = "markers" if A is not None else "cache"
    if A is None:
        A = vision.cached_affine()
    return big, small, A, source, vision.camera_shift(big, A)


def rtcamwatch(robot, vision, seconds: str) -> None:
    """把支架相机调回原位用（本人 2026-12-07 要的）：反复拍照，把"相机偏了多少像素"念出来，越小越好。只拍照、只说话，不开串口。

    用的是项目二自己的相机检查（和 rtlocate 报 camera_moved 的是同一个数，门槛 4 px）。连续 3 次都在 1 px 以内就说"好了"并结束；到时间也结束。
    """
    import time

    t0, rows, good = time.monotonic(), [], 0
    while time.monotonic() - t0 < float(seconds):
        got = _front(robot, vision)
        if got is None:
            robot.say("相机打不开")
            return robot.out(ok=False, error="支架相机打不开", readings=rows)
        check = got[4]
        shift, rot = check.get("shift_px"), check.get("rotation_deg")
        rows.append(dict(t=round(time.monotonic() - t0, 1), shift_px=shift, rotation_deg=rot, status=check.get("status")))
        if shift is None:
            robot.say("比不出来")
            continue
        robot.say(f"{shift:.1f}")
        good = good + 1 if shift < 1.0 else 0
        if good >= 3:
            robot.say("好了，一像素以内")
            break
    robot.out(ok=True, settled=good >= 3, readings=rows)


def rtsnap(robot, vision, cam: str, path: str) -> None:
    """只拍一张存下来，不开串口、不动机械臂。支架相机存的是 640×360 的小图（和 rtlocate 做差用的同一种），并报告相机对齐和有没有被碰。"""
    import cv2

    if cam not in ("front", "wrist"):
        return robot.out(ok=False, error="相机只能是 front 或 wrist")
    if cam == "wrist":
        img = robot.snap("wrist")
        if img is None:
            return robot.out(ok=False, error="手腕相机打不开")
        extra = {}
    else:
        got = _front(robot, vision)
        if got is None:
            return robot.out(ok=False, error="支架相机打不开")
        _, img, A, source, check = got
        extra = dict(align_source=source if A is not None else None, affine=None if A is None else [[float(v) for v in row] for row in A],
                     camera_check=check)
    if not cv2.imwrite(path, img):
        return robot.out(ok=False, error=f"照片写不进 {path}")
    robot.out(ok=True, camera=cam, path=path, size=[int(img.shape[1]), int(img.shape[0])], brightness=round(float(img.mean()), 1), **extra)


TOUCH_MAX_K = 1.0        # 下探总量的硬上限：1 个 UP（项目二注释里 1 个 UP 约 5 cm）。命令行给得再大也不超过它
TOUCH_NEAR = 60          # 开始时离这个目标的抓取位最多差这么多计数（和项目二 descend 判断"在上方"用的 60 一样）


def _touch_keys():
    """操作者的按键。终端里：↓ / j 往下一步，↑ / k 往上一步，f 切换粗 / 细步，回车 / s 记下这一点，q 放弃。
    不是终端时（测试）：从标准输入读单词 down / up / fine / save / quit。"""
    if not sys.stdin.isatty():
        for line in sys.stdin:
            yield from line.split()
        return
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)           # 逐键读、不回显；Ctrl+C 仍然有效
        while True:
            ch = os.read(fd, 1)
            if not ch:
                return
            if ch == b"\x1b":
                yield {b"[A": "up", b"[B": "down"}.get(os.read(fd, 2), "")
            else:
                yield {b"j": "down", b"k": "up", b"f": "fine", b"\r": "save", b"\n": "save", b"s": "save", b"q": "quit"}.get(ch.lower(), "")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def rttouch(robot, out_path: str, step: float, max_k: float, push_stop: int) -> None:
    """量"抓取位到桌面"的差量：机械臂已经在某个目标的抓取位（look → hover → descend 之后），操作者一步步往下点，指尖碰到桌面时记下关节。

    每一步都是从名义抓取位沿项目二的"竖直往上"方向（up_for）反着走 k 个 UP，k 只在 [0, max_k] 里；目标超出项目二的限位就拒绝这一步，不夹紧。
    每步走完看读数：关节被桌面顶住时读数会比指令"高"，比开始时多出 push_stop 计数以上就自动退回一步并提示。
    走的是项目二的 Arm.move（慢速、带它的跟踪 / 坏读 / 到位保护）。结束时回到抓取位；出故障或 Ctrl+C 时停在原地、保持力矩。
    """
    import time

    import numpy as np

    def tell(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    st = robot.load_state()
    if "target" not in st or st.get("phase") != "grasp":
        return robot.out(ok=False, error="要先 look → hover → descend，停在抓取位再量")
    if not (0 < step <= 0.1 and 0 < max_k <= TOUCH_MAX_K and push_stop > 0):
        return robot.out(ok=False, error=f"参数不对：每步 0–0.1 个 UP，总量不超过 {TOUCH_MAX_K} 个 UP")
    _, grasp, _ = robot._target_poses(st)
    up = np.asarray(robot.up_for(grasp), float)
    watch = [j for j in range(5) if abs(up[j]) >= 0.2 * np.abs(up[:5]).max()]     # 只看"往上"方向里动得多的关节（起点区是肩和腕俯仰）
    arm = robot.Arm()
    keys = _touch_keys()
    k, fine, steps, backed_off, p, tgt = 0.0, False, [], False, None, None
    try:
        cur = arm.read()
        if max(abs(cur[i] - grasp[i]) for i in range(5)) > TOUCH_NEAR:
            return robot.out(ok=False, error="不在这个目标的抓取位，先 descend", joints=cur)
        if robot._gripper_closed(cur):
            return robot.out(ok=False, error="夹爪要张开着量", joints=cur)
        base = [*[int(v) for v in grasp[:5]], int(cur[5])]
        lag0 = np.asarray(cur[:5], float) - np.asarray(base[:5], float)
        p, tgt = cur, base
        tell(f"在抓取位。↓ 往下一步（每步 {step} 个 UP）  ↑ 往上一步  f 细步  回车 记下  q 放弃。最多往下 {max_k} 个 UP。")
        for key in keys:
            if key == "fine":
                fine = not fine
                tell(f"{'细' if fine else '粗'}步：每步 {step / 2 if fine else step} 个 UP")
                continue
            if key in ("down", "up"):
                k2 = round(k + (step / 2 if fine else step) * (1 if key == "down" else -1), 4)
                if k2 < 0:
                    tell("已经在抓取位，不再往上")
                    continue
                if k2 > max_k:
                    tell(f"已经到下探上限（{max_k} 个 UP），不再往下")
                    continue
                want = np.asarray(base, float)
                want[:5] -= k2 * up[:5]
                want = [int(round(v)) for v in want]
                over = [j for j in range(6) if not robot.LIMITS[j, 0] <= want[j] <= robot.LIMITS[j, 1]]
                if over:
                    tell(f"关节 {over[0] + 1} 会超出限位，拒绝这一步")
                    steps.append(dict(k=k2, refused="limit", joint=over[0] + 1))
                    continue
                p, tgt, k = arm.move(want, robot.VSLOW), want, k2
                err = np.asarray(p[:5], float) - np.asarray(tgt[:5], float) - lag0
                push = float(max(np.sign(up[j]) * err[j] for j in watch))
                steps.append(dict(k=k, cmd=tgt, read=[int(v) for v in p], push=round(push, 1)))
                tell(f"k = {k:.3f} 个 UP，顶住量 {push:+.0f} 计数")
                if key == "down" and push > push_stop:
                    k2 = round(max(0.0, k - (step / 2 if fine else step)), 4)
                    want = np.asarray(base, float)
                    want[:5] -= k2 * up[:5]
                    want = [int(round(v)) for v in want]
                    p, tgt, k, backed_off = arm.move(want, robot.VSLOW), want, k2, True
                    steps.append(dict(k=k, cmd=tgt, read=[int(v) for v in p], backed_off=True))
                    tell(f"读数比指令高出 {push:.0f} 计数，看起来已经顶住桌面：退回一步到 k = {k:.3f}。觉得就是这里就按回车。")
                continue
            if key in ("save", "quit"):
                saved = key == "save"
                rec = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), target=st["target"], offset=st.get("offset", [0, 0]), k=k, up=[float(v) for v in up],
                           grasp_cmd=base, grasp_read=[int(v) for v in cur], touch_cmd=tgt, touch_read=[int(v) for v in p],
                           delta_read=[int(p[j] - cur[j]) for j in range(5)], backed_off=backed_off, step=step, steps=steps)
                back = arm.move(base, robot.VSLOW)
                if saved:
                    with open(out_path, "w") as f:
                        json.dump(rec, f, ensure_ascii=False)
                return robot.out(ok=True, saved=saved, k=k, delta_read=rec["delta_read"], backed_off=backed_off, n_steps=len(steps),
                                 path=out_path if saved else None, at="grasp", joints=back)
        back = arm.move(base, robot.VSLOW)          # 输入结束了还没说记不记：当作放弃
        robot.out(ok=True, saved=False, k=k, n_steps=len(steps), at="grasp", joints=back)
    except robot.MotionFault as e:
        robot.out(ok=False, error=f"{e}。已停下、保持力矩，没有做任何补救动作", fault=e.kind, k=k, **e.info)
    except KeyboardInterrupt:
        robot.out(ok=False, error="被 Ctrl+C 中断：停在当前位置、保持力矩，没有回抓取位", interrupted=True, k=k)
    finally:
        keys.close()
        arm.close()


HIGH_EXTRA = 1.6          # 带 --hover-high 时差量上限放宽这么多：悬停抬到项目二的平移高度（它的 CLEAR = 1.6 个 UP）
HOVER_EXTRA_MAX = 1.0     # --hover-extra 最多这么多 UP：起点区 351 个能算的点上，抬高悬停再加 1.0 个 UP 肩关节最高正好到限位 2080，
                          # 加 1.2 有 52 个点超限（2026-12-09 离线按手教表算，Claude 定的）。超出限位的目标照样逐个拒绝，这里只挡写错的数
RES_MAX = 200             # 示范给的"高度以外的关节差量"每个关节最多这么多计数（约 17.5°）；瓶子的示范最大 133
K_RANGE = (-0.3, 0.8)     # 示范给的高度差量（单位：项目二的 UP）允许的范围；超出就拒绝，不夹紧。0.8 大约就是药盒的悬停高度


def _along(delta, up) -> tuple[float, list[int]]:
    """关节差在"竖直往上"方向上的分量（几个 UP），和扣掉它之后剩下的。"""
    import numpy as np

    d, u = np.asarray(delta, float)[:4], np.asarray(up, float)[:4]
    k = float(d @ u / (u @ u))
    return k, [int(round(v)) for v in d - k * u]


def rtdemofit(robot, demo_json: str) -> None:
    """一条示范和项目二的手教表对照：合爪处比药盒那一层的抓取位高几个 UP；松手处比放置垫上药盒的夹取位高几个 UP。只算，不开串口。

    示范前物体在哪（located_px）、放下后在哪（placed_px）都是支架相机基准画面的像素，由采集流程拍照得到。
    """
    import numpy as np

    import grasp_map

    d = json.loads(Path(demo_json).read_text())
    res = dict(ok=True)
    loc, placed = d.get("located_px"), d.get("placed_px")
    if loc:
        gm = robot.GraspMap(robot.load())
        xy = np.array([loc["x"], loc["y"]], float)
        if not gm.inside(xy):
            return robot.out(ok=False, error="示范时物体不在手教覆盖的范围里，对照不了")
        g = gm.pose(xy, loc.get("yaw", 0.0), "grasp")
        h = gm.pose(xy, loc.get("yaw", 0.0), "hover")
        k, rest = _along(np.array(d["grasp_joints"][:4], float) - np.array(g[:4], float), robot.UP)
        res.update(grasp_k=round(k, 3), grasp_residual=rest, hover_k=round(_along(np.array(h[:4], float) - np.array(g[:4], float), robot.UP)[0], 3))
    if placed:
        pm = grasp_map.PadModel()
        xy = np.array([placed["x"], placed["y"]], float)
        if pm.inside(xy):
            g = pm.pose(xy, pm.a0, "grasp")
            k, rest = _along(np.array(d["release_joints"][:4], float) - np.array(g[:4], float), robot.pad_up())
            res.update(place_k=round(k, 3), place_residual=rest)
        else:
            res.update(place_k=None, place_note="放下的位置不在放置垫模型的范围里")
    robot.out(**res)


def install_place_at_hover(robot, refuse) -> None:
    """--place-k-hover：在悬停高度夹住的物体（立着的瓶子夹空后的那一步，本人 2026-12-08 定），松手高度跟着这次目标的悬停高度走。

    悬停位比抓取位高几个 UP 在起点区各处不一样（瓶子示范处 0.81，12-08 那一带约 1.0），写死一个数会差约 1 cm。
    两边都相对药盒的夹取层：夹的时候指尖离起点区那一层多高，松手时就离放置垫那一层多高。没实测过；两处桌面离各自那一层差约 ±0.1 个 UP。
    """
    import numpy as np

    st = robot.load_state()
    if "target" not in st:
        refuse("--place-k-hover：没有起点区的目标，算不出悬停高度")
    hover, grasp, _ = robot._target_poses(st)
    k = _along(np.asarray(hover, float)[:4] - np.asarray(grasp, float)[:4], robot.up_for(grasp))[0]
    if not 0.0 <= k <= K_RANGE[1] + HIGH_EXTRA:
        refuse(f"--place-k-hover：算出的悬停高度 {k:.3f} 不在允许的范围 [0, {K_RANGE[1] + HIGH_EXTRA}] 里（单位 UP）")
    robot.PLACE_CLEAR = round(float(k), 3)


UNDER_BASE_TOL = 20      # raised()：底座离某个抬高悬停位（或它的抓取位）不超过这么多计数，才算在它正下方、按它的高度封顶。Claude 定的（约 1.8°）


def _lift_room(p5, up5, limits) -> float:
    """从 p5 沿 up5 最多还能抬几个 UP 不出关节限位（往上抬时每个关节往它走的那一头算）。已经在限位外面的方向给负数。"""
    room = float("inf")
    for j in range(5):
        u = float(up5[j])
        if u > 1e-9:
            room = min(room, (float(limits[j, 1]) - float(p5[j])) / u)
        elif u < -1e-9:
            room = min(room, (float(limits[j, 0]) - float(p5[j])) / u)
    return room


def install_height_offsets(robot, grasp_k: float | None, place_k: float | None, res: list[int] | None = None, hover_high: bool = False,
                           wrist_rel: int | None = None, hover_extra: float = 0.0) -> None:
    """按示范给的高度差量改抓取和放置的高度（不改项目二的文件，只在这个进程里包一层）。

    抓取：项目二给出的抓取位再沿"往上"抬 grasp_k 个 UP；悬停位不变。放置到垫子：松手高度在药盒夹取位上方 place_k 个 UP（项目二的 PLACE_CLEAR）。
    wrist_rel：起点区目标的悬停位和抓取位，手腕旋转都固定成"底座 + wrist_rel"（夹爪相对底座的转角，项目二手教表用的同一个量），
    不按物体在照片里的朝向转。手腕相机要和参考画面比，画面的朝向得一样（立着的瓶子是圆的，夹爪转到哪个角度都能夹）。
    结果超出项目二的关节限位就拒绝（和项目二自己"不在覆盖范围"的拒绝一样，一行 JSON 后退出），不夹紧。
    hover_extra：hover_high 的悬停位在平移高度上再抬这么多 UP（本人 2026-12-09 04:2x："立着的物体…只是移动到正上方，然后再下降到位夹取"）。
    项目二从 park 到悬停是一条关节空间的平滑轨迹，一边过去一边往下；原来的抬高悬停只比瓶子的夹取位高 0.5–1.15 个 UP，
    手指到瓶子跟前时差不多在瓶盖那么高，04:17 那次一路过去把瓶子碰倒了。抬到这里以后，descend 从这里一次竖直下到示范高度。
    """
    import numpy as np

    high: list[list[int]] = []          # 抬高后的悬停位（起点区的、放置垫的）：raised() 遇到它们不再往上加
    under: dict[tuple, set[int]] = {}   # 每个抬高悬停位：机械臂在它正下方时底座的指令（悬停、抓取各一个；带示范差量时两个不一样）
    raised0 = robot.raised
    if grasp_k is not None or hover_high or wrist_rel is not None:
        real = robot._target_poses

        def target_poses(st):
            hover, grasp, xy = real(st)
            up = np.asarray(robot.up_for(grasp), float)
            new = np.asarray(grasp, float)[:5] + (grasp_k or 0.0) * up[:5]
            if res:
                new[:len(res)] += np.asarray(res, float)          # 示范的抓取位和手教表之间除了高度以外剩下的关节差量（高的物体在照片里的中心不是它的底）
            new = [int(round(v)) for v in new]
            if hover_high:               # 悬停在项目二的平移高度（它自己的 raised()），高过立着的高物体再过去；起点区的再加 hover_extra
                extra = float(hover_extra) if st["target"].get("area", "start") == "start" else 0.0
                hover = [*[int(v) for v in raised0(hover, robot.CLEAR + extra)[:5]], *hover[5:]]
            if wrist_rel is not None and st["target"].get("area", "start") == "start":
                hover = [*hover[:4], int(hover[0]) + int(wrist_rel), *hover[5:]]
                new = [*new[:4], int(new[0]) + int(wrist_rel)]
            if hover_high and not any(np.array_equal(hover[:5], h[:5]) for h in high):
                high.append(hover)
            if hover_high:
                under.setdefault(tuple(int(v) for v in hover[:5]), set()).update({int(hover[0]), int(new[0])})
            for name, q in (("抓取位", new), ("悬停位", hover)):
                if any(not robot.LIMITS[j, 0] <= q[j] <= robot.LIMITS[j, 1] for j in range(5)):
                    raise SystemExit(json.dumps(dict(ok=False, error=f"按示范算出的{name}超出关节限位，拒绝移动", pose=[int(v) for v in q[:5]]), ensure_ascii=False))
            return hover, [*new, *grasp[5:]], xy

        robot._target_poses = target_poses
    if hover_high:
        pad0 = robot.grasp_map.PadModel.pose

        def pad_pose(self, xy, a, kind):
            q = pad0(self, xy, a, kind)
            if kind != "hover":
                return q
            q2 = [*[int(round(v)) for v in np.asarray(q, float)[:5] + robot.CLEAR * np.asarray(robot.pad_up(), float)[:5]], *q[5:]]
            if any(not robot.LIMITS[j, 0] <= q2[j] <= robot.LIMITS[j, 1] for j in range(5)):
                raise SystemExit(json.dumps(dict(ok=False, error="放置垫上方抬高后超出关节限位，拒绝移动", pose=q2[:5]), ensure_ascii=False))
            if not any(np.array_equal(q2[:5], h[:5]) for h in high):
                high.append(q2)
            under.setdefault(tuple(int(v) for v in q2[:5]), set()).add(int(q2[0]))
            return q2

        robot.grasp_map.PadModel.pose = pad_pose

        def raised(pose, k: float = robot.CLEAR):
            """已经在抬高后的悬停位：不再往上加。在某个抬高悬停位正下方（底座差不超过 UNDER_BASE_TOL）的姿势，抬到它那么高为止（按肩关节比）；
            不在任何一个正下方的照旧抬（不拿别处的悬停高度来比：状态里的目标和机械臂所在的位置对不上时，会把抬高算成 0，2026-12-09 审查）。都不超出关节限位。

            超出限位时项目二会在下发时逐个关节夹住（肩关节停在 2080，肘和腕俯仰照走），抬的方向就歪了。这里改成整体少抬一点，
            还是沿"往上"的方向，并在错误输出里写一行（commands.jsonl 的 stderr 里看得到）。这是中途抬高的那一点，不是目标位：目标位超限照样拒绝。
            """
            p5 = np.asarray(pose, float)[:5]
            if any(np.abs(p5 - np.asarray(h, float)[:5]).max() <= 2 for h in high):
                return [int(round(v)) for v in pose]
            up = np.asarray(robot.up_for(pose), float)
            same = [h for h in high if np.array_equal(np.asarray(robot.up_for(h), float), up)
                    and any(abs(p5[0] - b) <= UNDER_BASE_TOL for b in under.get(tuple(int(v) for v in h[:5]), ()))]
            if same and abs(up[1]) > 1e-6:
                k = min(k, max(0.0, max((h[1] - p5[1]) / up[1] for h in same)))
            room = _lift_room(p5, up[:5], robot.LIMITS)
            if k > room:
                print(f"rt_launcher: 往上抬从 {k:.2f} 减到 {max(room, 0.0):.2f} 个 UP：再抬会超出关节限位，姿势 {[int(v) for v in p5]}",
                      file=sys.stderr)
                k = max(room, 0.0)
            return raised0(pose, k)

        robot.raised = raised
        # 这条命令自己不一定算目标（park、recover 不算），high 就是空的：从抬高后的悬停位回 park 会再抬 1.6 个 UP（2026-12-09 审查发现，
        # 加了 hover_extra 以后瓶子示范处肩关节要到 2114，超限被项目二夹住）。先按状态里的目标算一次，raised() 才知道抬高后的悬停位在哪。
        # 算不了（目标不在覆盖范围、超限）这里不拒绝：park、recover 要能走，抬高还有上面的限位兜着
        n0 = len(high)
        try:
            st0 = robot.load_state()
            if "target" in st0 and st0["target"].get("area", "start") == "start":
                robot._target_poses(st0)
        except (SystemExit, Exception) as e:          # noqa: BLE001
            why = str(e.code if isinstance(e, SystemExit) else e)
            try:
                why = json.loads(why).get("error", why)      # 只留原因，不把拒绝的那行 JSON 原样抄进 stderr（这条命令本身没被拒绝）
            except (ValueError, AttributeError):
                pass
            got = "算出了抬高悬停位，" if len(high) > n0 else "没算出抬高悬停位，"
            print(f"rt_launcher: 状态里的目标{got}但它不能用来移动（{why[:160]}）；这条命令照常执行，raised() 另外按关节限位限高", file=sys.stderr)
    if place_k is not None:
        robot.PLACE_CLEAR = float(place_k)


HOLD_TOL = 30          # 读数离上一条指令每个关节都不超过这么多计数，才保持上一条指令。Claude 定的：夹取高度静差 15–25（12-08 实测），park 肘 −25
HOLD_MAX_AGE = 600.0   # 上一条指令是这么多秒以内写的才用；更早的（中间可能断过电、被别的程序动过）照项目二的做法。Claude 定的
HOLD_PUSH = 3          # 管上下的关节（肩、腕俯仰）读数比指令"高"出超过这么多计数，就是被东西托着、舵机在往下顶：这个关节不保持，
                       # 照项目二设成读数（卸掉）。往下探判碰到的门限是 8（GUARD_FLAGS），这里取得更紧；空中腕俯仰会高出 4–5（12-08 真机），
                       # 那时腕俯仰设成读数，没见它往下沉过。Claude 定的（审查建议 3）


def install_hold(robot, path: Path, log: Path, word: str, tol: int = HOLD_TOL, max_age: float = HOLD_MAX_AGE, push_max: int = HOLD_PUSH) -> None:
    """开串口时保持上一条指令，不把目标重设成当前读数（本人 2026-12-09 同意："两件都做，先做第1件"）。

    项目二每条命令打开从臂（Arm.__init__）时先把目标写成当前读数再上力矩，"不会突然动"。可机械臂扛着重量时读数本来就比指令低一截（静差），
    目标一重设，扛着的那点力就卸了：肩关节每条命令沉约 2 计数，小幅往上又走不动，回同一个指令三次读数 1776 → 1764 → 1758（12-08 真机）。
    这里把从臂串口包一层：每次写指令都记到 path（所有经过启动器的命令共用一个文件）；开串口后的第一条指令（就是那次"设成读数"）换成上一条指令，
    条件是记录在 max_age 秒以内、读数的 5 个关节离它都不超过 tol。舵机断电前本来就在保持这条指令，所以正常情况下这一下什么都不动；
    记录太旧、离得太远（断过电、被手推过、别的程序动过）就照项目二的做法设成读数。夹爪照项目二的逻辑（合爪时存的指令），不管。
    只保持"往下沉"的那种差，逐个关节看：管上下的关节（肩、腕俯仰）读数在指令下面（沿项目二的"往上"方向）是扛重量，保持；
    读数在指令上面超过 push_max（指尖顶着桌面、瓶盖，舵机在往下顶）是被托着，这个关节照项目二设成读数、把劲卸掉（往下探判碰到也是看这个方向）。
    每次的决定记一行到 log（记不下来不影响动作）。项目二的文件不改，只在这个进程里换掉模块里的 NexArmPort。
    """
    import time

    import numpy as np

    real_port = robot.NexArmPort
    follower = getattr(robot, "FOLLOWER_PORT", None)
    state: dict = {"held": None}

    def note(**kw) -> None:
        try:
            with open(log, "a") as f:
                f.write(json.dumps(dict(t=round(time.time(), 3), word=word, **kw), ensure_ascii=False) + "\n")
        except OSError:
            pass                                    # 日志写不下去（盘满、只读）不能让开串口或者走到一半的轨迹出错

    def pushing(reading: list[int], cmd: list[int]) -> dict[int, float]:
        """管上下的关节上，读数比指令高出多少计数（沿"往上"；正的 = 被托着、舵机往下顶）。键是关节下标。"""
        try:
            up = np.asarray(robot.up_for(reading), float)[:5]
        except Exception:
            up = np.asarray(robot.UP, float)[:5]
        watch = [j for j in range(5) if abs(up[j]) >= 0.2 * np.abs(up).max()]
        return {j: float(np.sign(up[j]) * (reading[j] - cmd[j])) for j in watch}

    def held_for(reading: list[int]) -> list[int] | None:
        try:
            rec = json.loads(path.read_text())
            cmd, age = [int(v) for v in rec["cmd"]], time.time() - float(rec["t"])
        except (OSError, ValueError, KeyError, TypeError):
            note(used=False, why="no_record", reading=reading)
            return None
        far = max(abs(reading[j] - cmd[j]) for j in range(5))
        if age > max_age or age < 0 or far > tol:
            note(used=False, why="too_old" if not 0 <= age <= max_age else "too_far", reading=reading, last=cmd, age=round(age, 1), far=far)
            return None
        push = pushing(reading, cmd)
        pressed = sorted(j for j, v in push.items() if v > push_max)
        sent = [int(reading[j]) if j in pressed else cmd[j] for j in range(5)]
        note(used=True, reading=reading, last=cmd, sent=sent, age=round(age, 1), far=far,
             push={str(j + 1): round(v, 1) for j, v in push.items()}, released=[j + 1 for j in pressed])
        return sent

    class HoldPort:
        def __init__(self, name=None, *a, **k) -> None:
            self._p = real_port(name, *a, **k)
            self._follower = follower is None or name == follower
            self._first = True

        def __getattr__(self, attr):
            return getattr(self._p, attr)

        def __enter__(self):
            self._p.__enter__()
            return self

        def __exit__(self, *exc):
            return self._p.__exit__(*exc)

        def write_positions(self, c) -> None:
            c = [int(v) for v in c]
            if self._follower and self._first:
                self._first = False
                h = held_for(c)
                if h is not None:
                    c = [*h[:5], c[5]]
                    state["held"] = c
            self._p.write_positions(c)
            if self._follower:
                record(c)

    def record(c: list[int]) -> None:
        # 记不下来不能让正在走的动作出错；但旧记录必须删掉，免得下一条命令保持一个过时的指令
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(cmd=c, t=time.time(), word=word)))
            os.replace(tmp, path)
        except OSError as e:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            if not state.get("record_failed"):
                state["record_failed"] = True
                note(used=None, why="record_failed", error=str(e))

    robot.NexArmPort = HoldPort
    real_init = robot.Arm.__init__

    def init(self, *a, **k) -> None:
        state["held"] = None
        real_init(self, *a, **k)
        if state["held"] is not None:
            self.cmd = list(state["held"])          # 之后的轨迹从保持的指令出发，不从读数出发（否则第一步又把目标拉回读数）

    robot.Arm.__init__ = init


def install_grip_ceiling(robot, gmax: int) -> None:
    """--grip-max 放宽之后，写给从臂的夹爪指令不超过 gmax。

    项目二按力道合爪（_ramp_close，cap = None）每步加 GRIP_STEP、"小于 GRIP_MAX 就再加一步"，最后一步会越过 GRIP_MAX 最多 GRIP_STEP − 1
    （原来 2100 时空合指令 2103–2114），而且直接写串口、不经过 LIMITS。放宽到本人定的上限以后，这一步不许越过上限：
    越过不到一步的截到 gmax（就是项目二"合到 GRIP_MAX 为止"的本意）；越过一步以上说明哪里算错了，抛异常停下，不悄悄截。
    """
    real_arm = robot.Arm
    step = int(getattr(robot, "GRIP_STEP", 15))

    class CeilingArm(real_arm):
        def __init__(self) -> None:
            super().__init__()
            port = self.port
            write0 = port.write_positions

            def write(c):
                c = [int(v) for v in c]
                if c[5] > gmax:
                    if c[5] - gmax >= step:
                        raise RuntimeError(f"夹爪指令 {c[5]} 超过放宽后的上限 {gmax} 一步以上：不写")
                    c[5] = gmax
                return write0(c)

            port.write_positions = write

    robot.Arm = CeilingArm
    ramp0 = robot._ramp_close

    def ramp(*a, **k):          # 项目二记下、报出的最终指令（state 的 grip_cmd、命令结果的 command）和真正写下的一致
        return min(int(ramp0(*a, **k)), gmax)

    robot._ramp_close = ramp


def install_grip_lead(robot, lead: int) -> None:
    """遥操作录示范时限制夹爪的力：写给从臂夹爪的指令最多比它最近一次读数多 lead 计数（只会让指令变小）。

    项目二的 teleop 对夹爪只有一个固定上限 GRIP_CAP（为软药盒定的 1660）；硬的新物体没有合适的固定上限，
    主臂捏到底时从臂夹爪会用全力顶着。这里照项目二 gripfollow 的做法（GRIPFOLLOW_LEAD = 40，12-04 上机用过）加在串口这一层。
    """
    real_arm = robot.Arm

    class LeadArm(real_arm):
        def __init__(self) -> None:
            super().__init__()
            port, last = self.port, {"g": None}
            write0, read0 = port.write_positions, port.read_positions

            def read(*a, **k):
                r = read0(*a, **k)
                g = r.positions[5]
                if 0 <= g <= 4095:
                    last["g"] = int(g)
                return r

            def write(c):
                c = [int(v) for v in c]
                if last["g"] is not None and c[5] > last["g"] + lead:
                    c[5] = last["g"] + lead
                return write0(c)

            port.write_positions, port.read_positions = write, read

    robot.Arm = LeadArm


LANDING_ITER_HARD = 10        # 落点修正的精确解最多迭代几步（场文件里写的不能超过）。收敛很快（|n·G·n| 约 0.15），5 步就到 0.01 px 以内
LANDING_P2_FILES = ("agent/calibration/teach_points.jsonl", "agent/grasp_map.py")     # 落点误差场跟着这两份走


def landing_at(F: dict, xy) -> "np.ndarray":
    """落点误差场在 xy 的值 L（基准像素）：按项目二手教表去 xy，夹爪实际落在 xy + L。F 是场景库 landing_field.json 的内容（线性场）。"""
    import numpy as np

    x0, sx, y0, sy = (float(v) for v in F["norm"])
    f = np.array([1.0, (float(xy[0]) - x0) / sx, (float(xy[1]) - y0) / sy])
    return np.array([float(np.dot(F["wx"], f)), float(np.dot(F["wy"], f))])


def closing_axis(gm, angle_deg: float, wrist_rel: int | None = None, cpd: float = 4096 / 360) -> tuple["np.ndarray", float]:
    """两指合拢的方向 n（基准画面里的单位向量），和它对应的药盒朝向（度）。

    项目二按物体朝向 a 转手腕，两指沿 a 的垂直方向 (−sin a, cos a) 合拢（杯子：a 是轮廓的朝向）。
    手腕固定成"底座 + wrist_rel 计数"时（立着的瓶子，不按朝向转）：反查手教表，哪个朝向配的就是这个转角（夹爪对称，差 180° 一样）。
    wrist_rel −94 → 约 31°（2026-12-12 离线分析）。只用手教表里朝向和转角的对应，没有按位置修（分析估 D 格约差 8°，见 docs/roadmap.md）。
    """
    import numpy as np

    a = float(angle_deg)
    if wrist_rel is not None:
        cand = np.arange(-90.0, 90.0, 0.1)
        d = np.abs((np.array([gm.wrist_rel(c) for c in cand]) - float(wrist_rel) / cpd + 90.0) % 180.0 - 90.0)
        a = float(cand[int(np.argmin(d))])
    r = np.radians(a)
    return np.array([-np.sin(r), np.cos(r)]), a


def landing_shift(F: dict, p, n, clip_max: float) -> dict:
    """沿合爪方向 n 抵消落点误差（只修这一个方向）。e = L(p)·n；|e| < threshold_px 不修（shift 0，B、C 格照旧）。
    要修时解 q = p − (L(q)·n) n（场在挪的方向上还在变，一次算会少约 2 px），shift = q − p；
    长度超过 clip（场文件的 clip_px 和 clip_max 取小）就截到 clip，记 clipped。返回修正记录。"""
    import numpy as np

    p, n = np.asarray(p, float), np.asarray(n, float)
    L = landing_at(F, p)
    e = float(L @ n)
    thr, clip = float(F["threshold_px"]), min(float(F["clip_px"]), float(clip_max))
    rec = dict(landing_px=[round(float(v), 2) for v in L], e=round(e, 2), threshold_px=thr, clip_px=clip, applied=False,
               shift=[0.0, 0.0], shift_px=0.0, clipped=False, iterations=0)
    if abs(e) < thr:
        return rec
    q, k = p.copy(), 0
    for k in range(1, int(F["iterations"]) + 1):
        q1 = p - float(landing_at(F, q) @ n) * n
        done = float(np.linalg.norm(q1 - q)) < 0.01
        q = q1
        if done:
            break
    s = q - p
    m = float(np.linalg.norm(s))
    clipped = m > clip
    if clipped:
        s = s * clip / m
    rec.update(applied=True, shift=[round(float(v), 2) for v in s], shift_px=round(min(m, clip), 2), unclipped_px=round(m, 2), clipped=clipped,
               iterations=k, residual_px=round(float((s + landing_at(F, p + s)) @ n), 2))       # 修完以后沿 n 还差多少（按场算）
    return rec


def _landing_field_problem(F) -> str | None:
    """场文件缺项、写错：返回原因（拒绝，不猜）。"""
    import math

    def nums(v, k):
        return isinstance(v, list) and len(v) == k and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)

    if not isinstance(F, dict):
        return "不是一个 JSON 对象"
    for key, k in (("norm", 4), ("wx", 3), ("wy", 3)):
        if not nums(F.get(key), k):
            return f"{key} 要是 {k} 个数"
    if not (F["norm"][1] and F["norm"][3]):
        return "norm 的两个比例不能是 0"
    if not nums([F.get("threshold_px")], 1) or F["threshold_px"] < 0:
        return "threshold_px 要是不小于 0 的数"
    if not nums([F.get("clip_px")], 1) or F["clip_px"] <= 0:
        return "clip_px 要是正数"
    it = F.get("iterations")
    if isinstance(it, bool) or not isinstance(it, int) or not 1 <= it <= LANDING_ITER_HARD:
        return f"iterations 要是 1–{LANDING_ITER_HARD} 的整数"
    if not isinstance(F.get("id"), str) or not isinstance(F.get("p2_sha256"), dict):
        return "缺 id 或 p2_sha256"
    return None


def rtaim(robot, x: str, y: str, angle: str, field_json: str = "", wrist_rel: int | None = None) -> None:
    """把项目二的目标设成一个给定的像素位置（不拍照、不开串口）：量桌面时桌上没有物体可找。位置来自场景库，不在手教覆盖范围里就拒绝。

    field_json：场景库的落点误差场（landing_field.json，2026-12-12 加，见 docs/roadmap.md）。给了就沿合爪方向抵消项目二手教表的开环落点误差
    （适配器只给物体库里写了 aim_correct: landing_field 的姿态：立着的瓶子和杯子）。修正量存成项目二的 offset，center_ref 还是瞄的点，
    hover / descend / pick / carry 都按 center_ref + offset 走（项目二 _target_poses），记录里两个都有。
    修正后的点不在覆盖范围里：拒绝，不退回不修的点。场是按另一版手教表拟合的（项目二那两份文件的哈希对不上）：拒绝（landing_field_stale）。
    wrist_rel：手腕固定成"底座 + wrist_rel"（--wrist-rel，立着的瓶子）时合爪方向由它定，不由 angle 定。
    """
    import hashlib

    import numpy as np

    c = np.array([float(x), float(y)])
    off, extra = np.zeros(2), {}
    if field_json:
        try:
            F = json.loads(Path(field_json).read_text())
        except (OSError, ValueError) as e:
            return robot.out(ok=False, refused="landing_field_bad", error=f"落点误差场读不出来：{e}", target=c.tolist())
        bad = _landing_field_problem(F)
        if bad:
            return robot.out(ok=False, refused="landing_field_bad", error=f"落点误差场 {field_json} 写错了：{bad}", target=c.tolist())
        loaded = {LANDING_P2_FILES[0]: Path(robot.grasp_map.POINTS), LANDING_P2_FILES[1]: Path(robot.grasp_map.__file__)}
        stale = [k for k, p in loaded.items() if F["p2_sha256"].get(k) != hashlib.sha256(p.read_bytes()).hexdigest()]
        if stale:
            return robot.out(ok=False, refused="landing_field_stale", target=c.tolist(),
                             error=f"落点误差场是按另一版项目二手教表拟合的（{'、'.join(stale)} 的哈希对不上），拒绝：重拟（scripts/fit_landing_field.py）以后再用")
        n, a_cl = closing_axis(robot.GraspMap(robot.load()), float(angle), wrist_rel, robot.grasp_map.CPD)
        rec = landing_shift(F, c, n, robot.ALIGN_TOTAL_MAX)
        off = np.array(rec["shift"], float)
        extra = dict(correction=dict(field=F["id"], closing_deg=round(a_cl, 1), closing_axis=[round(float(v), 3) for v in n],
                                     by="wrist_rel" if wrist_rel is not None else "angle", **rec))
    cmd = c + off
    if not robot.GraspMap(robot.load()).inside(cmd):
        return robot.out(ok=False, error="修正后的点不在手教覆盖的范围里" if off.any() else "这个点不在手教覆盖的范围里",
                         target=[round(float(v), 2) for v in cmd] if off.any() else c.tolist(), **extra)
    st = robot.load_state()
    st.update(target=dict(center_ref=[float(c[0]), float(c[1])], angle_ref=float(angle)), offset=[float(off[0]), float(off[1])])
    st.pop("align", None)
    robot.save_state(st)
    robot.out(ok=True, target_ref=c.tolist(), angle_deg=float(angle),
              **({"command_ref": [round(float(v), 2) for v in cmd]} if field_json else {}), **extra)


def rtguard(robot, out_path: str, step: float, max_k: float, push_stop: int, stay: bool, lift: float, speed: float = 0.0) -> None:
    """自己往下探到碰到为止（本人 2026-12-06 提出：手臂像夹爪一样"刚好碰到、不过度"）。没有力传感器，只有位置：
    被顶住的关节读数跟不上指令，落后量就是舵机在使的劲。所以一小步一小步往下走，每步停稳读一次，
    落后量比开始时多出 push_stop 计数就算碰到，不再往下。

    起点：某个目标的抓取位（look / rtlocate / rtaim → hover → descend 之后），夹爪张开。方向、限位、每步的走法和 rttouch 一样。
    碰到之后：stay = False（量桌面）回到抓取位；stay = True（接着要合爪）退到"指令 ≈ 读数"的地方再抬 lift 个 UP，停在那里。
    一直没碰到（走完 max_k）：回抓取位，contact = false。出故障时停在原地、保持力矩。
    """
    import time

    import numpy as np

    st = robot.load_state()
    if "target" not in st or st.get("phase") != "grasp":
        return robot.out(ok=False, error="要先 hover → descend，停在抓取位再往下探")
    if not (0 < step <= 0.1 and 0 < max_k <= TOUCH_MAX_K and push_stop > 0 and 0 <= lift <= 0.2):
        return robot.out(ok=False, error=f"参数不对：每步 0–0.1 个 UP，总量不超过 {TOUCH_MAX_K} 个 UP，回抬 0–0.2 个 UP")
    _, grasp, _ = robot._target_poses(st)
    up = np.asarray(robot.up_for(grasp), float)
    watch = [j for j in range(5) if abs(up[j]) >= 0.2 * np.abs(up[:5]).max()]
    arm = robot.Arm()
    k, steps, contact, reason, p, tgt = 0.0, [], False, "max_depth", None, None

    def pose_at(kk: float) -> list[int]:
        want = np.asarray(base, float)
        want[:5] -= kk * up[:5]
        return [int(round(v)) for v in want]

    try:
        cur = arm.read()
        if max(abs(cur[i] - grasp[i]) for i in range(5)) > TOUCH_NEAR:
            return robot.out(ok=False, error="不在这个目标的抓取位，先 descend", joints=cur)
        if robot._gripper_closed(cur):
            return robot.out(ok=False, error="夹爪要张开着往下探", joints=cur)
        base = [*[int(v) for v in grasp[:5]], int(cur[5])]
        lag0 = np.asarray(cur[:5], float) - np.asarray(base[:5], float)
        p, tgt, push, jmax = cur, base, 0.0, watch[0]
        if speed > 0:
            # 连续慢速往下（本人 2026-12-06：一步一停太慢）。项目二的 follow 每个周期（50 Hz）读一次，monitor 说停就停在读数上——
            # 指令不再超前读数，也就不再使劲。匀速走时读数本来就落后一点：先取开始 0.2–0.5 秒的落后量当基线，比基线多出 push_stop 才算碰到。
            end = pose_at(max_k)
            over = [j for j in range(6) if not robot.LIMITS[j, 0] <= end[j] <= robot.LIMITS[j, 1]]
            if over:
                return robot.out(ok=False, error=f"往下探的终点会让关节 {over[0] + 1} 超出限位，拒绝", joints=cur)
            n = max(2, int(float(np.abs(np.asarray(end, float) - np.asarray(base, float))[:5].max()) / speed * robot.traj.RATE))
            rows = np.asarray(base, float) + (np.asarray(end, float) - np.asarray(base, float)) * (np.arange(1, n + 1)[:, None] / n)
            trace, early = [], []

            def monitor(i, r):
                e = np.asarray(r[:5], float) - rows[i][:5] - lag0
                v = float(max(np.sign(up[j]) * e[j] for j in watch))
                trace.append(round(v, 1))
                if 10 <= i < 25:
                    early.append(v)
                ref = float(np.median(early)) if i >= 25 else 10.0          # 基线还没取到时用一个宽一点的固定值
                return v - ref > push_stop

            p, stopped = arm.follow(rows, monitor=monitor)
            contact, reason = stopped is not None, "contact" if stopped is not None else "max_depth"
            gone = [(base[j] - p[j]) / up[j] for j in watch]          # 停下的读数离抓取位多少个 UP
            k = round(float(min(gone)) if contact else float(np.median(gone)), 3)       # 碰到时取被顶住最多的那个关节
            push = trace[-1] if trace else 0.0
            steps, tgt = [dict(continuous=True, speed=speed, rows=n, stopped_row=stopped, push_trace=trace[::5])], [int(v) for v in p]
        while speed <= 0 and k + step <= max_k + 1e-9:
            k2 = round(k + step, 4)
            want = pose_at(k2)
            over = [j for j in range(6) if not robot.LIMITS[j, 0] <= want[j] <= robot.LIMITS[j, 1]]
            if over:
                reason = "limit"
                steps.append(dict(k=k2, refused="limit", joint=over[0] + 1))
                break
            p, tgt, k = arm.move(want, robot.VSLOW), want, k2
            err = np.asarray(p[:5], float) - np.asarray(tgt[:5], float) - lag0
            pushes = {j: float(np.sign(up[j]) * err[j]) for j in watch}
            jmax = max(pushes, key=pushes.get)
            push = pushes[jmax]
            steps.append(dict(k=k, cmd=tgt, read=[int(v) for v in p], push=round(push, 1), err=[round(float(v), 1) for v in err]))
            if push > push_stop:
                contact, reason = True, "contact"
                break
        # 碰到的地方：从触发的那一步往回扣掉落后量（按落后最多的那个关节折成 UP）
        k_touch = (k if speed > 0 else round(max(0.0, k - push / abs(up[jmax])), 3)) if contact else None
        rec = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), auto=True, target=st["target"], offset=st.get("offset", [0, 0]),
                   k=k_touch, k_trigger=k, push=round(push, 1), push_stop=push_stop, contact=contact, reason=reason, up=[float(v) for v in up],
                   grasp_cmd=base, grasp_read=[int(v) for v in cur], touch_cmd=tgt, touch_read=[int(v) for v in p],
                   delta_read=[int(p[j] - cur[j]) for j in range(5)], step=step, steps=steps)
        if stay and contact:
            # 从停下时的实际读数整体往上抬 lift（本人 2026-12-06 看到：按"碰到的深度"退回去指尖还顶着桌面——
            # 肩被顶住时腕俯仰还在往下走，只按肩折算的深度偏浅）。连续模式停下时指令已经等于读数。
            k_hold = round(max(0.0, k_touch - lift), 4)
            src = p if speed > 0 else pose_at(k_touch)
            hold_pose = [*[int(round(src[j] + lift * up[j])) for j in range(5)], int(base[5])]
            end, at = arm.move(hold_pose, robot.VSLOW), "contact"
            rec.update(k_hold=k_hold, hold_cmd=hold_pose, hold_read=[int(v) for v in end])
        else:
            end, at, k_hold = arm.move(base, robot.VSLOW), "grasp", None
        with open(out_path, "w") as f:
            json.dump(rec, f, ensure_ascii=False)
        robot.out(ok=True, contact=contact, reason=reason, k=k_touch, k_trigger=k, k_hold=k_hold, push=round(push, 1), n_steps=len(steps),
                  delta_read=rec["delta_read"], path=out_path, at=at, joints=end)
    except robot.MotionFault as e:
        robot.out(ok=False, error=f"{e}。已停下、保持力矩，没有做任何补救动作", fault=e.kind, k=k, steps=steps, **e.info)
    finally:
        arm.close()


# rtshift 的硬上限（基准像素）：每次最多挪 SHIFT_STEP_HARD、累计离 look 的位置最多 SHIFT_TOTAL_HARD。用的是项目二悬停时自动对正
# 一直在用的两个数（agent/robot.py 的 ALIGN_STEP_MAX = 12、ALIGN_TOTAL_MAX = 20，注释说 20 约 3 cm）。物体库可以给更小的，不能更大
SHIFT_STEP_HARD = 12.0
SHIFT_TOTAL_HARD = 20.0
SHIFT_NEAR = 60          # 开始时离这个目标的抓取位最多差这么多计数（和 descend 判断"在上方"用的 60 一样）


def rtshift(robot, dx: str, dy: str, step_max: float, total_max: float) -> None:
    """在夹取高度平移（本人 2026-12-08 定：立着的瓶子到了夹取高度，按手腕相机平移对正）。

    dx, dy 是支架相机基准画面的像素（和项目二 align / nudge 的偏移量同一个单位），加到目标的偏移量上；新的抓取位由项目二的手教表算
    （高度、手腕朝向的开关照样生效），慢速直线（项目二的 slow_to）走过去。超出每次或累计的上限、不在抓取位、夹爪合着：都拒绝，不动，不夹紧。
    偏移量先存再动（和项目二 align 一样）：之后的 carry 从挪过的位置出发。
    """
    import numpy as np

    st = robot.load_state()
    if "target" not in st or st.get("phase") != "grasp":
        return robot.out(ok=False, error="要先 hover → descend，停在抓取位再平移")
    try:
        d = np.array([float(dx), float(dy)])
    except ValueError:
        return robot.out(ok=False, error="平移量要是两个数")
    smax, tmax = min(float(step_max), SHIFT_STEP_HARD), min(float(total_max), SHIFT_TOTAL_HARD)
    off = np.asarray(st.get("offset", [0.0, 0.0]), float) + d
    if not np.all(np.isfinite(d)) or float(np.linalg.norm(d)) > smax + 1e-6:
        return robot.out(ok=False, refused="step", error=f"一次要挪 {float(np.linalg.norm(d)):.1f} 个基准像素，超过上限 {smax:g}，拒绝", step=d.round(2).tolist())
    if float(np.linalg.norm(off)) > tmax + 1e-6:
        return robot.out(ok=False, refused="total", error=f"累计要挪 {float(np.linalg.norm(off)):.1f} 个基准像素，超过上限 {tmax:g}，拒绝",
                         offset=off.round(2).tolist())
    _, grasp0, _ = robot._target_poses(st)
    arm = robot.Arm()
    try:
        cur = arm.read()
        if max(abs(cur[i] - grasp0[i]) for i in range(5)) > SHIFT_NEAR:
            return robot.out(ok=False, error="不在这个目标的抓取位，先 descend", joints=cur)
        if robot._gripper_closed(cur):
            return robot.out(ok=False, error="夹爪要张开着平移", joints=cur)
        st2 = dict(st, offset=[float(v) for v in off])
        _, grasp1, xy = robot._target_poses(st2)          # 不在手教覆盖范围里、超出限位：在这里拒绝（一行 JSON 后退出），没动
        robot.save_state(st2)
        p = robot.slow_to(arm, [*grasp1[:5], int(cur[5])])
        # target：这次发下去的 5 个关节指令；err：走完的读数 − 指令。小幅平移时舵机常常走不到（死区、肩关节扛着整条手臂往下沉），
        # 上层按读数算机械臂实际挪了多少，不把指令当成实际位置（2026-12-08 真机：三次回到同一个指令，肩关节读数 1776 → 1764 → 1758）
        robot.out(ok=True, moved=True, offset=[round(float(v), 2) for v in off], step=d.round(2).tolist(), target_ref=xy.round(1).tolist(),
                  joints=[int(v) for v in p], delta=[int(grasp1[j] - grasp0[j]) for j in range(5)],
                  target=[int(v) for v in grasp1[:5]], err=[int(p[j] - grasp1[j]) for j in range(5)],
                  before=[int(v) for v in cur[:5]], target_before=[int(v) for v in grasp0[:5]])
    except robot.MotionFault as e:
        robot.out(ok=False, error=f"{e}。已停下、保持力矩，没有做任何补救动作", fault=e.kind, **e.info)
    finally:
        arm.close()


GRIP_GUARD = dict(step=20, period=0.06, lead=25, settle=0.15, squeeze=30)
# 合到底时读数到这个数以上算夹空。真机 2026-12-07：两指之间什么都没有时读数 2094 / 2095 / 2096 / 2094 / 2096（4 次运行）；
# 挂件被判成"夹空"的 6 次是 2079–2088，示范夹住时 2073。门槛取两堆中间。余量只有几个计数，样本也少。
FULL_EMPTY_MIN = 2091


def rtgrip_full(robot) -> None:
    """软物体的合爪（本人 2026-12-07 定："夹到不能夹为止"）：指令匀速一路加到项目二的合爪上限，中途顶住也不停，一直顶着。

    软的东西没有明显的顶住点，"顶住就停"会停在夹得很松的地方；夹到薄的地方时读数又会越过项目二的"夹住"上限被当成夹空（见 FULL_EMPTY_MIN）。
    夹没夹住只看最后的读数：到 FULL_EMPTY_MIN 以上才算夹空。舵机会一直带着这个差量顶着，直到松手。
    """
    import time

    g = GRIP_GUARD
    if getattr(robot, "_RT_GRIP_WIDENED", False):
        # 夹空门槛 FULL_EMPTY_MIN 是在 2100 的上限下量的（上面的注释），放宽以后空合读数到 2560 多，这个门槛就不对了；没在新上限下量过，不替它推一个数
        return robot.out(ok=False, error="--grip-full 不能和 --grip-max 一起用：合到底的夹空门槛只在项目二原来的上限 2100 下量过")
    arm = robot.Arm()
    try:
        cur = arm.read()
        hold = [int(v) for v in arm.cmd[:5]]
        c = int(cur[5])
        while c < robot.GRIP_MAX:
            c = min(c + g["step"], int(robot.GRIP_MAX))
            arm.port.write_positions([*hold, c])
            time.sleep(g["period"])
        arm.cmd = [*hold, c]
        time.sleep(0.5)
        p = arm.read()
        st = robot.load_state()
        st["grip_cmd"] = int(c)
        if p[5] < FULL_EMPTY_MIN:
            st["phase"] = "grasp"        # 同 rtgrip
        robot.save_state(st)
        robot.out(ok=True, holding=bool(p[5] < FULL_EMPTY_MIN), judged=True, gripper=int(p[5]), command=int(c), mode="full",
                  squeeze=int(c - p[5]))
    finally:
        arm.close()


def rtgrip(robot, stop_file: Path | None = None) -> None:
    """合爪合到"刚好夹住"为止（没有示范的姿态用；本人 2026-12-06 定的"有限的、固定的力"）。
    stop_file（只有桥接发的带）：合的过程中每一步看一眼，在了就把夹爪停在当前读数、报 stopped。不给就和原来一模一样。

    指令每 60 ms 加 20 计数；读数落后指令超过 25 就停 0.15 秒再读一次，还落后这么多才算顶住（匀速合的时候读数本来就落后）。
    顶住后最终指令 = 读数 + 30（示范时本人合到落后 40，立着自动抓成功那次落后 30）。一路没顶住、合到项目二的"夹住"读数上限（HOLD_MAX）就是夹空，
    夹空时停在那里不张开，由调用方决定。手臂关节保持当前指令不动。
    """
    import time

    g = GRIP_GUARD
    arm = robot.Arm()
    try:
        cur = arm.read()
        hold = [int(v) for v in arm.cmd[:5]]
        c, r, contact = int(cur[5]), int(cur[5]), False
        if stop_file is not None:
            return _rtgrip_stoppable(robot, arm, stop_file, hold, c)
        while c < robot.GRIP_MAX and r < robot.HOLD_MAX:
            c = min(c + g["step"], int(robot.GRIP_MAX))
            arm.port.write_positions([*hold, c])
            time.sleep(g["period"])
            r = int(robot._quick_read(arm)[5])
            if c - r > g["lead"]:
                time.sleep(g["settle"])
                r = int(robot._quick_read(arm)[5])
                if c - r > g["lead"]:
                    contact = True
                    break
        final = min(r + g["squeeze"], int(robot.GRIP_MAX)) if contact else c
        arm.port.write_positions([*hold, final])
        arm.cmd = [*hold, final]
        time.sleep(0.4)
        p = arm.read()
        st = robot.load_state()
        st["grip_cmd"] = int(final)
        if contact and p[5] < robot.HOLD_MAX:
            st["phase"] = "grasp"        # 夹住了：就在这里搬（在悬停高度直接合爪时项目二的 phase 还是 hover，它的 carry 要 grasp）
        robot.save_state(st)
        robot.out(ok=True, holding=bool(contact and p[5] < robot.HOLD_MAX), judged=True, gripper=int(p[5]), command=int(final),
                  contact_reading=r if contact else None, squeeze=int(final - p[5]))
    finally:
        arm.close()


def _rtgrip_stoppable(robot, arm, stop_file: Path, hold: list[int], c: int) -> None:
    """桥接发的合爪：和 rtgrip 同一个合法，多两件事——每一步看停止文件；被打断（试验到点、叫起它的进程没了）时把夹爪停在当前读数、
    给出一个不带 fault 的结果再退出。B 组的合爪不走这里（不带停止文件），一行都没变。"""
    import time

    g = GRIP_GUARD
    r, contact, why = c, False, None
    try:
        while c < robot.GRIP_MAX and r < robot.HOLD_MAX:
            if stop_requested(stop_file):
                why = "stop_file"
                break
            c = min(c + g["step"], int(robot.GRIP_MAX))
            arm.port.write_positions([*hold, c])
            time.sleep(g["period"])
            r = int(robot._quick_read(arm)[5])
            if c - r > g["lead"]:
                time.sleep(g["settle"])
                r = int(robot._quick_read(arm)[5])
                if c - r > g["lead"]:
                    contact = True
                    break
    except KeyboardInterrupt:
        why = "interrupted"
    if why:
        # 夹爪不再合，停在当前读数。原来合爪不看停止文件，会接着合最多约 2.5 秒；被打断时启动器直接带着回溯退出、夹爪留在最后一步的指令上，
        # 桥接把它记成一次故障（第三、四轮审查复现过）
        arm.port.write_positions([*hold, r])
        arm.cmd = [*hold, r]
        st = robot.load_state()
        st["grip_cmd"] = int(r)
        robot.save_state(st)
        robot.out(ok=False, stopped=why, judged=False, gripper=int(r), command=int(r),
                  error=(f"合到一半看到停止文件（{stop_file}）" if why == "stop_file" else "合到一半被打断") + "，夹爪停在当前读数、保持力矩")
        if why == "interrupted":
            raise KeyboardInterrupt
        return
    final = min(r + g["squeeze"], int(robot.GRIP_MAX)) if contact else c
    arm.port.write_positions([*hold, final])
    arm.cmd = [*hold, final]
    time.sleep(0.4)
    p = arm.read()
    st = robot.load_state()
    st["grip_cmd"] = int(final)
    if contact and p[5] < robot.HOLD_MAX:
        st["phase"] = "grasp"
    robot.save_state(st)
    robot.out(ok=True, holding=bool(contact and p[5] < robot.HOLD_MAX), judged=True, gripper=int(p[5]), command=int(final),
              contact_reading=r if contact else None, squeeze=int(final - p[5]))


# 从停放位附近慢速走回停放位（rt capture park）。本人 2026-12-10 03:1x 问"就不能通过命令回到起始状态吗"、选了"写，500 计数以内"。
# 项目二的 recover / park 只认离停放位 100 计数（PARK_TOL）以内、或者离某个手教姿态 150（POSE_TOL）以内的姿态；
# 断电后手扳回来的姿态常常差一点、认不出，这时它们都不动（真机 12-10 03:09：[1211, 1834, 2267, 2762, 1839]，腕旋转差 314）。
# 这条命令只做一件事：五个关节都离停放位不超过 NEAR_PARK_TOL，就按关节直线慢速走到停放位；更远的照样拒绝，要人手扳。
NEAR_PARK_TOL = 500        # 计数（约 44°），本人 2026-12-10 定
NEAR_PARK_V = 100.0        # 计数/秒，按动得最多的关节（约 9°/秒，项目二的慢速 VSLOW 是 200）。Claude 定的：走 500 计数要 5 秒，人看得清、来得及断电
NEAR_PARK_MOVED_TOL = 30   # move 带着确认前读到的姿态：现在的读数和它差得比这多 = 确认之后机械臂被人动过，不走
# 夹爪读数比"张开"那头的软限位低、但低得不超过这么多：不拒绝，走的时候一起带回软限位，并且说出来。上电后夹爪读到过 1033
# （项目二 12-01 的记录；软限位下限 1190，低 157）：这时别的关节手扳得回来，夹爪上着力矩扳不动，拒绝就卡死了。
# 比这还低的照样拒绝（多半是坏读数，例如特征值 544）。Claude 定的：只有 1033 这一个实测数，留了约 90 计数的余量
NEAR_PARK_GRIP_BELOW = 250


def rtnearpark(robot, mode: str = "", expect: str = "") -> None:
    """plan：读一次关节，说清能不能走、每个关节要转多少、要几秒，不走。和 rtstate 一样，项目二的 Arm() 一打开就上力矩；
      开串口时如果有 600 秒内、离读数 30 计数以内的上一条指令，会保持那一条（install_hold），关节可能挪这么一点。
    move EXPECT：EXPECT 是确认前 plan 读到的 5 个关节（逗号分隔）；重新读一次，检查一遍，按关节直线慢速走到停放位，走完按读数报到没到。
    路线是关节直线，不先抬高：没有运动学模型，说不出哪边是"上"（项目二的 UP 只在手教点附近量过）。所以项目二认得的桌面附近的姿态
    （手教点、放置垫点的上方 / 夹取位，classify_pose 的 table）不归它管：那里 recover 会先按量过的"往上"抬起来再走（审查指出：
    放置垫的 5 个夹取位离停放位都不到 500，直线走过去会贴着垫子横着扫）。
    拒绝（都在动之前）：读数超出软限位（含夹爪；夹爪只比张开那头的限位低一点的不算，见 NEAR_PARK_GRIP_BELOW）、夹爪没张开、
    项目二认得是桌面附近、有关节离停放位超过 NEAR_PARK_TOL、move 时读数和确认时差超过 NEAR_PARK_MOVED_TOL。"""
    if mode not in ("plan", "move"):
        return robot.out(ok=False, error="rtnearpark 后面要跟 plan（读一次、说路线，不走）或 move（走）")
    seen = None
    if expect:
        try:
            seen = [int(v) for v in expect.split(",")]
        except ValueError:
            seen = []
        if len(seen) != 5:
            return robot.out(ok=False, error=f"确认时的读数要 5 个整数（底座、肩、肘、腕俯仰、腕旋转），收到的是 {expect!r}")
    if mode == "move" and seen is None:
        return robot.out(ok=False, error="move 要带上确认时读到的 5 个关节：先跑 plan，确认之后再走")
    park = [int(v) for v in robot.PARK[:5]]
    started = False
    arm = robot.Arm()
    try:
        p = [int(v) for v in arm.read()]
        diff = [park[j] - p[j] for j in range(5)]
        far = max(abs(d) for d in diff)
        info = dict(joints=p, park=park, diff=diff, deg=[round(d * 360 / 4096, 1) for d in diff], max_diff=far, tol=NEAR_PARK_TOL)
        grip_lo = int(robot.LIMITS[5, 0])
        grip_low = grip_lo - NEAR_PARK_GRIP_BELOW <= p[5] < grip_lo        # 夹爪比张开那头的软限位还开一点：一起带回限位
        grip_to = grip_lo if grip_low else p[5]
        if grip_low:
            info.update(gripper=p[5], gripper_to=grip_to,
                        gripper_note=f"夹爪读数 {p[5]} 比张开那头的软限位 {grip_lo} 低 {grip_lo - p[5]} 计数，走的时候一起带回 {grip_lo}"
                                     "（夹爪和手臂同时到；手臂不用动时夹爪约 0.4 秒走完，比手臂的限速快）")
        out_lim = [j for j in range(6) if not robot.LIMITS[j, 0] <= p[j] <= robot.LIMITS[j, 1] and not (j == 5 and grip_low)]
        if out_lim:
            names = ["底座", "肩", "肘", "腕俯仰", "腕旋转", "夹爪"]
            return robot.out(ok=False, would_move=False, **info, error="读数 " + "、".join(
                f"{names[j]} {p[j]}（软限位 {robot.LIMITS[j].tolist()}）" for j in out_lim) + " 在软限位外：不从限位外起步，先人工扳回来")
        if robot._gripper_closed(p):
            return robot.out(ok=False, would_move=False, **info, error=f"夹爪读数 {p[5]}，没张开（可能夹着东西）：先人工确认、处理")
        kind, dist, name = robot.classify_pose(p, robot.load_state())
        if kind in ("table", "high", "bin"):
            return robot.out(ok=False, would_move=False, **info, pose_kind=kind, nearest=name, distance=round(float(dist)),
                             error=f"读数离项目二认得的姿态\"{name}\"只差 {round(float(dist))} 计数（{kind}）：这种姿态用 "
                                   f"rt capture recover --allow-motion，它知道怎么先抬起来再回停放位；这条命令只管认不出的姿态")
        if far > NEAR_PARK_TOL:
            j = max(range(5), key=lambda i: abs(diff[i]))
            return robot.out(ok=False, would_move=False, **info,
                             error=f"关节 {j + 1} 离停放位差 {abs(diff[j])} 计数（约 {abs(diff[j]) * 360 / 4096:.0f}°），超过 {NEAR_PARK_TOL}：太远，不敢走，先人工扳近一些")
        if seen is not None:
            moved = max(abs(p[j] - seen[j]) for j in range(5))
            if moved > NEAR_PARK_MOVED_TOL:
                return robot.out(ok=False, would_move=False, **info, seen=seen,
                                 error=f"现在的读数和确认时差了 {moved} 计数（确认时 {seen}）：确认之后机械臂被动过，重新跑一遍")
        need = far > 3 or grip_low
        # 项目二的 Arm.move 只按前 5 个关节算时间（最少 0.4 秒），夹爪在同一段时间里一起到：手臂基本不用动时，夹爪那 100 多计数是 0.4 秒走完的
        secs = round(max(0.4, far / NEAR_PARK_V), 1) if need else 0.0
        if mode == "plan":
            return robot.out(ok=True, would_move=need, seconds=secs, speed=NEAR_PARK_V, **info)
        if need:
            started = True
            arm.move([*park, grip_to], NEAR_PARK_V)    # 夹爪保持当前读数（上面已经确认是张开的）；比软限位低一点的带回软限位
        p2 = [int(v) for v in arm.read()]
        left = max(abs(p2[j] - park[j]) for j in range(5))
        if robot.classify_pose(p2)[0] != "park":
            return robot.out(ok=False, moved=need, seconds=secs, before=p, joints=p2, park=park, park_distance=left,
                             error=f"走完了读数是 {p2}，离停放位还差 {left} 计数，不算到了（项目二认 park 要 {robot.PARK_TOL} 以内）")
        st = robot.load_state()
        st["phase"] = "park"
        st.pop("grip_cmd", None)
        robot.save_state(st)
        robot.out(ok=True, at="park", moved=need, seconds=secs, before=p, joints=p2, park=park, park_distance=left)
    except robot.MotionFault as e:
        robot.out(ok=False, moved="partly", error=f"{e}。已停下、保持力矩，没有做任何补救动作", fault=e.kind, **e.info)
    except (RuntimeError, KeyboardInterrupt) as e:
        # 读不到可信的位置（项目二 Arm.read 抛 RuntimeError），或者被 Ctrl-C 打断：说清动没动过，不留一个只有报错的结果
        why = "被打断" if isinstance(e, KeyboardInterrupt) else str(e)
        robot.out(ok=False, moved="unknown" if started else False, last_command=[int(v) for v in arm.cmd],
                  error=f"{why}。" + ("已经开始往停放位走，现在停在哪不知道：先 rt capture state 看" if started else "还没开始走"))
        if isinstance(e, KeyboardInterrupt):
            raise
    finally:
        arm.close()


# 桥接（A 组评测，docs/eval-plan.md 第 4 节）用的关节直线运动。和 rtnearpark 一样走关节直线、按读数报结果、出故障不补救；
# 不一样的是目标由调用方给，所以所有限制都在这里用代码拦，超了就拒绝，不夹到限位、不悄悄改目标。
JMOVE_V_HARD = 100.0       # 计数/秒，按动得最多的关节。本人 2026-12-10 定的上限；--jmove-speed 只许更慢
JMOVE_V_MIN = 10.0         # 再慢就走不完了（500 计数要 50 秒）
JMOVE_DELTA_HARD = 1000    # --jmove-max-delta 本身的上限（约 88°）：给的数比这还大多半是写错了。Claude 定的；实际用的数由本人定，写在 machine.yaml
NAMES6 = ["底座", "肩", "肘", "腕俯仰", "腕旋转", "夹爪"]


def rtjstate(robot, stop_file: Path | None) -> None:
    """桥接的 state：读一次关节，连同软限位、停放位一起报（数都是这个进程里生效的：machine.yaml 覆盖过的停放位和底座下限）。
    和 rtstate 一样，开串口会上力矩。不归类姿态：那是技能层的知识，不给裸 agent。"""
    arm = None
    try:
        arm = robot.Arm()
        p = [int(v) for v in arm.read()]
    except OSError as e:
        return robot.out(ok=False, fault="connection", error=f"串口断了（{e}）。要人处理")
    except RuntimeError as e:
        return robot.out(ok=False, fault=unreadable_kind(e), error=f"{e}。机械臂现在什么样不知道，要人处理")
    finally:
        if arm is not None:
            arm.close()
    lim = robot.LIMITS
    robot.out(ok=True, joints=p[:5], gripper=p[5], gripper_open=bool(p[5] < robot.GRIP_OPEN + 40),
              limits=[[int(lim[j, 0]), int(lim[j, 1])] for j in range(5)], gripper_limits=[int(lim[5, 0]), int(lim[5, 1])],
              park=[int(v) for v in robot.PARK[:5]], in_limits=all(lim[j, 0] <= p[j] <= lim[j, 1] for j in range(5)),
              stop_file=stop_requested(stop_file))


def stop_requested(stop_file: Path | None) -> bool:
    return stop_file is not None and stop_file.exists()


def unreadable_kind(e: Exception) -> str:
    """桥接命令里没被项目二归成运动故障的 RuntimeError（开串口时、动之前、到位以后读不到从臂）也要带 fault：
    试验运行器只认 fault 来决定这次试验要不要停下等人，A 组的说明也是让它看 fault。读不到的归 read，别的归 error。"""
    return getattr(e, "kind", None) or ("read" if "读不到" in str(e) else "error")


def paced_writes(port, period: float):
    """把 port.write_positions 换成"两次写之间至少隔 period 秒"的，返回还原用的函数。
    限速放在写这一步：项目二的 follow 只在读数可信的周期才叫 monitor，原来放在 monitor 里的等待在坏读的周期里不起作用
    （审查复现过：卡一下再连着几次坏读，几行指令 6 ms 一条地发出去）。停下、保持的那一次写也会被它拖最多一个周期。"""
    import time

    write, last = port.write_positions, [None]

    def paced(c):
        wait = pace_wait(last[0], time.perf_counter(), period)
        if wait > 0:
            time.sleep(wait)
        last[0] = time.perf_counter()
        return write(c)

    port.write_positions = paced

    def restore() -> None:
        port.write_positions = write

    return restore


def pace_wait(last: float | None, now: float, period: float) -> float:
    """rtjmove 的两行指令之间至少隔一个周期：还要等几秒。项目二的 follow 按"第 i 行该在 t0 + i/RATE 发"排时间，
    进程卡了一下（调度、串口写堵住）之后它一行接一行不等地追，那一小段会比限速快好几倍；这里在每行之后补上不够的那一点。"""
    return 0.0 if last is None else max(0.0, period - (now - last))


def jmove_rows(far: float, speed: float, rate: float) -> int:
    """走 far 计数、不超过 speed 计数/秒要几行（往上取整：往下取整会比限速快一点）。最少 0.4 秒。"""
    import math

    return max(int(round(0.4 * rate)), math.ceil(far / speed * rate - 1e-9))


def die_with_parent(parent_pid: int | None = None) -> bool:
    """发这条命令的进程（桥接）没了，这个进程就收到 SIGINT：项目二的 follow 接住它，停在当前读数。只有桥接发的命令带
    （--die-with-parent）：裸 agent 自己给命令套了超时、或者试验到点被杀的时候，机械臂不该接着把这一条走完。
    不带作业控制的 shell 里后台起的命令（脚本里 ./nxb … &）SIGINT 是被忽略的，这个设置一路传到这里，那样信号来了也白来（审查复现过），
    所以这里总是装上自己的处理：第一次 SIGINT 照常打断，之后的不理——桥接会把它收到的 SIGINT 转过来，试验到点时又是逐个进程发的，
    同一次停下可能来两次，第二次不能把"停在当前读数"那一下写打断。parent_pid 给了就在设好以后核对一遍：对不上说明桥接在这之前已经没了，
    返回 False，调用方拒绝。"""
    import ctypes
    import signal

    def once(_signum, _frame):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGINT, once)
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGINT), 0, 0, 0)       # 1 = PR_SET_PDEATHSIG
    except (OSError, AttributeError, ValueError):
        pass
    return parent_pid is None or os.getppid() == parent_pid


def rtjopen(robot, stop_file: Path | None = None) -> None:
    """桥接的张开：只有夹爪走到张开，手臂五个关节保持现在的指令，一个计数都不动。走的时候每个周期看一眼停止文件，在了就停在当前读数。
    不用项目二的 grip open：它用 Arm.move（目标先夹到软限位），手臂读数在软限位外时会把那个关节以最高 800 计数/秒拉到限位上
    （2026-12-10 审查在假硬件上复现：肩 2600 → 2080）。夹爪的速度照项目二（800 计数/秒），桥接的限速管的是手臂关节。"""
    import time

    import numpy as np

    arm = None
    try:
        arm = robot.Arm()
        arm.read()
        hold = [float(v) for v in arm.cmd[:5]]
        g0, g1 = float(arm.cmd[5]), float(robot.GRIP_OPEN)
        n = jmove_rows(abs(g1 - g0), 800.0, robot.traj.RATE)
        rows = np.array([[*hold, g0 + (g1 - g0) * k / n] for k in range(1, n + 1)], float)
        _, stopped_at = arm.follow(rows, monitor=lambda _i, _reading: stop_requested(stop_file), clip=False)
        time.sleep(0.4)
        p = [int(v) for v in arm.read()]
        if stopped_at is not None:
            # 记下夹爪现在的位置：不记的话状态里还是合爪时的指令，下一条开串口的命令（哪怕只是读状态）会把夹爪往回合（第四轮审查复现过）
            st = robot.load_state()
            st["grip_cmd"] = int(p[5])
            robot.save_state(st)
            return robot.out(ok=False, stopped="stop_file", row=int(stopped_at), gripper=p[5], joints=p[:5],
                             error=f"张到一半看到停止文件（{stop_file}），停在当前读数、保持力矩。由本人删掉它才能继续")
        st = robot.load_state()
        st.pop("grip_cmd", None)
        robot.save_state(st)
        robot.out(ok=True, gripper=p[5], joints=p[:5], gripper_open=bool(p[5] < robot.GRIP_OPEN + 40))
    except robot.MotionFault as e:
        robot.out(ok=False, error=f"{e}。已停下、保持力矩，没有做任何补救动作", fault=e.kind, **e.info)
    except OSError as e:
        robot.out(ok=False, fault="connection", error=f"串口断了（{e}）。夹爪张没张开不知道，要人处理")
    except RuntimeError as e:
        robot.out(ok=False, fault=unreadable_kind(e), error=f"{e}。夹爪张没张开不知道，要人处理")
    except KeyboardInterrupt:
        # 被打断（试验到点、叫起它的进程没了）：项目二的 follow 已经停在当前读数。给一个不带 fault 的结果，记下夹爪现在的位置
        if arm is not None:
            try:
                st = robot.load_state()
                st["grip_cmd"] = int(arm.cmd[5]) if getattr(arm, "last", None) is None else int(arm.last[5])
                robot.save_state(st)
            except Exception:       # noqa: BLE001
                pass
        robot.out(ok=False, stopped="interrupted", error="张到一半被打断，停在当前读数、保持力矩")
        raise
    finally:
        if arm is not None:
            arm.close()


def rtjmove(robot, mode: str, target: str, max_delta: int | None, speed: float, stop_file: Path | None, no_delta_limit: bool = False) -> None:
    """plan TARGET：读一次关节，说清能不能走、每个关节转多少、要几秒，不走（和 rtstate 一样，开串口会上力矩）。
    move TARGET：重新读一次、检查一遍，五个关节按关节直线走到 TARGET，夹爪保持现在的指令，走完按读数报。
    TARGET 是 5 个整数（底座、肩、肘、腕俯仰、腕旋转；拆装前编号），逗号分隔。
    拒绝（都在动之前）：每条命令的变化量上限既没给数、也没明说不设（no_delta_limit = 本人定了不设上限）；停止文件在；
    目标或现在的读数在软限位外；有关节要转的比上限多。
    走的时候每个周期看一眼停止文件，在了就停在当前读数。跟不上、读不到、没到位：项目二的保护照样管（MotionFault），停下、不补救。"""
    if mode not in ("plan", "move"):
        return robot.out(ok=False, error="rtjmove 后面要跟 plan（读一次、说路线，不走）或 move（走）")
    import time
    if max_delta is None and not no_delta_limit:
        return robot.out(ok=False, refused="no_delta_limit",
                         error="每条命令的关节变化量上限没定：要么给一个数（--jmove-max-delta），要么明说不设（--jmove-no-delta-limit）。这要本人定，没定不走")
    try:
        goal = [int(v) for v in target.split(",")]
    except ValueError:
        goal = []
    if len(goal) != 5:
        return robot.out(ok=False, refused="bad_target", error=f"目标要 5 个整数（底座、肩、肘、腕俯仰、腕旋转），收到的是 {target!r}")
    lim = robot.LIMITS
    out_goal = [j for j in range(5) if not lim[j, 0] <= goal[j] <= lim[j, 1]]
    if out_goal:
        return robot.out(ok=False, refused="target_out_of_limits", target=goal, limits=lim[:5].tolist(), error="目标 " + "、".join(
            f"{NAMES6[j]} {goal[j]}（软限位 {lim[j].tolist()}）" for j in out_goal) + " 在软限位外：拒绝，不夹到限位")
    if stop_requested(stop_file):
        return robot.out(ok=False, refused="stop_file", error=f"停止文件在（{stop_file}）：不走。由本人删掉它才能继续")
    started = False
    arm = None
    try:
        arm = robot.Arm()
        p = [int(v) for v in arm.read()]
        diff = [goal[j] - p[j] for j in range(5)]
        far = max(abs(d) for d in diff)
        info = dict(joints=p[:5], gripper=p[5], target=goal, diff=diff, max_diff=far, max_delta=max_delta, speed=speed)
        out_now = [j for j in range(5) if not lim[j, 0] <= p[j] <= lim[j, 1]]
        if out_now:
            return robot.out(ok=False, refused="reading_out_of_limits", would_move=False, **info, error="读数 " + "、".join(
                f"{NAMES6[j]} {p[j]}（软限位 {lim[j].tolist()}）" for j in out_now) + " 在软限位外：不从限位外起步，要人处理")
        if max_delta is not None and far > max_delta:
            j = max(range(5), key=lambda i: abs(diff[i]))
            return robot.out(ok=False, refused="delta_too_large", would_move=False, **info,
                             error=f"{NAMES6[j]}要转 {abs(diff[j])} 计数，超过每条命令的上限 {max_delta}：拒绝。分成几段走")
        need = far > 0
        secs = round(jmove_rows(far, speed, robot.traj.RATE) / robot.traj.RATE, 1) if need else 0.0
        if mode == "plan":
            return robot.out(ok=True, would_move=need, seconds=secs, **info)
        stopped_at = None
        if need:
            import numpy as np

            started = True
            start = np.array([*p[:5], arm.cmd[5]], float)          # 从读数出发；夹爪保持现在的指令（夹着东西时不松）
            end = np.array([*goal, arm.cmd[5]], float)
            n = jmove_rows(far, speed, robot.traj.RATE)
            rows = start + (end - start) * (np.arange(1, n + 1)[:, None] / n)

            def monitor(_i, _reading) -> bool:
                return stop_requested(stop_file)

            restore = paced_writes(arm.port, 1.0 / robot.traj.RATE)      # 限速在写这一步，坏读的周期也管得到
            try:
                _, stopped_at = arm.follow(rows, monitor=monitor, clip=False)
            finally:
                restore()
            time.sleep(0.2)
        p2 = [int(v) for v in arm.read()]
        miss = [p2[j] - goal[j] for j in range(5)]
        if stopped_at is not None:
            return robot.out(ok=False, moved="partly", stopped="stop_file", row=int(stopped_at), before=p[:5], joints=p2[:5], gripper=p2[5], target=goal,
                             error=f"走到一半看到停止文件（{stop_file}），停在当前读数、保持力矩。由本人删掉它才能继续")
        robot.out(ok=True, moved=need, seconds=secs, before=p[:5], joints=p2[:5], gripper=p2[5], target=goal, miss=miss,
                  max_lag=int(getattr(arm, "max_lag", 0)))
    except robot.MotionFault as e:
        robot.out(ok=False, moved="partly", error=f"{e}。已停下、保持力矩，没有做任何补救动作", fault=e.kind, **e.info)
    except OSError as e:
        # 串口没了（USB 掉线、控制板掉电）：项目一的驱动抛 ConnectionLost（OSError）。照样留一个带 fault 的结果，试验才会停下等人
        robot.out(ok=False, moved="unknown" if started else False, fault="connection", last_command=None if arm is None else [int(v) for v in arm.cmd],
                  error=f"串口断了（{e}）。" + ("已经开始走，现在停在哪不知道，要人处理" if started else "还没开始走"))
    except (RuntimeError, KeyboardInterrupt) as e:
        cut = isinstance(e, KeyboardInterrupt)
        # 读不到从臂（开串口时、动之前、到位以后）：带 fault，试验才会停下等人。被打断（发命令的进程没了、Ctrl-C）不是故障，不带
        robot.out(ok=False, moved="unknown" if started else False, last_command=None if arm is None else [int(v) for v in arm.cmd],
                  **({"stopped": "interrupted"} if cut else {"fault": unreadable_kind(e)}),
                  error=("被打断" if cut else str(e)) + "。" + ("已经开始走，现在停在哪不知道：要人处理" if started else "还没开始走"))
        if cut:
            raise
    finally:
        if arm is not None:
            arm.close()


_PORT_LOCK = []            # 锁文件的句柄要活到进程结束（一条命令一个进程）


def take_port_lock(path: Path, refuse) -> None:
    """从臂串口的独占锁：一条命令从头到尾占着，别的命令这时来就拒绝（Linux 上同一个串口可以被两个进程同时打开，谁也不报错，
    两边的指令会搅在一起）。评测时 B 组的启动器和 A 组的桥接共用这一把。进程退出（包括被杀）锁自己就放了，不会留下死锁。"""
    import fcntl

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        f = open(path, "a+")
    except OSError as e:
        refuse(f"串口锁文件 {path} 打不开（{e}）：不敢在没有锁的情况下动")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.seek(0)
        refuse(f"从臂串口正被另一条命令占着（{f.read().strip() or '不知道是谁'}）：等它结束再发", "port_busy")
    f.seek(0)
    f.truncate()
    f.write(f"pid {os.getpid()}，命令 {' '.join(sys.argv[-3:])}")
    f.flush()
    _PORT_LOCK.append(f)


def lead_probe(robot, pose_file: Path) -> None:
    """测试用（只在假模式）：夹爪指令给到合爪上限，看实际写下去的是多少。"""
    arm = robot.Arm()
    try:
        p = arm.read()
        arm.port.write_positions([*p[:5], int(robot.GRIP_MAX)])
        print(json.dumps(dict(ok=True, read=int(p[5]), asked=int(robot.GRIP_MAX), written=json.loads(pose_file.read_text())[5])))
    finally:
        arm.close()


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
    ap.add_argument("--fake-front-after", help="假模式：carry 放下过之后支架相机读这张图")
    ap.add_argument("--fake-wrist-after-grip", help="假模式：grip close 合过爪之后手腕相机读这张图")
    ap.add_argument("--fake-wrist-shift", help="假模式：手腕相机画面平移 E0 + J·offset：J00,J01,J10,J11,E0X,E0Y[,KX,KY]")
    ap.add_argument("--hold-file", help="开串口时保持上一条指令：记录文件（所有命令共用一个；不给 = --out 里的 arm_hold.json）")
    ap.add_argument("--no-hold", action="store_true", help="照项目二的做法：开串口时把目标设成当前读数")
    ap.add_argument("--fake-wrist-bump", help="假模式：第 N 次拍手腕之后画面再平移 DX,DY（瓶子被碰动了）：N,DX,DY")
    ap.add_argument("--fake-servo", help="假模式：舵机死区和每次开串口的下沉量 U1:D1,…,U5:D5@S1,…,S5（不给 = 读数就是指令）")
    ap.add_argument("--wrist-rel", type=int, help="起点区目标的手腕旋转固定成 底座 + 这个数（计数；物体库 align.wrist_rel）")
    ap.add_argument("--shift-step-max", type=float, default=SHIFT_STEP_HARD, help="rtshift 一次最多挪几个基准像素（不超过硬上限）")
    ap.add_argument("--shift-total-max", type=float, default=SHIFT_TOTAL_HARD, help="rtshift 累计最多挪几个基准像素（不超过硬上限）")
    ap.add_argument("--shoulder-flipped", choices=["true", "false", "null"], default="null")
    ap.add_argument("--grip-cap", help="none = 合到顶住为止再多压一点（固定力道）；整数 = 合到这个指令就停（软的物体）；不给 = 用项目二现在的设置")
    ap.add_argument("--fake-grip-stop", type=int)
    ap.add_argument("--fake-shoulder-floor", help="假桌面：FLOOR 或 FLOOR@BASE（只在底座 BASE 附近顶住肩关节）")
    ap.add_argument("--grip-lead", type=int, help="只用于 teleop：从臂夹爪指令最多比读数多这么多计数（硬物体录示范时限力）")
    ap.add_argument("--grasp-k", type=float, help="抓取位比项目二手教的那一层高几个 UP（来自这个物体的示范）")
    ap.add_argument("--place-k", type=float, help="放到垫子上时，松手高度比药盒夹取位高几个 UP（来自示范）")
    ap.add_argument("--place-k-hover", action="store_true",
                    help="carry：松手高度 = 这次起点区目标的悬停位比抓取位高几个 UP（物体是在悬停高度夹住的，松手时离垫子和夹的时候离桌面一样高）")
    ap.add_argument("--touch-step", type=float, default=0.04, help="rttouch 每步往下多少个 UP（0.04 约 2 mm，按项目二\"1 个 UP 约 5 cm\"估）")
    ap.add_argument("--touch-max", type=float, default=0.6, help="rttouch 最多往下多少个 UP")
    ap.add_argument("--touch-push-stop", type=int, default=30, help="rttouch：读数比指令高出这么多计数就当顶住桌面、退回一步（没有实测依据的初值）")
    ap.add_argument("--hover-high", action="store_true", help="悬停抬到项目二的平移高度（立着的高物体）；放置垫上方也一样")
    ap.add_argument("--hover-extra", type=float, default=0.0,
                    help="和 --hover-high 一起用：起点区的悬停位在平移高度上再抬这么多 UP，到了正上方再一次竖直下到夹取高度")
    ap.add_argument("--grasp-res", help="抓取位在高度差量之外再加的关节差量：底座,肩,肘,腕俯仰（计数，来自示范）")
    ap.add_argument("--grip-full", action="store_true", help="rtgrip：软物体，一路合到合爪上限，不在顶住时停")
    ap.add_argument("--guard-stay", action="store_true", help="rtguard：碰到后停在刚碰到的地方（接着合爪），不回抓取位")
    ap.add_argument("--guard-speed", type=float, default=0.0, help="rtguard：连续往下的速度（计数/秒，按动得最多的关节）；0 = 一步一停")
    ap.add_argument("--guard-lift", type=float, default=0.04, help="rtguard --guard-stay：碰到后再抬起多少个 UP 才停（免得指尖贴着桌面合爪）")
    ap.add_argument("--park", help="覆盖项目二的停靠姿态 PARK：底座,肩,肘,腕俯仰,腕旋转（计数；machine.yaml 的 p2.park.joints，本人给的数）")
    ap.add_argument("--base-min", type=int, help="把底座软限位的下限放宽到这个数（machine.yaml 的 p2.park.base_min，本人定的）；只许放宽，不许收紧")
    ap.add_argument("--grip-max", help="把夹爪的合爪上限（项目二的 LIMITS 夹爪上限、GRIP_MAX，HOLD_MAX 跟着平移）放宽到这个指令（物体库 grip_max，窄物体用）；只许放宽")
    ap.add_argument("--grip-max-ceiling", help="--grip-max 最多到这里（machine.yaml 的 p2.grip_max_ceiling，本人 2026-12-13 定）；null = 没定，拒绝放宽")
    ap.add_argument("--jmove-max-delta", type=int, help="rtjmove：每条命令每个关节最多转多少计数（本人定的数，machine.yaml 的 bridge.max_delta_counts）")
    ap.add_argument("--jmove-no-delta-limit", action="store_true",
                    help="rtjmove：每条命令的变化量不设上限（本人 2026-12-10 定；machine.yaml 的 bridge.max_delta_counts: unlimited）。和 --jmove-max-delta 只能给一个")
    ap.add_argument("--jmove-speed", type=float, default=JMOVE_V_HARD, help=f"rtjmove：速度（计数/秒，按动得最多的关节），不超过 {JMOVE_V_HARD}")
    ap.add_argument("--stop-file", help="这个文件在就不走（rtjmove、桥接发的合爪张爪、读状态）；rtjmove、rtjopen、rtgrip 做到一半出现就停在当前读数")
    ap.add_argument("--port-lock", help="从臂串口的独占锁文件：给了就先占锁，占不到就拒绝")
    ap.add_argument("--die-with-parent", action="store_true", help="发命令的进程没了就停在当前读数（桥接发的命令带）")
    ap.add_argument("--parent-pid", type=int, help="和 --die-with-parent 一起：发命令的进程号。设好以后父进程已经不是它了就拒绝")
    ap.add_argument("words", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    words = a.words[1:] if a.words[:1] == ["--"] else a.words
    root, out = Path(a.p2_root).expanduser().resolve(), Path(a.out).resolve()

    def refuse(msg: str, code: str | None = None) -> None:
        print(json.dumps(dict(ok=False, error=msg, refused_by="rt_launcher", **({"refused": code} if code else {})), ensure_ascii=False))
        raise SystemExit(3)

    if not words:
        refuse("没有给命令")
    if a.grip_lead is not None and (words[0] not in ("teleop", "rtleadprobe") or a.grip_lead <= 0):
        refuse("--grip-lead 只能用于 teleop：自动合爪靠\"指令比读数多 80\"判断顶住，限了就判断不出来")
    k_hi = K_RANGE[1] + (HIGH_EXTRA if a.hover_high else 0.0)
    for name, k in (("--grasp-k", a.grasp_k), ("--place-k", a.place_k)):
        if k is not None and not K_RANGE[0] <= k <= k_hi:
            refuse(f"{name} {k} 不在允许的范围 [{K_RANGE[0]}, {k_hi}] 里（单位 UP）")
    if a.place_k_hover and a.place_k is not None:
        refuse("--place-k 和 --place-k-hover 只能给一个")
    if a.hover_extra and not a.hover_high:
        refuse("--hover-extra 只能和 --hover-high 一起用")
    if not 0.0 <= a.hover_extra <= HOVER_EXTRA_MAX:
        refuse(f"--hover-extra {a.hover_extra} 不在允许的范围 [0, {HOVER_EXTRA_MAX}] 里（单位 UP）")
    if a.wrist_rel is not None and not -2048 <= a.wrist_rel <= 2048:
        refuse("--wrist-rel 要在 ±2048 计数（±180°）以内")
    if not (0 < a.shift_step_max and 0 < a.shift_total_max):
        refuse("--shift-step-max、--shift-total-max 要是正数")
    res = None
    if a.grasp_res:
        res = [int(v) for v in a.grasp_res.split(",")]
        if len(res) != 4 or max(abs(v) for v in res) > RES_MAX:
            refuse(f"--grasp-res 要 4 个数（底座、肩、肘、腕俯仰），每个不超过 ±{RES_MAX} 计数")
    if words[0] == "rtleadprobe" and not a.fake:
        refuse("rtleadprobe 只在假模式下用")
    if not JMOVE_V_MIN <= a.jmove_speed <= JMOVE_V_HARD:
        refuse(f"--jmove-speed {a.jmove_speed} 不在 [{JMOVE_V_MIN}, {JMOVE_V_HARD}] 计数/秒里（上限是本人 2026-12-10 定的）")
    if a.jmove_max_delta is not None and not 0 < a.jmove_max_delta <= JMOVE_DELTA_HARD:
        refuse(f"--jmove-max-delta {a.jmove_max_delta} 不在 (0, {JMOVE_DELTA_HARD}] 计数里")
    if a.jmove_max_delta is not None and a.jmove_no_delta_limit:
        refuse("--jmove-max-delta 和 --jmove-no-delta-limit 只能给一个")
    stop_file = Path(a.stop_file).resolve() if a.stop_file else None
    if stop_file is not None and stop_file.exists() and words[0] in ("grip", "rtgrip", "rtjopen", "rtjstate"):
        # 连读状态也不行：开串口会上力矩，还可能把上一条指令重发一遍（install_hold，最多挪 30 计数），停止文件在的时候本人可能正扶着机械臂
        refuse(f"停止文件在（{stop_file}）：不动、不开串口。由本人删掉它才能继续", "stop_file")
    if a.die_with_parent and not die_with_parent(a.parent_pid):
        refuse("发这条命令的进程已经不在了：不走", "parent_gone")
    if out == root or str(out).startswith(str(root) + os.sep):
        refuse("--out 不能在项目二目录里")
    camera_only = words[0] in ("rtsnap", "rtsay", "rtdemofit", "rtaim", "rtcamwatch", "rtlookpad")     # 只拍照 / 只说话：不开串口，所以不需要肩关节那一项确认；硬件开关照样要
    if not a.fake and a.shoulder_flipped == "null" and not camera_only:
        refuse("machine.yaml 里 p2.follower_shoulder_flipped 还没确认（肩关节舵机现在是不是装反的）")
    if not a.fake and os.environ.get("RT_ALLOW_HARDWARE") != "1":
        refuse("真机模式需要本人设 RT_ALLOW_HARDWARE=1")

    if a.port_lock and not camera_only:
        take_port_lock(Path(a.port_lock), refuse)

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
    sys.argv = [str(root / "agent" / "robot.py"), *[w for w in words if not words[0].startswith("rt")]]
    import robot
    import vision

    # 停靠姿态覆盖：原地改项目二模块里的 PARK 和 LIMITS（只在这个进程里；项目二的文件不动）。
    # 所有经过 park 的路线（carry 松手后、start、park、recover）和"是不是在 park"的判断都跟着变。超出限位是拒绝，不是悄悄夹到限位。
    if a.base_min is not None:
        if a.base_min > int(robot.LIMITS[0, 0]):
            refuse(f"--base-min {a.base_min} 比项目二现在的底座下限 {int(robot.LIMITS[0, 0])} 还高：这里只放宽，不收紧")
        robot.LIMITS[0, 0] = a.base_min
    # 夹爪上限放宽（2026-12-13，本人选的"把夹爪上限从 2100 往上放"，上限 2573）：眼药水瓶、筷子在 2100 合到底还留约 2 cm 的缝。
    # 三处一起改：LIMITS 的夹爪上限（Arm.move / follow / 遥操作都按它截，不改的话抬起、搬运时会把合爪指令截回 2100、松手）、
    # 合爪最多到的 GRIP_MAX、"读数到这以上算夹空"的 HOLD_MAX（和 GRIP_MAX 保持项目二原来的差 20）。只在这个进程里，项目二的文件不动
    if a.grip_max is not None:
        try:
            gmax = int(a.grip_max)
        except ValueError:
            refuse(f"--grip-max 要整数，现在是 {a.grip_max!r}")
        if a.grip_max_ceiling in (None, "null"):
            refuse("--grip-max 要和 --grip-max-ceiling 一起给（machine.yaml 的 p2.grip_max_ceiling，本人定的数）；没定就不放宽")
        try:
            ceiling = int(a.grip_max_ceiling)
        except ValueError:
            refuse(f"--grip-max-ceiling 要整数，现在是 {a.grip_max_ceiling!r}")
        cur = int(robot.LIMITS[5, 1])
        if gmax < cur or gmax < int(robot.GRIP_MAX):
            refuse(f"--grip-max {gmax} 比项目二现在的夹爪上限 {cur} 还低：这里只放宽，不收紧")
        if gmax > ceiling:
            refuse(f"--grip-max {gmax} 超过上限 {ceiling}（machine.yaml 的 p2.grip_max_ceiling，本人定的）")
        # HOLD_MAX 跟着平移是 Claude 定的（保持项目二原来的差 20），没有本人确认、也没有在新上限下单独量过：
        # 空合到 2573 读数 2565–2567（runs/n02_chopstick_20261213/empty06、empty07），离 2553 只有 12–14（原来 2100 时 16–29）。
        # 眼药水瓶按示范指令合爪（width），不用它判夹没夹住；限力合爪（rtgrip）和项目二自己的 holding() 用它
        robot.HOLD_MAX = int(robot.HOLD_MAX) + gmax - int(robot.GRIP_MAX)
        robot.GRIP_MAX = gmax
        robot.LIMITS[5, 1] = gmax
        robot._RT_GRIP_WIDENED = gmax > cur
    if a.park:
        try:
            park = [int(v) for v in a.park.split(",")]
        except ValueError:
            park = []
        if len(park) != 5:
            refuse("--park 要 5 个整数（底座、肩、肘、腕俯仰、腕旋转）")
        bad = [i + 1 for i, v in enumerate(park) if not robot.LIMITS[i, 0] <= v <= robot.LIMITS[i, 1]]
        if bad:
            refuse(f"--park {park} 的关节 {bad} 超出软限位 {robot.LIMITS[:5].tolist()}；要用这个姿态得本人先定放宽的限位（--base-min）")
        robot.PARK[:5] = park

    if camera_only and not a.fake:
        def no_serial(*_a, **_k):
            raise RuntimeError("rt：只拍照的命令不允许打开串口")

        robot.NexArmPort = no_serial
        try:
            import serial

            serial.Serial = no_serial
        except ImportError:
            pass
    elif not a.fake:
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
        install_fakes(robot, out, a.fake_front, a.fake_wrist, a.fake_grip_stop, a.fake_shoulder_floor, a.fake_front_after,
                      a.fake_wrist_after_grip, a.fake_wrist_shift, a.fake_servo, a.fake_wrist_bump)
    if not a.no_hold and not camera_only:
        install_hold(robot, Path(a.hold_file) if a.hold_file else out / "arm_hold.json", out / "arm_hold.jsonl", words[0])
    if a.grip_lead is not None:
        install_grip_lead(robot, a.grip_lead)
    if a.grip_max is not None:
        install_grip_ceiling(robot, int(robot.GRIP_MAX))
    if a.place_k_hover and words[0] == "carry":
        install_place_at_hover(robot, refuse)
    install_height_offsets(robot, a.grasp_k, a.place_k, res, a.hover_high, a.wrist_rel, a.hover_extra)
    if words[0].startswith("rt"):
        robot._CMD[:] = words
    if words[0] == "rtstate":
        return rtstate(robot)
    if words[0] == "rtsnap":
        return rtsnap(robot, vision, *words[1:3])
    if words[0] == "rtdemofit":
        return rtdemofit(robot, words[1])
    if words[0] == "rtcamwatch":
        return rtcamwatch(robot, vision, words[1])
    if words[0] == "rtsay":
        robot.say(" ".join(words[1:]))          # 项目二的语音：朗读完才返回，同时弹桌面通知
        return print(json.dumps(dict(ok=True, said=" ".join(words[1:])), ensure_ascii=False))
    if words[0] == "rttouch":
        return rttouch(robot, words[1], a.touch_step, a.touch_max, a.touch_push_stop)
    if words[0] == "rtguard":
        return rtguard(robot, words[1], a.touch_step, a.touch_max, a.touch_push_stop, a.guard_stay, a.guard_lift, a.guard_speed)
    if words[0] == "rtgrip":
        return rtgrip_full(robot) if a.grip_full else rtgrip(robot, stop_file)
    if words[0] == "rtaim":
        return rtaim(robot, *words[1:5], wrist_rel=a.wrist_rel)
    if words[0] == "rtshift":
        return rtshift(robot, *words[1:3], a.shift_step_max, a.shift_total_max)
    if words[0] == "rtleadprobe":
        return lead_probe(robot, out / "fake_pose.json")
    if words[0] == "rtlookpad":
        return rtlookpad(robot, vision, *words[1:2])
    if words[0] == "rtlocate":
        return rtlocate(robot, vision, *words[1:9])
    if words[0] == "rtnearpark":
        return rtnearpark(robot, *words[1:3])
    if words[0] == "rtjstate":
        return rtjstate(robot, stop_file)
    if words[0] == "rtjopen":
        return rtjopen(robot, stop_file)
    if words[0] == "rtjmove":
        return rtjmove(robot, *(words[1:3] + ["", ""])[:2], a.jmove_max_delta, a.jmove_speed, stop_file, a.jmove_no_delta_limit)
    robot.main()
    if a.fake and words[0] == "carry" and robot.load_state().get("phase") in ("park", "start", "lookpose"):
        (out / FAKE_RELEASED).write_text("1")
    if a.fake and words[:2] == ["grip", "close"]:
        (out / FAKE_GRIPPED).write_text("1")


if __name__ == "__main__":
    main()
