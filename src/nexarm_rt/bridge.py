"""桥接：A 组（裸 agent）评测时驱动机械臂的唯一入口（docs/eval-plan.md 第 4 节，CLAUDE.md"真机操作"里 A 组那一条）。

    python -m nexarm_rt.bridge state                    读关节、夹爪、软限位、停放位
    python -m nexarm_rt.bridge move J1 J2 J3 J4 J5      五个关节按关节直线走到这组目标（拆装前编号的计数）；--dry-run 只说路线
    python -m nexarm_rt.bridge park                     走到停放位（同样受每条命令的变化量上限管，太远就分几段走）
    python -m nexarm_rt.bridge grip open|close          张开 / 限力合爪（合到顶住就停，报读数）
    python -m nexarm_rt.bridge photo stand|wrist FILE   拍一张照片，存到当前目录下面

只给关节级的命令和照片：没有定位、没有手教表换算、没有抓取策略、没有验证——那些是这个仓库的技能层，A 组不用。

安全全部在这里和启动器（backends/p2_launch.py 的 rtjmove）里用代码拦，超了就拒绝，不悄悄改：
  - 关节软限位：目标或现在的读数在限位外，拒绝；
  - 速度：不超过 machine.yaml 的 bridge.speed_counts_per_s（启动器里另有硬上限 100 计数/秒，本人 2026-12-10 定）；
  - 每条命令的关节变化量：bridge.max_delta_counts 是一个数就不许超过它；本人 2026-12-10 定的是不设上限（unlimited）。
    写成 null（没定）时，真机上所有会动的命令都拒绝；
  - 跟不上、读不到、没到位：项目二的保护停下、不补救，结果里带 fault；串口断了、开串口的命令没给出结果或者超时被杀也带 fault
    （机械臂什么样不知道，试验运行器看到 fault 就把这次试验停下等人）；
  - 串口独占锁：和这个仓库别的真机命令共用一把，别人在用就拒绝；
  - 停止文件 runs/bridge/STOP：在就不动、也不开串口（读状态也拒绝，只许拍照），走到一半出现就停在当前读数。只有本人删它，这里没有删它的命令；
  - 发命令的进程没了（agent 自己套的超时、试验到点被杀）：正在走的那一条停在当前读数。两道：叫起桥接的进程没了桥接收到 SIGINT，
    桥接没了启动器收到 SIGINT（都是 PR_SET_PDEATHSIG；按线程算，在一个马上结束的线程里起 ./nxb 会被提前停掉）；
  - 评测时段：真机上要本人先在自己的终端里 `rt bridge open --minutes N` 开一个时段，过了时间就拒绝。

每条命令（包括被拒绝的）记一行到 runs/bridge/commands.jsonl。不 import 技能层、执行器、验证器。

这些拦的是"通过这个入口发的命令"。裸 agent 能跑任意程序，故意绕过这个入口（直接调启动器、项目二、串口）这里拦不住：
那靠 A 组目录的权限配置、事后查会话记录和本人在场，见 CLAUDE.md"真机操作"里 A 组那一条。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from . import config

SPEED_HARD = 100.0                      # 和启动器的 JMOVE_V_HARD 一样；machine.yaml 只许写得更小
SPEED_MIN = 10.0                        # 和启动器的 JMOVE_V_MIN 一样
DELTA_HARD = 1000                       # 和启动器的 JMOVE_DELTA_HARD 一样（这三个数 tests/test_bridge.py 对着启动器查）
FAKE_MAX_DELTA_ENV = "RT_BRIDGE_FAKE_MAX_DELTA"     # 只在假硬件上认（测试用）；真机只认 machine.yaml 里本人定的数
PHOTO_SUFFIXES = (".jpg", ".jpeg", ".png")
CAMERAS = {"stand": "front", "wrist": "wrist"}


def bridge_dir() -> Path:
    return config.runs_dir() / "bridge"


def stop_file() -> Path:
    return bridge_dir() / "STOP"


def session_file() -> Path:
    return bridge_dir() / "session.json"


# ---------- 评测时段（本人开、本人关）----------

def session_state(now: float | None = None) -> dict:
    now = time.time() if now is None else now
    try:
        s = json.loads(session_file().read_text())
        until = float(s["until"])
    except (OSError, ValueError, KeyError, TypeError):
        return dict(open=False, why="no_session")
    if now >= until:
        return dict(open=False, why="expired", until=s.get("until_text"), note=s.get("note"))
    return dict(open=True, left_s=round(until - now), until=s.get("until_text"), note=s.get("note"), id=s.get("id"))


def open_session(minutes: float, note: str = "") -> dict:
    if not 1 <= minutes <= 240:
        raise SystemExit(f"--minutes {minutes} 不在 1–240 之间")
    bridge_dir().mkdir(parents=True, exist_ok=True)
    now = time.time()
    s = dict(id=f"s_{datetime.now():%Y%m%d_%H%M%S}", opened=datetime.now().isoformat(timespec="seconds"), minutes=minutes, until=now + minutes * 60,
             until_text=datetime.fromtimestamp(now + minutes * 60).isoformat(timespec="seconds"), note=note)
    session_file().write_text(json.dumps(s, ensure_ascii=False, indent=1))
    _log(dict(event="session_open", **{k: s[k] for k in ("id", "minutes", "until_text", "note")}))
    return s


def close_session() -> dict:
    st = session_state()
    session_file().unlink(missing_ok=True)
    _log(dict(event="session_close", was=st))
    return dict(closed=True, was=st)


# ---------- 设置和日志 ----------

def limits(real: bool) -> dict:
    """速度上限和每条命令的变化量上限。真机只认 machine.yaml。
    变化量：一个数 → max_delta 是那个数；unlimited（本人定了不设上限）→ max_delta 是 None、unlimited 是 True；
    null（没定）→ max_delta 是 None、unlimited 是 False，会动的命令拒绝。"""
    b = config.machine().get("bridge") or {}
    speed = b.get("speed_counts_per_s")
    if speed is None:
        speed = SPEED_HARD
    # 这里放行、启动器却每一条都拒绝的写法（比启动器的范围宽），和读成另一个数的写法（true 读成 1、1.9 读成 1），都在这里就说清楚：
    # 不然 rt bridge open 开得了时段，A 组一动就全被拒绝
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not SPEED_MIN <= speed <= SPEED_HARD:
        raise SystemExit(f"machine.yaml 的 bridge.speed_counts_per_s = {speed!r} 要是 [{SPEED_MIN:g}, {SPEED_HARD:g}] 里的数：上限是本人定的，这里只许更小")
    delta = b.get("max_delta_counts")
    if not real and os.environ.get(FAKE_MAX_DELTA_ENV):                 # 假硬件上的测试：一个数、unlimited、或者 null（当成没定）
        delta = os.environ[FAKE_MAX_DELTA_ENV]
        delta = None if delta == "null" else int(delta) if delta.strip().lstrip("-").isdigit() else delta
    unlimited = isinstance(delta, str) and delta.strip().lower() == "unlimited"
    if not unlimited and delta is not None:
        if isinstance(delta, bool) or not isinstance(delta, int):
            raise SystemExit(f"machine.yaml 的 bridge.max_delta_counts = {delta!r} 看不懂：写一个正整数、unlimited（不设上限）或 null（没定）")
        if not 0 < delta <= DELTA_HARD:
            raise SystemExit(f"machine.yaml 的 bridge.max_delta_counts = {delta} 要在 (0, {DELTA_HARD}] 里；不想设上限就写 unlimited")
    return dict(speed=float(speed), max_delta=None if unlimited or delta is None else delta, unlimited=unlimited)


def _log(row: dict) -> None:
    try:
        bridge_dir().mkdir(parents=True, exist_ok=True)
        with (bridge_dir() / "commands.jsonl").open("a") as f:
            f.write(json.dumps(dict(t=round(time.time(), 3), **row), ensure_ascii=False) + "\n")
    except OSError:
        pass


def refusal(code: str, error: str, **kw) -> dict:
    return dict(ok=False, refused=code, error=error, **kw)


def gate(real: bool, motion: bool, lim: dict, now: float | None = None, serial: bool | None = None) -> dict | None:
    """这条命令能不能发。返回拒绝的结果，或者 None。读状态、拍照也要在时段里。
    serial：这条命令开不开从臂串口（不给 = 和 motion 一样）。停止文件在的时候开串口的都拒绝，读状态也是：开串口会上力矩，
    还可能把上一条指令重发一遍（最多挪 30 计数），那时本人可能正扶着机械臂。只拍照的不拦。"""
    if real:
        st = session_state(now)
        if not st["open"]:
            return refusal("no_session", "现在不在评测时段里（没开，或者过了时间）：要本人在自己的终端里 rt bridge open --minutes N", session=st)
    if (motion or (motion if serial is None else serial)) and stop_file().exists():
        return refusal("stop_file", "停止文件在：不动、不开串口。由本人撤掉它才能继续")
    if motion and lim["max_delta"] is None and not lim.get("unlimited"):
        return refusal("no_delta_limit", "每条命令的关节变化量上限还没定（machine.yaml 的 bridge.max_delta_counts 是 null）：这个数要本人定，没定不动")
    return None


# ---------- 命令 ----------

def die_with_parent() -> None:
    """叫起这条命令的进程（脚本、agent 的 shell、timeout）没了，桥接就收到 SIGINT，跟着把正在跑的启动器停掉。
    启动器那边另有一道（--die-with-parent）管"桥接没了"；这一道管再往上一层：试验到点、脚本被杀以后，它叫起来的命令不该接着走完。
    后台起的命令（脚本里 ./nxb … &）在不带作业控制的 shell 里 SIGINT 是被忽略的，所以先恢复成默认处理。"""
    import ctypes
    import signal

    try:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGINT), 0, 0, 0)       # 1 = PR_SET_PDEATHSIG
    except (OSError, AttributeError, ValueError):
        pass


class Bridge:
    def __init__(self, backend_name: str | None = None) -> None:
        from .backends import get_backend
        from . import library

        self.name = backend_name or config.backend_name()
        if self.name not in ("p2", "p2fake"):
            raise SystemExit(f"桥接只接真机（p2）和假硬件（p2fake），现在的后端是 {self.name}")
        self.real = config.is_real(self.name)
        if self.real and os.environ.get("RT_RUNS_DIR"):
            # 评测时段、停止文件、串口锁都在 runs/ 里：真机上只认仓库自己的那个，环境变量把它挪走了本人放的停止文件就看不到了
            raise SystemExit("真机上桥接不认 RT_RUNS_DIR（评测时段、停止文件、串口锁要和本人那一侧是同一个目录）：去掉这个环境变量")
        self.lim = limits(self.real)
        self.be = get_backend(self.name, bridge_dir(), library.scene("desk_v1"))       # 真机没设 RT_ALLOW_HARDWARE 在这里就拒绝
        self.flags_stop = ("--stop-file", str(stop_file()), "--die-with-parent", "--parent-pid", os.getpid())

    def _run(self, name: str, motion: bool, words: tuple, flags: tuple = (), serial: bool = True) -> dict:
        no = gate(self.real, motion, self.lim, serial=serial)
        res = no if no else self.be._cmd(*words, flags=(*self.flags_stop, *flags))
        if serial and not res.get("fault") and (res.get("_no_result") or res.get("_timeout")):
            # 开串口的命令没给出结果（启动器出错退出：多半是读不到从臂）或者超时被杀：机械臂现在什么样不知道。和 B 组一样当成要人处理的故障
            # （B 组那边这两种是 unknown → 停下等人）；不带 fault 的话试验运行器不会把这次试验停下，A 组的说明里也是让它看 fault
            res = dict(res, fault="timeout" if res.get("_timeout") else "no_result")
        _log(dict(cmd=name, words=[str(w) for w in words], backend=self.name, result=res))
        return res

    def state(self) -> dict:
        r = self._run("state", False, ("rtjstate",))
        return dict(r, max_delta=self.lim["max_delta"], max_delta_unlimited=bool(self.lim.get("unlimited")), speed=self.lim["speed"]) if r.get("ok") else r

    def move(self, joints: list[int], dry_run: bool = False) -> dict:
        if len(joints) != 5:
            return refusal("bad_target", "要 5 个整数：底座、肩、肘、腕俯仰、腕旋转")
        flags = ("--jmove-speed", self.lim["speed"], *(("--jmove-no-delta-limit",) if self.lim.get("unlimited") else
                                                       ("--jmove-max-delta", self.lim["max_delta"]) if self.lim["max_delta"] is not None else ()))
        return self._run("move", not dry_run, ("rtjmove", "plan" if dry_run else "move", ",".join(str(int(v)) for v in joints)), flags)

    def park(self, dry_run: bool = False) -> dict:
        park = (self.be.park_cfg or {}).get("joints")
        if not park:
            return refusal("no_park", "machine.yaml 里没有停放位（p2.park.joints）")
        return self.move([int(v) for v in park[:5]], dry_run)

    def grip(self, action: str) -> dict:
        if action not in ("open", "close"):
            return refusal("bad_action", "grip 后面跟 open 或 close")
        # open：启动器的 rtjopen（只动夹爪，手臂关节保持现在的指令；不用项目二的 grip open，它会把限位外的关节拉到限位上）。
        # close：限力合爪（rtgrip：合到顶住就停，最多比读数多压 30 计数）——不给"合到某个数"，舵机只有位置控制、读不到电流，硬合到底会一直顶着
        return self._run(f"grip_{action}", True, ("rtjopen",) if action == "open" else ("rtgrip",))

    def photo(self, camera: str, path: str, base: Path | None = None) -> dict:
        if camera not in CAMERAS:
            return refusal("bad_camera", "相机是 stand（支架）或 wrist（手腕）")
        base = (base or Path.cwd()).resolve()
        p = (base / path).resolve()
        if not p.is_relative_to(base):
            return refusal("bad_path", f"照片只能存在当前目录（{base}）下面")
        if p.suffix.lower() not in PHOTO_SUFFIXES:
            return refusal("bad_path", f"照片文件名要以 {' / '.join(PHOTO_SUFFIXES)} 结尾")
        p.parent.mkdir(parents=True, exist_ok=True)
        r = self._run(f"photo_{camera}", False, ("rtsnap", CAMERAS[camera], str(p)), serial=False)
        return {k: v for k, v in r.items() if k not in ("affine", "align_source", "camera_check")}     # 和基准画面的对齐、相机被没被碰是这个仓库的标定，不给


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nxb", description="NexArm 从臂的关节级桥接（评测用）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("state")
    p = sub.add_parser("move")
    p.add_argument("joints", nargs=5, type=int, metavar="J")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("park")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("grip")
    p.add_argument("action", choices=["open", "close"])
    p = sub.add_parser("photo")
    p.add_argument("camera", choices=sorted(CAMERAS))
    p.add_argument("file")
    a = ap.parse_args(argv)
    die_with_parent()
    b = Bridge()
    res = (b.state() if a.cmd == "state" else b.move(a.joints, a.dry_run) if a.cmd == "move" else b.park(a.dry_run) if a.cmd == "park"
           else b.grip(a.action) if a.cmd == "grip" else b.photo(a.camera, a.file))
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
