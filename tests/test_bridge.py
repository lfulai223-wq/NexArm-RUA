"""桥接（A 组评测）：安全限制都是代码拦的，超了就拒绝、不悄悄改。假硬件上测（项目二真实的串口层代码 + 假串口）。

真机上没跑过。测不了的：真舵机跟不跟得上（跟踪保护用假桌面顶住肩关节来触发）。
"""

import fcntl
import json
import types

import numpy as np
import pytest

from nexarm_rt import bridge, cli, config

from test_p2_adapter import FRONT, WRIST, launch
from test_p2_adapter import pytestmark  # noqa: F401

PARK = [int(v) for v in config.machine()["p2"]["park"]["joints"]]
OPEN = 1199
# 生效的软限位：项目二导入时把静态的表按放置垫手教姿势放宽过（肩下限 1170、肘上限 3009），底座下限是 machine.yaml 放宽的。
# 桥接拦的就是这一组（和 B 组用的同一组），由 state 报出来；这里钉住，项目二那边变了会不过
LIMITS = [[1142, 2700], [1170, 2080], [1320, 3009], [1860, 3078], [1018, 3078]]


@pytest.fixture
def b(monkeypatch, sandbox):
    monkeypatch.setenv("RT_BACKEND", "p2fake")
    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(FRONT))
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(WRIST))
    monkeypatch.setenv(bridge.FAKE_MAX_DELTA_ENV, "500")
    br = bridge.Bridge()
    br.be.out.mkdir(parents=True, exist_ok=True)
    br.at = lambda p5, grip=OPEN: (br.be.out / "fake_pose.json").write_text(json.dumps([*p5, grip]))
    br.now = lambda: json.loads((br.be.out / "fake_pose.json").read_text())
    br.at(PARK)
    return br


def restore_signals():
    """bridge.main / die_with_parent 在测试进程里装过转发信号的处理函数：还原，别带到后面的测试里。"""
    import signal

    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGHUP, signal.SIG_DFL)


def written(log) -> list[list[int]]:
    return [[int(v) for v in ln.split()[2:]] for ln in log.read_text().splitlines() if ln.split()[1] == "w"]


def test_the_two_numbers_the_user_set_and_the_one_not_set_yet():
    from nexarm_rt.backends.p2_launch import JMOVE_V_HARD

    m = config.machine()["bridge"]
    assert JMOVE_V_HARD == bridge.SPEED_HARD == 100.0 and m["speed_counts_per_s"] == 100          # 本人 2026-12-10 定的速度上限
    assert m["max_delta_counts"] == "unlimited"                                                   # 本人 2026-12-10 定：每条命令的变化量不设上限
    assert bridge.limits(real=True) == dict(speed=100.0, max_delta=None, unlimited=True)          # 真机只认 machine.yaml，环境变量不算


def test_state_reports_readings_limits_and_park(b):
    st = b.state()
    assert st["ok"] and st["joints"] == PARK and st["gripper"] == OPEN and st["gripper_open"] and st["park"] == PARK and st["in_limits"]
    assert st["limits"] == LIMITS and st["limits"][0][0] == config.machine()["p2"]["park"]["base_min"]           # 生效的限位（底座下限是放宽过的）
    assert (st["max_delta"], st["speed"]) == (500, 100.0) and "pose_kind" not in st                # 不替 agent 归类姿态


def test_move_is_a_straight_joint_line_under_the_speed_cap_and_keeps_the_gripper(b, sandbox):
    goal = [PARK[0] + 100, PARK[1] - 50, PARK[2] + 80, PARK[3], PARK[4] + 200]
    plan = b.move(goal, dry_run=True)
    assert plan["ok"] and plan["would_move"] and plan["max_diff"] == 200 and plan["seconds"] == 2.0 and b.now()[:5] == PARK      # 只说路线，没动
    log = sandbox / "j.log"
    r = b.be._cmd("rtjmove", "move", ",".join(map(str, goal)), flags=("--jmove-max-delta", 500), env={"AGENT_JOINT_LOG": str(log)})
    assert r["ok"] and r["moved"] and r["joints"] == goal and r["miss"] == [0] * 5 and r["gripper"] == OPEN, r
    rows = written(log)[1:]                                                # 第一行是开串口时写的当前姿态
    steps = np.abs(np.diff(np.array([[*PARK, OPEN], *rows]), axis=0))
    assert len(rows) == 100 and steps[:, :5].max() <= 2 and (np.array(rows)[:, 5] == OPEN).all()                 # 100 计数/秒 = 每个周期（50 Hz）最多 2 计数
    frac = (np.array(rows)[:, :5] - PARK) / np.where(np.subtract(goal, PARK) == 0, 1, np.subtract(goal, PARK))
    assert np.abs(frac[:, [0, 1, 2, 4]] - frac[:, [4]]).max() < 0.02       # 五个关节同步走：一直在起点到终点的直线上
    assert b.move(goal)["moved"] is False                                  # 已经在那了：不动


def test_everything_over_a_limit_is_refused_before_moving_not_clamped(b):
    def refused(res, code):
        assert res["ok"] is False and res["refused"] == code and b.now()[:5] == start, res
        return res

    start = list(PARK)
    for j in range(5):                                                                   # 每个关节、两头：差 1 也拒绝，不夹到限位
        for v in (LIMITS[j][0] - 1, LIMITS[j][1] + 1):
            refused(b.move([*PARK[:j], v, *PARK[j + 1:]]), "target_out_of_limits")
    over = refused(b.move([PARK[0] + 501, *PARK[1:]]), "delta_too_large")               # 每条命令最多 500
    assert over["max_diff"] == 501 and "分成几段" in over["error"]
    assert b.move([PARK[0] + 500, *PARK[1:]], dry_run=True)["ok"]                        # 正好 500 可以
    refused(b.move([1, 2, 3]), "bad_target")
    start = [PARK[0], LIMITS[1][0] - 10, *PARK[2:]]                                      # 读数已经在限位外（例如断电后被扳过）：不从那里起步
    b.at(start)
    refused(b.move(PARK), "reading_out_of_limits")
    refused(b.park(), "reading_out_of_limits")


def test_grip_open_never_moves_an_arm_joint_even_from_outside_the_limits(b, sandbox):
    """审查（2026-12-10）在假硬件上复现的：项目二的 grip open 把限位外的肩关节以 850 计数/秒拉到限位上（2600 → 2080）。
    桥接的张开只动夹爪。"""
    for start in ([PARK[0], 2600, *PARK[2:]], [1000, *PARK[1:]], list(PARK)):            # 肩在上限外、底座在下限外、正常
        b.at(start, grip=1900)
        log = sandbox / f"open_{start[0]}_{start[1]}.log"
        r = b.be._cmd("rtjopen", env={"AGENT_JOINT_LOG": str(log)})
        rows = np.array(written(log))
        assert r["ok"] and r["gripper_open"] and b.now()[:5] == start and b.now()[5] < 1240, r
        assert (rows[:, :5] == start).all() and len(rows) > 20                           # 每一行写下去的手臂关节都是原来的数
        assert np.abs(np.diff(rows[:, 5])).max() <= 800 / 50 + 1                         # 夹爪照项目二的速度（800 计数/秒）
    b.at([PARK[0], 2600, *PARK[2:]], grip=1900)
    assert b.grip("open")["ok"] and b.now()[:5] == [PARK[0], 2600, *PARK[2:]]            # 走桥接也一样
    assert b.move(PARK)["refused"] == "reading_out_of_limits"                            # 手臂照样不从限位外起步


def test_row_count_rounds_up_so_no_move_is_faster_than_the_cap():
    from nexarm_rt.backends.p2_launch import jmove_rows, pace_wait

    for far in range(1, 1001):
        n = jmove_rows(far, 100.0, 50.0)
        assert n >= 20 and far / n * 50.0 <= 100.0 + 1e-9, (far, n)                      # 平均速度不超过上限（原来往下取整，58 计数走 28 行 = 103.6）
        pos = [round(far * k / n) for k in range(n + 1)]
        assert max(b - a for a, b in zip(pos, pos[1:])) <= 2, far                        # 取整之后每个周期也最多 2 计数
    assert jmove_rows(200, 100.0, 50.0) == 100 and jmove_rows(58, 100.0, 50.0) == 29 and jmove_rows(500, 10.0, 50.0) == 2500
    # 两行之间至少一个周期：进程卡过之后项目二的 follow 会不等地追，这里把差的补上
    assert pace_wait(None, 5.0, 0.02) == 0.0 and pace_wait(5.0, 5.02, 0.02) < 1e-9 and pace_wait(5.0, 5.5, 0.02) == 0.0
    assert abs(pace_wait(5.0, 5.006, 0.02) - 0.014) < 1e-9


def test_a_move_is_paced_even_when_the_loop_runs_late(tmp_path, monkeypatch):
    """替身 follow 一行接一行不等（就是卡过之后追的样子），而且隔一个周期才叫一次 monitor（读数不可信的周期项目二不叫它）：
    rtjmove 在"写"这一步把每行隔开一个周期，所以坏读的周期也照样限速（第二轮审查：原来等待放在 monitor 里，坏读的周期不等）。"""
    import time

    from nexarm_rt.backends.p2_launch import rtjmove

    stamps, outs = [], []

    class Arm:
        def __init__(self):
            self.cmd, self.pos = [*PARK, OPEN], [*PARK, OPEN]
            self.port = types.SimpleNamespace(write_positions=lambda c: stamps.append(time.perf_counter()))
            self.raw = self.port.write_positions

        def read(self):
            return list(self.pos)

        def follow(self, rows, monitor=None, clip=True):
            for i, row in enumerate(rows):
                self.pos = [int(round(v)) for v in row]
                self.port.write_positions(self.pos)
                if i % 2 == 0 and monitor(i, self.pos):
                    return self.read(), i
            return self.read(), None

        def close(self):
            assert self.port.write_positions is self.raw                               # 走完把写函数还原了

    robot = types.SimpleNamespace(Arm=Arm, MotionFault=RuntimeError, traj=types.SimpleNamespace(RATE=50.0), out=lambda **kw: outs.append(kw),
                                  LIMITS=np.array([[1142, 2700], [1400, 2080], [1320, 2880], [1860, 3078], [1018, 3078], [1190, 2100]]))
    rtjmove(robot, "move", ",".join(map(str, [PARK[0] + 60, *PARK[1:]])), 500, 100.0, None)
    gaps = np.diff(stamps)
    assert outs[-1]["ok"] and len(stamps) == 30 and gaps.min() >= 0.019, (outs[-1], gaps.min())      # 60 计数 = 30 行，行间不少于约 20 ms


def test_a_lost_serial_port_mid_move_is_reported_as_a_fault(tmp_path):
    from nexarm_rt.backends.p2_launch import rtjmove

    outs = []

    class Arm:
        dead = None          # 第几次 read 起读不到（None = 一直读得到）

        def __init__(self):
            self.cmd, self.reads = [*PARK, OPEN], 0
            self.port = types.SimpleNamespace(write_positions=lambda c: None)

        def read(self):
            self.reads += 1
            if self.dead is not None and self.reads >= self.dead:
                raise RuntimeError("读不到可信的从臂位置（12 次）")                       # 项目二的 Arm.read：不是 MotionFault，没有 kind
            return [*PARK, OPEN]

        def follow(self, rows, monitor=None, clip=True):
            if self.dead is None:
                raise ConnectionError("serial port gone")                                # 项目一的驱动：ConnectionLost(ConnectionError)
            return self.read(), None

        def close(self):
            pass

    robot = types.SimpleNamespace(Arm=Arm, MotionFault=KeyError, traj=types.SimpleNamespace(RATE=50.0), out=lambda **kw: outs.append(kw),
                                  LIMITS=np.array([[1142, 2700], [1400, 2080], [1320, 2880], [1860, 3078], [1018, 3078], [1190, 2100]]),
                                  GRIP_OPEN=1198, load_state=dict, save_state=lambda st: None)
    goal = ",".join(map(str, [PARK[0] + 60, *PARK[1:]]))
    rtjmove(robot, "move", goal, 500, 100.0, None)
    assert outs[-1]["ok"] is False and outs[-1]["fault"] == "connection" and outs[-1]["moved"] == "unknown", outs[-1]
    # 第二轮审查：读不到从臂（不在 follow 的逐周期循环里）原来不带 fault，试验运行器就不会把这次试验停下等人
    from nexarm_rt.backends.p2_launch import rtjopen, rtjstate

    Arm.dead = 1                                                                         # 动之前就读不到
    rtjmove(robot, "move", goal, 500, 100.0, None)
    assert outs[-1]["ok"] is False and outs[-1]["fault"] == "read" and outs[-1]["moved"] is False, outs[-1]
    Arm.dead = 2                                                                         # 走完以后读不到：停在哪不知道
    rtjmove(robot, "move", goal, 500, 100.0, None)
    assert outs[-1]["fault"] == "read" and outs[-1]["moved"] == "unknown", outs[-1]
    Arm.dead = 1
    rtjstate(robot, None)
    assert outs[-1]["ok"] is False and outs[-1]["fault"] == "read", outs[-1]
    rtjopen(robot)
    assert outs[-1]["ok"] is False and outs[-1]["fault"] == "read", outs[-1]

    class NoPort:                                                                        # 串口一开就读不到：Arm() 自己就抛
        def __init__(self):
            raise RuntimeError("读不到可信的从臂位置（12 次）")

    robot.Arm = NoPort
    for call in (lambda: rtjmove(robot, "move", goal, 500, 100.0, None), lambda: rtjstate(robot, None), lambda: rtjopen(robot)):
        call()
        assert outs[-1]["ok"] is False and outs[-1]["fault"] == "read", outs[-1]


def test_a_command_that_gives_no_result_or_times_out_counts_as_a_fault(b):
    """启动器出错退出、没有 JSON（_no_result），或者超时被杀（_timeout）：机械臂什么样不知道。B 组那边这两种是 unknown → 停下等人；
    桥接这边补上 fault，试验运行器才会把 A 组的这次试验停下。只拍照的命令不算（没开串口，机械臂没受影响）。"""
    real = b.be._cmd
    for shape, kind in ((dict(ok=False, _no_result=True, error="命令没有返回 JSON"), "no_result"), (dict(ok=False, _timeout=True, error="命令超时"), "timeout")):
        b.be._cmd = lambda *w, flags=(), _s=shape, **k: dict(_s)
        assert b.state()["fault"] == kind and b.grip("close")["fault"] == kind and b.move(PARK)["fault"] == kind
        assert "fault" not in b.photo("stand", "x.jpg", base=bridge.bridge_dir())
    b.be._cmd = real
    rows = [json.loads(x) for x in (bridge.bridge_dir() / "commands.jsonl").read_text().splitlines()]
    assert sum(bool((r.get("result") or {}).get("fault")) for r in rows) == 6            # 试验运行器数的就是日志里的这个字段


def test_settings_the_launcher_would_refuse_are_refused_when_they_are_read(monkeypatch):
    """machine.yaml 里桥接的两个数：这里放行、启动器却每条都拒绝的，和被读成另一个数的，在读的时候就说（rt bridge open 也走这里）。"""
    from nexarm_rt.backends import p2_launch

    assert (bridge.SPEED_HARD, bridge.SPEED_MIN, bridge.DELTA_HARD) == (p2_launch.JMOVE_V_HARD, p2_launch.JMOVE_V_MIN, p2_launch.JMOVE_DELTA_HARD)
    real = config.machine()

    def with_bridge(**kw):
        monkeypatch.setattr(config, "machine", lambda: dict(real, bridge=kw))
        return bridge.limits(real=True)

    assert with_bridge(speed_counts_per_s=100, max_delta_counts="unlimited") == dict(speed=100.0, max_delta=None, unlimited=True)
    assert with_bridge(speed_counts_per_s=50, max_delta_counts=500) == dict(speed=50.0, max_delta=500, unlimited=False)
    assert with_bridge(max_delta_counts=None) == dict(speed=100.0, max_delta=None, unlimited=False)          # 没定：会动的命令拒绝（别处测）
    for bad in (True, 1.9, 1500, 0, -5, float("inf"), "五百"):
        with pytest.raises(SystemExit, match="max_delta_counts"):
            with_bridge(speed_counts_per_s=100, max_delta_counts=bad)
    for bad in (0, 5, 150, True, "fast", float("inf")):
        with pytest.raises(SystemExit, match="speed_counts_per_s"):
            with_bridge(speed_counts_per_s=bad, max_delta_counts="unlimited")


def test_a_bridge_command_stops_when_the_process_that_sent_it_dies(tmp_path):
    """启动器带 --die-with-parent：父进程没了就收到 SIGINT（项目二的 follow 接住它，停在当前读数）。这里只测信号真的会来。"""
    import os
    import signal
    import subprocess
    import sys
    import time

    for ignored in (False, True):
        # ignored：不带作业控制的 shell 里后台起的命令（脚本里 ./nxb … &）SIGINT 是被忽略的，一路传到启动器；
        # 第二轮审查复现过那样信号来了也白来。现在 die_with_parent 先把 SIGINT 恢复成默认处理
        mark, ready = tmp_path / f"got_sigint_{ignored}", tmp_path / f"ready_{ignored}"
        child = ("import os, sys, time; from nexarm_rt.backends.p2_launch import die_with_parent\n"
                 "assert die_with_parent(os.getppid()) and not die_with_parent(1)\n"
                 f"try:\n    open({str(ready)!r}, 'w').close()\n"
                 "    time.sleep(30)\n"
                 f"except KeyboardInterrupt:\n    open({str(mark)!r}, 'w').close()\n")
        parent = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(30)"
        p = subprocess.Popen([sys.executable, "-c", parent], env={**os.environ, "PYTHONPATH": str(config.REPO / "src")},
                             preexec_fn=(lambda: signal.signal(signal.SIGINT, signal.SIG_IGN)) if ignored else None)
        try:
            for _ in range(200):
                if ready.exists():
                    break
                time.sleep(0.05)
            assert ready.exists()
            p.send_signal(signal.SIGKILL)                                                # 桥接进程被杀（agent 套的超时、试验到点）
            p.wait()
            for _ in range(100):
                if mark.exists():
                    break
                time.sleep(0.05)
            assert mark.exists(), ignored
        finally:
            if p.poll() is None:
                p.kill()
    from nexarm_rt import bridge as br
    import inspect
    assert "--die-with-parent" in inspect.getsource(br.Bridge.__init__)                  # 桥接发的每条命令都带


def test_unattended_repo_commands_are_refused_while_an_agent_session_is_open(monkeypatch, sandbox):
    """A 组会话的环境里有硬件开关，rt capture … --yes 不用终端就能动：评测时段开着的时候不收（代码拦，不靠权限配置里的路径匹配）。"""
    monkeypatch.setenv("RT_BACKEND", "p2fake")
    monkeypatch.setattr(config, "REAL_BACKENDS", (*config.REAL_BACKENDS, "p2fake"))         # 当成真机走到那一步；开关没设，后面真要连也会被拒绝
    monkeypatch.setattr(cli, "_confirm", cli._confirm)                                      # --yes 会把这个模块级的确认函数换掉：测试完换回来，别带到后面的测试里
    bridge.open_session(10)
    for words in (["capture", "park", "--allow-motion", "--yes"], ["capture", "recover", "--allow-motion", "--yes"]):
        with pytest.raises(SystemExit, match="评测时段开着"):
            cli.main(words)
    bridge.close_session()


def test_on_the_real_arm_the_bridge_ignores_a_redirected_runs_dir(monkeypatch, sandbox):
    """评测时段、停止文件、串口锁都在 runs/ 里。环境变量把它挪走，本人放的停止文件就看不到了：真机上直接拒绝。"""
    monkeypatch.setenv("RT_BACKEND", "p2fake")
    monkeypatch.setattr(config, "is_real", lambda name: True)
    assert "RT_RUNS_DIR" in __import__("os").environ                                     # 测试的沙箱就是靠它
    with pytest.raises(SystemExit, match="RT_RUNS_DIR"):
        bridge.Bridge()


def test_with_no_cap_per_command_a_long_move_is_one_command_and_everything_else_still_holds(b, monkeypatch, sandbox):
    """本人定的：每条命令的变化量不设上限。软限位、限速、停止文件、从限位外不起步照旧。"""
    monkeypatch.delenv(bridge.FAKE_MAX_DELTA_ENV)                                        # 用 machine.yaml 里本人定的 unlimited
    nb = bridge.Bridge()
    st = nb.state()
    assert st["max_delta"] is None and st["max_delta_unlimited"] is True
    far = [LIMITS[0][1], *PARK[1:]]                                                      # 底座从 1192 一口气转到上限 2700：1508 计数
    plan = nb.move(far, dry_run=True)
    assert plan["ok"] and plan["max_diff"] == 1508 and plan["max_delta"] is None and plan["seconds"] == 15.1
    log = sandbox / "far.log"
    r = nb.be._cmd("rtjmove", "move", ",".join(map(str, far)), flags=("--jmove-no-delta-limit",), env={"AGENT_JOINT_LOG": str(log)})
    rows = np.array(written(log)[1:])
    assert r["ok"] and r["joints"] == far and len(rows) == 754 and np.abs(np.diff(rows[:, 0])).max() <= 2       # 限速照旧：15 秒多，每周期最多 2 计数
    assert nb.move([LIMITS[0][1] + 1, *PARK[1:]])["refused"] == "target_out_of_limits"   # 软限位照旧
    assert nb.move(PARK)["ok"] and b.now()[:5] == PARK                                   # 桥接自己发的也是不带上限的那一条
    code, res = launch(nb.be.out, "rtjmove", "move", ",".join(map(str, far)), flags=("--jmove-no-delta-limit", "--jmove-max-delta", "500", "--base-min", "1142"))
    assert code == 3 and "只能给一个" in res["error"]
    (bridge.stop_file()).parent.mkdir(parents=True, exist_ok=True)
    bridge.stop_file().write_text("x")
    assert nb.move(far)["refused"] == "stop_file" and b.now()[:5] == PARK                # 停止文件照旧


def test_no_delta_limit_means_no_motion_on_any_path(b, monkeypatch):
    monkeypatch.setenv(bridge.FAKE_MAX_DELTA_ENV, "null")                                # machine.yaml 写成 null（没定）时的样子
    nb = bridge.Bridge()
    goal = [PARK[0] + 10, *PARK[1:]]
    for res in (nb.move(goal), nb.park(), nb.grip("close"), nb.grip("open")):
        assert res["refused"] == "no_delta_limit", res
    assert nb.state()["ok"] and nb.move(goal, dry_run=True)["refused"] == "no_delta_limit"       # 桥接这一层放行了只说路线的，启动器照样不认
    code, res = launch(b.be.out, "rtjmove", "move", ",".join(map(str, goal)))                    # 绕过桥接直接叫启动器：一样拒绝
    assert res["refused"] == "no_delta_limit" and b.now()[:5] == PARK
    for flags, word in ((("--jmove-speed", "150"), "jmove-speed"), (("--jmove-speed", "5"), "jmove-speed"), (("--jmove-max-delta", "5000"), "jmove-max-delta")):
        code, res = launch(b.be.out, "rtjmove", "move", ",".join(map(str, goal)), flags=flags)   # 速度比本人定的上限快、变化量大得离谱：启动器不收
        assert code == 3 and word in res["error"] and b.now()[:5] == PARK
    monkeypatch.setitem(config.machine.__globals__, "machine", lambda: {"bridge": {"speed_counts_per_s": 150}})
    with pytest.raises(SystemExit, match="只许更小"):
        bridge.limits(real=True)


def test_stop_file_blocks_motion_and_only_the_user_removes_it(b, rt, monkeypatch):
    out = rt("bridge", "stop")
    assert bridge.stop_file().exists() and "clear" in out["note"]
    goal = [PARK[0] + 50, *PARK[1:]]
    for res in (b.move(goal), b.park(), b.grip("close"), b.grip("open")):
        assert res["refused"] == "stop_file" and b.now() == [*PARK, OPEN], res
    assert b.state()["refused"] == "stop_file"                                          # 读状态也不行：开串口会上力矩、可能重发上一条指令
    assert b.photo("stand", "under_stop.jpg", base=b.be.out)["ok"]                      # 只拍照的不拦
    for word in ("rtjstate", "rtjopen"):
        code, res = launch(b.be.out, word, flags=("--stop-file", str(bridge.stop_file())))
        assert code == 3 and res["refused"] == "stop_file", (word, res)                 # 启动器自己也拦，不靠桥接
    code, res = launch(b.be.out, "rtjmove", "move", ",".join(map(str, goal)), flags=("--jmove-max-delta", "500", "--base-min", "1142", "--stop-file", str(bridge.stop_file())))
    assert res["refused"] == "stop_file"                                                # 启动器自己也查
    code, res = launch(b.be.out, "rtgrip", flags=("--stop-file", str(bridge.stop_file())))
    assert code == 3 and "停止文件" in res["error"]
    with pytest.raises(SystemExit, match="本人在自己的终端里"):
        cli.main(["bridge", "clear"])                                                   # 没有终端（agent 的命令行就是这样）：撤不掉
    assert "clear" not in bridge.main.__code__.co_consts and bridge.stop_file().exists()
    monkeypatch.setattr("sys.stdin", types.SimpleNamespace(isatty=lambda: True))
    assert rt("bridge", "clear")["ok"] and not bridge.stop_file().exists() and b.move(goal)["ok"]


def test_stop_file_appearing_mid_move_stops_at_the_current_reading(tmp_path):
    """假串口里走得太快，来不及在半路放文件：用一个替身 robot 模块直接调 rtjmove。"""
    from nexarm_rt.backends.p2_launch import rtjmove

    stop = tmp_path / "STOP"
    rec = dict(out=[], rows=0)

    class Arm:
        def __init__(self):
            self.cmd, self.pos = [*PARK, OPEN], [*PARK, OPEN]
            self.port = types.SimpleNamespace(write_positions=lambda c: None)

        def read(self):
            return list(self.pos)

        def follow(self, rows, monitor=None, clip=True):
            for i, row in enumerate(rows):
                self.pos = [int(round(v)) for v in row]
                rec["rows"] += 1
                if i == 30:
                    stop.write_text("x")                                    # 本人这时放了停止文件
                if monitor(i, self.pos):
                    return self.read(), i
            return self.read(), None

        def close(self):
            pass

    robot = types.SimpleNamespace(Arm=Arm, MotionFault=RuntimeError, traj=types.SimpleNamespace(RATE=50.0), out=lambda **kw: rec["out"].append(kw),
                                  LIMITS=np.array([[1142, 2700], [1400, 2080], [1320, 2880], [1860, 3078], [1018, 3078], [1190, 2100]]))
    goal = [PARK[0] + 400, *PARK[1:]]
    rtjmove(robot, "move", ",".join(map(str, goal)), 500, 100.0, stop)
    r = rec["out"][-1]
    assert not r["ok"] and r["stopped"] == "stop_file" and r["moved"] == "partly" and rec["rows"] == 31, r
    assert PARK[0] < r["joints"][0] < goal[0] and r["joints"][1:] == PARK[1:]            # 停在半路，报的是读数


def test_a_joint_that_cannot_follow_stops_the_move_and_nothing_is_retried(b, monkeypatch):
    start = [PARK[0], 1700, *PARK[2:]]
    b.at(start)
    monkeypatch.setenv("RT_P2_FAKE_SHOULDER_FLOOR", "1690")                              # 肩关节在 1690 被顶住：指令越走越低，读数不动
    r = b.move([PARK[0], 1400, *PARK[2:]])
    assert not r["ok"] and r["fault"] and r["moved"] == "partly" and "没有做任何补救动作" in r["error"], r
    words = [json.loads(ln)["words"][0] for ln in (b.be.out / "commands.jsonl").read_text().splitlines()]
    assert words.count("rtjmove") == 1                                                   # 只发了这一条：不重试、不往回走


def test_only_one_command_owns_the_follower_port(b):
    lock = b.be.out / "follower_port.lock"
    assert b.state()["ok"] and lock.exists()
    with open(lock, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)                                                    # 另一条命令正占着串口
        res = b.move([PARK[0] + 20, *PARK[1:]])
        assert res["ok"] is False and res["refused"] == "port_busy" and "占着" in res["error"] and b.now()[:5] == PARK, res
        assert b.state()["ok"] is False
        assert b.photo("stand", "while_busy.jpg", base=b.be.out)["ok"]                   # 只拍照不开串口：不用等
    assert b.move([PARK[0] + 20, *PARK[1:]])["ok"]                                       # 放了就能走；进程退出锁自己就没了，不用人清


def test_real_arm_needs_a_session_the_user_opened(b, monkeypatch, rt):
    lim = dict(speed=100.0, max_delta=500, unlimited=False)
    assert bridge.gate(True, False, lim)["refused"] == "no_session"                      # 真机上连读状态都要在时段里（开串口会上力矩）
    with pytest.raises(SystemExit, match="本人在自己的终端里"):
        cli.main(["bridge", "open", "--minutes", "90"])                                  # agent 自己开不了
    monkeypatch.setattr("sys.stdin", types.SimpleNamespace(isatty=lambda: True))
    real_limits = bridge.limits
    monkeypatch.setattr(bridge, "limits", lambda real: dict(speed=100.0, max_delta=None, unlimited=False))
    with pytest.raises(SystemExit, match="max_delta_counts"):
        cli.main(["bridge", "open", "--minutes", "90"])                                  # 变化量上限没定（null）：开了也什么都动不了，直接说
    monkeypatch.setattr(bridge, "limits", real_limits)
    opened = rt("bridge", "open", "--minutes", "1")
    assert opened["max_delta"] == "unlimited" and opened["speed"] == 100.0               # 本人定了不设上限：开得了，并且说出来
    s = bridge.open_session(90, "A 组开发")
    assert bridge.gate(True, True, lim) is None and bridge.session_state()["left_s"] > 5300
    assert bridge.gate(True, True, lim, now=s["until"] + 1)["session"]["why"] == "expired"        # 到点就拒绝
    assert bridge.gate(True, True, dict(lim, max_delta=None))["refused"] == "no_delta_limit"
    assert bridge.gate(True, True, dict(lim, max_delta=None, unlimited=True)) is None
    st = rt("bridge", "status")
    assert st["session"]["open"] and st["limits"] == dict(speed=100.0, max_delta=None, unlimited=True) and st["stop_file"] is False
    assert rt("bridge", "close")["closed"] and bridge.gate(True, False, lim)["refused"] == "no_session"
    with pytest.raises(SystemExit, match="1–240"):
        bridge.open_session(600)
    monkeypatch.setenv("RT_BACKEND", "mock")
    with pytest.raises(SystemExit, match="只接真机"):
        bridge.Bridge()


def test_grip_is_force_limited_and_photos_stay_in_the_workspace(b, monkeypatch, tmp_path):
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1800")                                   # 两指之间有东西，1800 顶住
    r = b.grip("close")
    assert r["ok"] and r["holding"] and r["gripper"] == 1800 and r["command"] <= 1800 + 30 and b.now()[:5] == PARK, r      # 顶住就停，最多多压 30
    monkeypatch.delenv("RT_P2_FAKE_GRIP_STOP")
    assert b.grip("open")["ok"] and b.now()[5] < 1240
    assert b.grip("squeeze")["refused"] == "bad_action"
    work = tmp_path / "agent"
    work.mkdir()
    r = b.photo("stand", "shots/a.jpg", base=work)
    assert r["ok"] and (work / "shots/a.jpg").stat().st_size > 1000 and r["size"] == [640, 360]
    assert not {"affine", "align_source", "camera_check"} & set(r)                       # 这个仓库的相机标定不给
    assert b.photo("wrist", "w.png", base=work)["ok"]
    assert b.photo("stand", "../out.jpg", base=work)["refused"] == "bad_path" and not (tmp_path / "out.jpg").exists()
    assert b.photo("stand", str(config.REPO / "x.jpg"), base=work)["refused"] == "bad_path"
    assert b.photo("stand", "a.txt", base=work)["refused"] == "bad_path" and b.photo("side", "a.jpg", base=work)["refused"] == "bad_camera"


def test_every_command_is_logged_including_refusals_and_the_cli_prints_json(b, capsys):
    b.move([PARK[0] + 30, *PARK[1:]])
    b.move([PARK[0] + 900, *PARK[1:]])
    assert bridge.main(["state"]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["joints"][0] == PARK[0] + 30
    assert bridge.main(["move", str(PARK[0]), str(LIMITS[1][0] - 1), *map(str, PARK[2:])]) == 1          # 被拒绝：退出码 1，脚本里能分出来
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["refused"] == "target_out_of_limits"
    every = [json.loads(ln) for ln in (bridge.bridge_dir() / "commands.jsonl").read_text().splitlines()]
    rows = [r for r in every if "cmd" in r]
    issued = [r for r in every if r.get("event") == "issued"]                 # 发给启动器之前先记一行，结果行带同一个 id；被拒绝的没有这一行
    assert [r["name"] for r in issued] == ["move", "move", "state", "move"] and [r["id"] for r in issued] == [r["id"] for r in rows]
    assert [(r["cmd"], r["result"]["ok"]) for r in rows] == [("move", True), ("move", False), ("state", True), ("move", False)]
    assert rows[1]["result"]["refused"] == "delta_too_large" and all(r["backend"] == "p2fake" and r["t"] > 0 for r in rows)


def test_refusals_and_mistakes_that_never_reach_the_launcher_are_logged_and_answered_in_json_too(b, capsys, monkeypatch, tmp_path):
    """预先登记里 A 组的命令数、被拒绝数是从这份日志里数的，说明里写的是"每条命令打一行 JSON"。第三轮审查：还没到启动器就拒绝的、
    用法写错的、桥接自己起不来的，原来既不进日志、也不打 JSON（argparse 的用法文字、退出码 2）。"""
    log = bridge.bridge_dir() / "commands.jsonl"

    def rows():
        return [r for r in (json.loads(ln) for ln in log.read_text().splitlines()) if "cmd" in r] if log.exists() else []

    assert b.photo("stand", "../escape.jpg", base=tmp_path)["refused"] == "bad_path" and b.photo("side", "a.jpg", base=tmp_path)["refused"] == "bad_camera"
    assert b.move([1, 2, 3])["refused"] == "bad_target" and b.grip("squeeze")["refused"] == "bad_action"
    assert [(r["cmd"], r["result"]["refused"]) for r in rows()] == [("photo_stand", "bad_path"), ("photo", "bad_camera"), ("move", "bad_target"), ("grip", "bad_action")]
    capsys.readouterr()
    for argv, code in ((["move", "1", "2", "3"], "usage"), (["grip", "squeeze"], "usage"), (["photo", "side", "a.jpg"], "usage"), ([], "usage")):
        assert bridge.main(argv) == 1                                            # 退出码 1（原来是 argparse 的 2）
        out = capsys.readouterr().out.strip().splitlines()
        assert len(out) == 1 and json.loads(out[0])["refused"] == code and rows()[-1]["cmd"] == code and rows()[-1]["words"] == argv
    assert b.park(dry_run=True)["ok"] and b.park()["ok"] and b.move(PARK, dry_run=True)["ok"]
    assert [(r["cmd"], r.get("dry_run", False)) for r in rows()[-3:]] == [("park", True), ("park", False), ("move", True)]       # 停放记成 park，只问路线的标出来
    monkeypatch.setenv("RT_BACKEND", "mock")                                    # 桥接自己起不来：一样是一行 JSON、一行日志
    assert bridge.main(["state"]) == 1
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["refused"] == "setup" and "只接真机" in out["error"] and rows()[-1]["cmd"] == "setup"
    monkeypatch.setenv("RT_BACKEND", "p2fake")
    monkeypatch.setenv(bridge.CALLER_ENV, "1")                                  # ./nxb 带进来的进程号已经不是父进程：叫起它的进程没了
    assert bridge.main(["state"]) == 1 and json.loads(capsys.readouterr().out.strip().splitlines()[-1])["refused"] == "parent_gone"
    monkeypatch.setenv(bridge.CALLER_ENV, str(__import__("os").getppid()))
    assert bridge.die_with_parent() is True
    restore_signals()


def test_the_bridge_passes_an_interrupt_on_to_the_launcher_and_waits_for_it(tmp_path):
    """桥接收到 SIGINT（叫起它的进程没了）：转给正在跑的启动器、接着等它停好。原来 Python 等 0.25 秒就把启动器直接杀掉，
    启动器从头到尾收不到 SIGINT，停不到当前读数上（第三轮审查在假硬件上复现过）。启动器那边：第一次 SIGINT 打断，之后的不理。"""
    import os
    import subprocess
    import sys

    child = ("import sys, time\nfrom nexarm_rt.backends.p2_launch import die_with_parent\ndie_with_parent()\nn = 0\n"
             "try:\n    print('ready', flush=True)\n"
             "    time.sleep(30)\nexcept KeyboardInterrupt:\n    n += 1\n"
             "t = time.time()\nwhile time.time() - t < 1.0:\n    time.sleep(0.05)\n"            # 停在当前读数那一下：第二次 SIGINT 不能打断它
             "print('held', n, flush=True)\n")
    parent = ("import os, signal, subprocess, sys, time\nfrom nexarm_rt import bridge\nassert bridge.die_with_parent()\n"
              f"p = subprocess.Popen([sys.executable, '-c', {child!r}], stdout=subprocess.PIPE, text=True)\n"
              "assert p.stdout.readline().strip() == 'ready'\n"
              "os.kill(os.getpid(), signal.SIGINT)\ntime.sleep(0.2)\nos.kill(os.getpid(), signal.SIGINT)\n"       # 两次：桥接转两次，启动器只认第一次
              "out, _ = p.communicate(timeout=20)\nprint(out.strip(), p.returncode, flush=True)\n"
              "try:\n    os.kill(os.getpid(), signal.SIGINT)\n    time.sleep(1)\n    print('no interrupt')\n"
              "except KeyboardInterrupt:\n    print('interrupted alone')\n")
    done = subprocess.run([sys.executable, "-c", parent], env={**os.environ, "PYTHONPATH": str(config.REPO / "src")}, capture_output=True, text=True, timeout=60)
    assert done.stdout.split("\n")[:2] == ["held 1 0", "interrupted alone"], (done.stdout, done.stderr[-600:])       # 没有启动器在跑时照常中断


def test_stop_file_appearing_while_the_gripper_moves_stops_it_too(tmp_path):
    """第三轮审查：停止文件在合爪、张爪途中放下去原来不起作用，夹爪接着合最多约 2.5 秒。不给 stop_file（B 组的合爪）一切照旧。"""
    from nexarm_rt.backends import p2_launch

    stop = tmp_path / "STOP"
    rec = dict(out=[], writes=[], state={})

    class Arm:
        def __init__(self):
            self.cmd, self.pos = [*PARK, OPEN], [*PARK, OPEN]
            self.port = types.SimpleNamespace(write_positions=self.write)

        def write(self, c):
            rec["writes"].append(list(c))
            self.pos = [int(v) for v in c]
            if len(rec["writes"]) == 3 and rec.get("drop"):
                stop.write_text("x")                                        # 本人这时放了停止文件

        def read(self):
            return list(self.pos)

        def follow(self, rows, monitor=None, clip=True):
            for i, row in enumerate(rows):
                self.write([int(round(v)) for v in row])
                if monitor is not None and monitor(i, self.pos):
                    return self.read(), i
            return self.read(), None

        def close(self):
            pass

    robot = types.SimpleNamespace(Arm=Arm, MotionFault=RuntimeError, traj=types.SimpleNamespace(RATE=50.0), out=lambda **kw: rec["out"].append(kw),
                                  GRIP_MAX=2100, HOLD_MAX=2050, GRIP_OPEN=1200, _quick_read=lambda arm: arm.read(),
                                  load_state=lambda: dict(rec["state"]), save_state=lambda st: rec.update(state=st))
    rec["drop"] = True
    p2_launch.rtgrip(robot, stop)
    r = rec["out"][-1]
    assert not r["ok"] and r["stopped"] == "stop_file" and len(rec["writes"]) == 4 and rec["writes"][-1][5] == r["gripper"] < 1300      # 第 4 次写 = 停在读数
    assert rec["writes"][-1][:5] == PARK and rec["state"]["grip_cmd"] == r["gripper"]
    stop.unlink()
    rec.update(writes=[], drop=False)
    p2_launch.rtgrip(robot, None)                                           # 不带停止文件：合到底（夹空），和原来一样
    assert rec["out"][-1]["ok"] and rec["out"][-1]["holding"] is False and rec["writes"][-1][5] >= 2050
    rec.update(writes=[], drop=True)
    start = Arm.__init__

    def closed(self):
        start(self)
        self.cmd, self.pos = [*PARK, 2000], [*PARK, 2000]

    Arm.__init__ = closed
    p2_launch.rtjopen(robot, stop)
    r = rec["out"][-1]
    assert not r["ok"] and r["stopped"] == "stop_file" and r["row"] == 2 and 1200 < r["gripper"] < 2000 and r["joints"] == PARK


def test_agent_workspace_has_the_brief_the_teach_table_and_an_entry_that_sets_no_hardware_switch(b, tmp_path, monkeypatch, capsys):
    import importlib.util
    import os
    import subprocess

    sp = importlib.util.spec_from_file_location("setup_agent_a", config.REPO / "scripts" / "setup_agent_a.py")
    setup = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(setup)
    dest = tmp_path / "agentA"
    # 私人目录的名单只在本机（.git/info/private-dirs）：读得对；没有名单时说出来，不静默放过
    fake = tmp_path / "checkout"
    (fake / ".git/info").mkdir(parents=True)
    with monkeypatch.context() as m:
        m.setattr(setup, "main_checkout", lambda: fake)
        assert setup.private_dirs() == []
        (fake / ".git/info/private-dirs").write_text("# 注释\n\n~/private-a\n/srv/private-b\n")
        assert [str(p) for p in setup.private_dirs()] == [str(setup.Path.home() / "private-a"), "/srv/private-b"]
    with monkeypatch.context() as m:
        m.setattr(setup, "private_dirs", lambda: [])
        assert setup.main(["--dest", str(tmp_path / "no-list")]) == 0
        assert any("私人目录名单" in w for w in json.loads(capsys.readouterr().out.strip().splitlines()[-1])["warnings"])
    monkeypatch.setattr(setup, "private_dirs", lambda: [setup.Path.home() / "private-a"])
    assert setup.main(["--dest", str(dest)]) == 0
    made = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert {"CLAUDE.md", "nxb", "data/teach_points.json", "data/pad_points.json", "data/poses.json", ".claude/settings.json"} <= set(made["files"])
    tp = json.loads((dest / "data/teach_points.json").read_text())["points"]
    assert len(tp) == 26 and set(tp[0]) == {"point", "center_px", "angle_deg", "length_px", "width_px", "hover", "grasp"} and len(tp[0]["hover"]) == 6
    assert len(json.loads((dest / "data/pad_points.json").read_text())["points"]) == 5
    poses = json.loads((dest / "data/poses.json").read_text())
    assert poses["park"] == PARK and len(poses["pad_view"]) == 5 and poses["pad_target"]["center_px"] == [391.8, 98.0]
    entry = (dest / "nxb").read_text()
    assert "RT_ALLOW_HARDWARE" not in entry and "RT_BACKEND" not in entry and os.access(dest / "nxb", os.X_OK)      # 硬件开关不写进任何脚本
    assert " -P -m nexarm_rt.bridge" in entry                                # agent 目录里的同名文件盖不住桥接进程里的标准库
    st = json.loads((dest / ".claude/settings.json").read_text())["permissions"]
    main = setup.main_checkout()
    assert "Bash(./nxb:*)" in st["allow"] and "Bash(rt:*)" in st["deny"] and "Bash(./py:*)" not in st["allow"]
    for repo in {config.REPO, main}:                                         # 从工作树建的时候主检出也要拒绝（同样的代码、全部真机记录、.venv）
        assert f"Read(//{str(repo).lstrip('/')}/**)" in st["deny"] and f"Bash(*{repo}*)" in st["deny"]
    assert "Bash(*nexarm_rt*)" in st["deny"] and "Bash(*p2_launch*)" in st["deny"] and "Bash(bash run_task.sh:*)" not in st["allow"]
    man = json.loads((dest / "MANIFEST.json").read_text())
    brief = (dest / "CLAUDE.md").read_text()
    assert "run_task.sh" in brief and man["files"]["nxb"] and man["repo"] == str(config.REPO) and bool(man["warnings"]) == (main != config.REPO)
    assert "这台机器上的 Python" in brief and str(man["python3"]["path"]) in brief and "chmod +x" in brief
    (dest / "signal.py").write_text("raise RuntimeError('shadowed')")        # 和标准库同名的文件：桥接不受影响
    # 入口真的能用：在那个目录里读一次状态（假硬件）
    done = subprocess.run(["./nxb", "state"], cwd=dest, capture_output=True, text=True, timeout=120,
                          env={k: v for k, v in os.environ.items() if k != "RT_ALLOW_HARDWARE"})
    assert json.loads(done.stdout.strip().splitlines()[-1])["joints"] == PARK, done.stderr[-400:]
    (dest / "run_task.sh").write_text("agent 写的")
    with pytest.raises(SystemExit, match="--force"):
        setup.main(["--dest", str(dest)])                                    # 不悄悄盖掉上次建的
    assert setup.main(["--dest", str(dest), "--force"]) == 0 and (dest / "run_task.sh").read_text() == "agent 写的"
    monkeypatch.setattr(setup, "make_venv", lambda d: (d / ".venv/bin").mkdir(parents=True) or (d / ".venv/bin/python"))      # 不真的联网装包
    assert setup.main(["--dest", str(dest), "--force", "--venv"]) == 0
    st = json.loads((dest / ".claude/settings.json").read_text())["permissions"]
    assert "Bash(./py:*)" in st["allow"] and ".venv/bin/python" in (dest / "py").read_text() and "`./py`" in (dest / "CLAUDE.md").read_text()
    for bad in (config.REPO / "evals" / "agentA", config.REPO.parent, main / "agentA", config.machine()["p2"]["root"] + "/agentA"):
        with pytest.raises(SystemExit, match="不能在"):
            setup.main(["--dest", str(bad)])
    # 第二轮审查：命令里只写目录名的写法（~/…、$HOME/…、../…）里没有完整路径，按名字也要拒绝；目录名里带这些名字的地方不能当 A 组目录
    from pathlib import Path

    p2_name = Path(config.machine()["p2"]["root"]).name
    for word in (main.name, p2_name, "nexarm-teleop-latency", "private-a"):
        assert f"Bash(*{word}*)" in st["deny"], word
    assert not any(r.startswith("Write(") for r in st["allow"]) and "Edit(./**)" in st["allow"]      # Write(路径) 规则不起作用（权限文档），写文件归 Edit 管
    with pytest.raises(SystemExit, match="不能带这些名字"):
        setup.main(["--dest", str(tmp_path / f"{p2_name}-copy" / "agentA")])
    # 上次 --venv 没装完留下的环境（解释器在，导不进 numpy）：不带 --venv 重建时不能把它写成"装了 numpy 和 OpenCV"
    (dest / ".venv/bin/python").write_text("#!/bin/sh\nexit 1\n")
    (dest / ".venv/bin/python").chmod(0o755)
    capsys.readouterr()
    assert setup.main(["--dest", str(dest), "--force"]) == 0
    again = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    st = json.loads((dest / ".claude/settings.json").read_text())["permissions"]
    assert again["own_python"] is None and any("导不进" in w for w in again["warnings"]) and "Bash(./py:*)" not in st["allow"]
    assert not (dest / "py").exists() and "`./py`" not in (dest / "CLAUDE.md").read_text()
    # --venv 装不上（没联网）：建了一半的环境删掉，照实说，不留给下一次
    sp2 = importlib.util.spec_from_file_location("setup_agent_a_2", config.REPO / "scripts" / "setup_agent_a.py")
    setup2 = importlib.util.module_from_spec(sp2)
    sp2.loader.exec_module(setup2)

    def offline(cmd, **kw):
        if "pip" in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        (Path(cmd[-1]) / "bin").mkdir(parents=True)
        return subprocess.CompletedProcess(cmd, 0)

    real_run = subprocess.run
    monkeypatch.setattr(setup2.subprocess, "run", offline)
    with pytest.raises(setup2.VenvFailed, match="没建成"):
        setup2.make_venv(tmp_path / "half")
    assert not (tmp_path / "half" / ".venv").exists()
    # 第三轮审查：.venv 整个没了（手删的、上面那种失败删的）以后重建，旧的 ./py 不能留着指向一个不存在的解释器
    monkeypatch.setattr(subprocess, "run", real_run)
    monkeypatch.setattr(setup, "python_has_libs", lambda exe: True)
    (dest / ".venv/bin").mkdir(parents=True, exist_ok=True)
    (dest / ".venv/bin/python").write_text("#!/bin/sh\n")
    assert setup.main(["--dest", str(dest), "--force"]) == 0 and (dest / "py").exists()
    __import__("shutil").rmtree(dest / ".venv")
    assert setup.main(["--dest", str(dest), "--force"]) == 0 and not (dest / "py").exists()
    # --force --venv 装不上：别的文件照样按"没有 ./py"重写一遍再报错，不留着上一次那份写着"有 ./py"的说明和权限配置
    (dest / ".venv/bin").mkdir(parents=True)
    (dest / ".venv/bin/python").write_text("#!/bin/sh\n")
    assert setup.main(["--dest", str(dest), "--force"]) == 0 and "`./py`" in (dest / "CLAUDE.md").read_text()

    def fails(d):
        __import__("shutil").rmtree(d / ".venv")
        raise setup.VenvFailed("A 组自己的 Python 环境没建成（没联网）")

    monkeypatch.setattr(setup, "make_venv", fails)
    capsys.readouterr()
    with pytest.raises(SystemExit, match="没建成"):
        setup.main(["--dest", str(dest), "--force", "--venv"])
    last = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    st = json.loads((dest / ".claude/settings.json").read_text())["permissions"]
    assert last["ok"] is False and not (dest / "py").exists() and "`./py`" not in (dest / "CLAUDE.md").read_text() and "Bash(./py:*)" not in st["allow"]
    # 这个仓库（和工作树）、项目一二的 Claude Code 会话记录和记忆也不给读：~/.claude/projects/<路径换成横线> 下面
    home = str(Path.home()).lstrip("/")
    enc = lambda p: __import__("re").sub(r"[^A-Za-z0-9]", "-", str(p))       # 整条路径换成横线（第四轮审查：原来只按目录名通配，别的项目名字里带这几个字的也被挡）
    p2_root = Path(config.machine()["p2"]["root"]).expanduser()
    assert f"Read(//{home}/.claude/projects/{enc(main)}*/**)" in st["deny"] and f"Read(//{home}/.claude/projects/{enc(p2_root)}*/**)" in st["deny"]
    man = json.loads((dest / "MANIFEST.json").read_text())["transcripts_denied"]
    assert str(main) in man["covered"] and all(not p.isascii() for p in man["uncovered"]) and "globs" not in man      # 路径里有汉字的不猜怎么换，列出来
    assert not any("projects" in r for r in st["deny"] if r.startswith("Bash("))          # 不把 projects 这种常见的词加进按字样拒绝的命令里
    assert 'NXB_CALLER_PID="$PPID"' in (dest / "nxb").read_text()                         # 入口把叫起它的进程号带进来


def test_the_bridge_does_not_reach_into_the_skill_layer():
    src = (config.REPO / "src/nexarm_rt/bridge.py").read_text()
    for name in ("skills", "executor", "verify", "queue", "trial", "tasklayer", "register", "strategy"):
        assert f"import {name}" not in src and f".{name} " not in src and f"from .{name}" not in src, name


# ---------- 第四轮审查（2026-12-10）----------

def test_a_command_cut_short_by_an_interrupt_is_interrupted_not_a_fault(b):
    """试验到点、叫起它的进程没了、agent 自己套的超时：桥接把中断转给启动器，启动器没来得及给结果时原来记成 fault（多算一次故障）。"""
    real = b.be._cmd

    def cut(*w, flags=(), **k):
        bridge._NOW["cut"] = True                                           # 等启动器的时候转过一次中断
        return dict(ok=False, _no_result=True, error="命令没有返回 JSON")

    b.be._cmd = cut
    res = b.grip("close")
    assert res["stopped"] == "interrupted" and "fault" not in res
    b.be._cmd = lambda *w, flags=(), **k: dict(ok=False, _no_result=True, error="命令没有返回 JSON")
    assert b.grip("close")["fault"] == "no_result"                          # 没有中断过：照旧是故障
    b.be._cmd = real


def test_sigterm_and_sighup_are_forwarded_like_sigint(tmp_path):
    """agent 给 ./nxb 套的 timeout 默认发 SIGTERM，终端关掉是 SIGHUP：原来桥接直接死掉，启动器接着走完。"""
    import os
    import subprocess
    import sys

    # 父进程读到 ready 就可能发信号，先进入捕获中断的范围再通知它。
    child = ("import time\nfrom nexarm_rt.backends.p2_launch import die_with_parent\ndie_with_parent()\n"
             "try:\n    print('ready', flush=True)\n"
             "    time.sleep(30)\n    print('ran on', flush=True)\nexcept KeyboardInterrupt:\n    print('held', flush=True)\n")
    for sig in ("SIGTERM", "SIGHUP"):
        parent = ("import os, signal, subprocess, sys\nfrom nexarm_rt import bridge\nassert bridge.die_with_parent()\n"
                  f"p = subprocess.Popen([sys.executable, '-c', {child!r}], stdout=subprocess.PIPE, text=True)\n"
                  "assert p.stdout.readline().strip() == 'ready'\n"
                  f"os.kill(os.getpid(), signal.{sig})\n"
                  "out, _ = p.communicate(timeout=20)\nprint(out.strip(), flush=True)\n")
        done = subprocess.run([sys.executable, "-c", parent], env={**os.environ, "PYTHONPATH": str(config.REPO / "src")}, capture_output=True, text=True, timeout=60)
        assert done.stdout.strip() == "held", (sig, done.stdout, done.stderr[-600:])


def test_a_command_from_a_finished_trial_or_from_outside_a_running_one_is_refused(monkeypatch, sandbox):
    """试验的记号：运行器放进脚本环境里，桥接只认现在这次试验的。上一次试验留下的进程（setsid 脱离了会话的、运行器被杀以后还活着的）
    带的是旧记号，登记撤了、clear 了、下一次试验开始了都一样被拒。"""
    import os

    lim = dict(speed=100.0, max_delta=None, unlimited=True)
    from nexarm_rt import trial

    monkeypatch.setenv(bridge.TRIAL_ENV, "ext/t01/old")
    assert bridge.gate(False, True, lim)["refused"] == "trial_over"                       # 没有登记了：那次试验已经结束
    assert bridge.gate(False, False, lim, serial=False) is None                           # 只拍照的不拦
    bridge.write_lease(dict(by="rt trial run", trial="t02", token="ext/t02/new", proc=trial._proc_id(os.getpid())))
    assert bridge.gate(False, True, lim)["refused"] == "trial_over"                       # 下一次试验在跑：旧记号照样拒
    monkeypatch.setenv(bridge.TRIAL_ENV, "ext/t02/new")
    assert bridge.gate(False, True, lim) is None                                          # 这次试验的脚本
    monkeypatch.delenv(bridge.TRIAL_ENV)
    assert bridge.gate(False, True, lim)["refused"] == "trial_running"                    # 试验在跑，不是它的脚本发的
    assert bridge.drop_lease(pid=os.getpid()) is True and bridge.gate(False, True, lim) is None


def test_setup_keeps_a_py_file_the_agent_wrote_and_names_what_transcripts_it_cannot_cover(tmp_path):
    import importlib.util
    from pathlib import Path

    sp = importlib.util.spec_from_file_location("setup_agent_a", config.REPO / "scripts" / "setup_agent_a.py")
    setup = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(setup)
    mine, theirs = tmp_path / "py", tmp_path / "py2"
    mine.write_text(f'#!/bin/sh\n{setup.PY_MARK}\nexec "x" "$@"\n')
    theirs.write_text("#!/bin/sh\necho my own helper\n")
    assert setup.py_is_ours(mine) and not setup.py_is_ours(theirs) and not setup.py_is_ours(tmp_path / "none")
    r = setup.transcript_rules([Path("/home/u/my.repo"), Path("/home/u/机械臂")])
    assert r["globs"] == ["//" + str(Path.home() / ".claude/projects").lstrip("/") + "/-home-u-my-repo*/**"]
    assert r["covered"] == ["/home/u/my.repo"] and r["uncovered"] == ["/home/u/机械臂"]      # 换不准的不猜，列出来
