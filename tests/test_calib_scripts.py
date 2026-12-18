"""scripts/fk_check.py、scripts/tracking_error.py：只读的离线分析脚本（自建模 / 自校准方向，2026-12-18）。

不碰硬件、不读项目一和项目二：正运动学只核对固件零位这一组数，跟踪误差用临时目录里造的日志。
"""
import importlib.util
import json

import numpy as np

from nexarm_rt import config


def _load(name):
    spec = importlib.util.spec_from_file_location(name, config.REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fk = _load("fk_check")
te = _load("tracking_error")
PARK = [1192, 1680, 2485, 2824, 1525]


def test_the_firmware_home_counts_land_on_the_vendor_home_position():
    xyz, pitch = fk.tcp(fk.HOME_COUNTS)
    assert np.linalg.norm(xyz - np.array(fk.HOME_TARGET[:3])) < 1.0      # 商家指令 (200, 0, 200)，一个计数约 0.4 mm
    assert abs(pitch - fk.HOME_TARGET[3]) < 0.5


def test_base_rotation_keeps_reach_and_height_and_left_is_positive():
    c = np.array(fk.HOME_COUNTS, float)
    left = c.copy()
    left[0] -= 1024                                                       # 商家约定：计数减小是往左转（1013 约是左 90°）
    a, b = fk.tcp(c)[0], fk.tcp(left)[0]
    assert abs(b[0]) < 1e-6 and b[1] > 0 and abs(b[1] - a[0]) < 1e-6 and abs(b[2] - a[2]) < 1e-9


def test_the_jacobian_matches_a_one_count_step():
    c = np.array([2002, 1654, 1650, 2191], float)
    J = fk.jacobian(c)
    assert J.shape == (3, 4)
    for j in range(4):
        d = np.zeros(4)
        d[j] = 1
        assert np.allclose(fk.tcp(c + d)[0] - fk.tcp(c)[0], J[:, j], atol=1e-3)
    assert J[2, 1] > 0.2                                                  # 抓取姿势上肩关节加计数是抬高


def test_plane_fit_reports_tilt_and_leaves_no_residual_on_a_plane():
    xy = np.array([[x, y] for x in (150, 200, 250) for y in (-50, 0, 50)], float)
    p = np.c_[xy, 5 + np.tan(np.radians(3.0)) * xy[:, 0]]
    r = fk.plane(p)
    assert abs(r["tilt_deg"] - 3.0) < 1e-6 and r["rms"] < 1e-6 and r["loo_max"] < 1e-6


def test_a_missing_vendor_folder_is_reported_not_raised(tmp_path):
    r = fk.firmware_check(tmp_path)
    assert r["links"]["found"] is None and r["home"]["found"] is None


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _held(t, word, reading, last, age=1.0):
    return dict(t=t, word=word, used=True, reading=[*reading, 1200], last=[*last, 1200], sent=list(last), age=age, far=0, push={}, released=[])


def test_hold_rows_tell_reached_targets_from_reset_targets_and_skip_fake_hardware(tmp_path):
    target = [2000, 1700, 1650, 2300, 1500]
    low = [2000, 1690, 1650, 2300, 1500]
    _write(tmp_path / "r1" / "p2" / "arm_hold.jsonl", [
        dict(t=100.0, word="rtstate", used=False, why="too_old", reading=[1190, 1678, 2458, 2823, 1526, 1200]),   # 没保持：目标重设成读数
        _held(101.0, "hover", [1190, 1673, 2454, 2823, 1526], [1190, 1678, 2458, 2823, 1526]),                   # 重设以后又沉了一点
        _held(106.0, "descend", low, target, age=0.5),                                                           # hover 走到了新目标，肩低 10
        _held(108.0, "rtstate", low, target, age=2.0),                                                           # 同一条指令再看一次，没变
    ])
    _write(tmp_path / "sim" / "p2" / "arm_hold.jsonl", [_held(50.0, "hover", target, target)])
    (tmp_path / "sim" / "p2" / "fake_pose.json").write_text("{}")
    rows, meta = te.hold_rows(tmp_path)
    assert meta == dict(files=1, not_held={"too_old": 1})
    assert [(r["origin"], r["after"], r["repeat"]) for r in rows] == [("reset", "rtstate", 0), ("moved", "hover", 0), ("moved", "hover", 1)]

    s = te.static_report(rows, PARK, fk)
    assert s["reset"]["n"] == 1 and s["reset"]["肩"]["median"] == -5 and s["reset"]["肘"]["median"] == -4
    assert s["moved_elsewhere"]["n"] == 1 and s["moved_elsewhere"]["肩"]["median"] == -10
    assert s["moved_after"]["hover"]["n"] == 1 and s["moved_after"]["descend"]["n"] == 0
    assert s["moved_elsewhere"]["指尖_mm"]["dz_median"] < 0                # 肩低了，名义模型算出来指尖也低
    assert s["creep"]["0-5s"]["n"] == 1 and s["creep"]["0-5s"]["肩"]["mean"] == 0


def test_a_command_written_before_the_previous_row_is_not_attributed_to_it(tmp_path):
    a, b = [2000, 1700, 1650, 2300, 1500], [2100, 1700, 1650, 2300, 1500]
    _write(tmp_path / "r1" / "p2" / "arm_hold.jsonl", [_held(100.0, "hover", a, a), _held(200.0, "descend", b, b, age=150.0)])   # 中间少了一行日志
    rows, _ = te.hold_rows(tmp_path)
    assert (rows[1]["origin"], rows[1]["after"]) == ("moved", "?")


def test_moving_report_reads_lag_faults_and_park_arrival_from_real_command_logs(tmp_path):
    _write(tmp_path / "r1" / "p2" / "commands.jsonl", [
        dict(t=10.0, words=["hover"], result=dict(ok=True, at="hover", max_lag=40)),
        dict(t=11.0, words=["carry", "--to", "pad"], result=dict(ok=False, fault="tracking", joint=1, lag=236)),
        dict(t=12.0, words=["park"], result=dict(ok=True, at="park", joints=[1194, 1678, 2458, 2823, 1526, 1200])),
        dict(t=13.0, words=["park"], result=dict(ok=True, at="park", joints=[1719, 1841, 2246, 2820, 1525, 1200])),     # 旧的停靠位：不比
        dict(t=14.0, words=["rtstate"], result=None),
    ])
    _write(tmp_path / "sim" / "p2" / "commands.jsonl", [dict(t=1.0, words=["hover"], result=dict(ok=True, max_lag=999))])
    (tmp_path / "sim" / "p2" / "fake_servo_cmd.json").write_text("{}")
    m = te.moving_report(tmp_path, PARK)
    assert m["files"] == 1 and m["max_lag"]["hover"]["n"] == 1 and m["max_lag"]["hover"]["abs_max"] == 40
    assert [(f["word"], f["joint"], f["lag"]) for f in m["tracking_faults"]] == [("carry", 2, 236)]
    assert m["park_arrival"]["n"] == 1 and m["park_arrival"]["肘"]["median"] == -27


def test_report_on_an_empty_runs_folder_says_so(tmp_path, capsys):
    r = te.report(tmp_path)
    assert r["static"] == dict(n=0) and r["moving"]["files"] == 0
    te.show(r)
    assert "没有数据" in capsys.readouterr().out
