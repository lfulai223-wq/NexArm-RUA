"""落点修正（2026-12-12）的纯计算部分：场景库的落点误差场、合爪方向、阈值、精确解、截断。不碰硬件；用到项目二手教表的只读它的文件。

数字都对着 2026-12-12 的离线分析（docs/roadmap.md 2026-12-12 落点修正一节）：after-12-06 线性场，n = 49。
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from nexarm_rt import config, library
from nexarm_rt.backends.p2 import P2Backend
from nexarm_rt.backends.p2_launch import LANDING_P2_FILES, _landing_field_problem, closing_axis, landing_at, landing_shift

FIELD = config.REPO / "libraries/scenes/desk_v1/landing_field.json"
P2 = Path(config.machine()["p2"]["root"]).expanduser()
CELLS = dict(B=(339.6, 238.5), C=(310.6, 154.3), D=(244.8, 244.8))
D_AIMS = ((246.1, 240.1), (247.1, 230.1))          # 12-12 16:03、03:13 立着的瓶子在 D 格瞄的点（都没夹住）
CLIP = 20.0                                         # 项目二的 ALIGN_TOTAL_MAX


def field() -> dict:
    return json.loads(FIELD.read_text())


def n_of(a_deg: float) -> np.ndarray:
    a = np.radians(a_deg)
    return np.array([-np.sin(a), np.cos(a)])


N_BOTTLE = n_of(31.2)        # 手腕固定在 底座 − 94 计数时的合爪方向（下面 test_wrist_rel_of_the_bottle_* 从手教表反查）


def p2_grasp_map():
    if not (P2 / "agent/grasp_map.py").exists():
        pytest.skip("这台机器上没有项目二")
    sys.dont_write_bytecode = True                  # 不在项目二目录里留 __pycache__
    spec = importlib.util.spec_from_file_location("p2_grasp_map_test", P2 / "agent/grasp_map.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_field_file_is_the_analysis_fit_and_well_formed():
    F = field()
    assert _landing_field_problem(F) is None
    assert np.allclose(F["wx"], [-0.801, -8.252, 0.234], atol=0.05) and np.allclose(F["wy"], [-2.674, 4.999, -4.891], atol=0.05), F
    assert F["n"] == 49 and abs(F["rms_px"] - 4.6) < 0.1 and F["norm"] == [310.0, 60.0, 200.0, 50.0]
    assert (F["threshold_px"], F["clip_px"], F["iterations"]) == (8.0, 20.0, 5)
    assert F["window"] == {"since": "2026-12-06T00:00", "until": "2026-12-12T16:41"}
    for bad in ({**F, "wx": [1, 2]}, {**F, "iterations": 0}, {**F, "iterations": 99}, {**F, "clip_px": 0}, {**F, "threshold_px": -1},
                {**F, "norm": [310, 0, 200, 50]}, {k: v for k, v in F.items() if k != "p2_sha256"}, [], {**F, "wy": [1, 2, float("nan")]}):
        assert _landing_field_problem(bad), bad


@pytest.mark.skipif(not P2.exists(), reason="这台机器上没有项目二")
def test_field_matches_the_teach_table_project_two_has_now():
    """场跟着项目二的手教表和 grasp_map.py 走：哈希对不上时启动器拒绝（landing_field_stale）。这里先报出来，不等上了真机才发现。"""
    F = field()
    assert set(F["p2_sha256"]) == set(LANDING_P2_FILES)
    for name in LANDING_P2_FILES:
        assert F["p2_sha256"][name] == hashlib.sha256((P2 / name).read_bytes()).hexdigest(), f"{name} 改过：重拟 scripts/fit_landing_field.py --write"


def test_field_values_at_the_cells():
    F = field()
    want = dict(B=(-4.7, -4.0), C=(-1.1, 1.8), D=(8.4, -12.5))
    for name, xy in CELLS.items():
        assert np.allclose(landing_at(F, xy), want[name], atol=0.1), (name, landing_at(F, xy))
    assert abs(landing_at(F, CELLS["D"]) @ N_BOTTLE + 15.0) < 0.2           # D 格几乎全在瓶子的合爪方向上


def test_wrist_rel_of_the_bottle_maps_to_a_closing_axis_of_31_degrees():
    G = p2_grasp_map()
    gm = G.GraspMap(G.load())
    n, a = closing_axis(gm, 77.0, -94, G.CPD)                 # 手腕固定时不看轮廓朝向
    assert abs(a - 31.0) <= 1.0 and np.allclose(n, (-0.515, 0.857), atol=0.02), (a, n)
    assert abs((gm.wrist_rel(a) * G.CPD + 94 + 1024) % 2048 - 1024) < 2      # 反查回去确实是 −94 计数（夹爪对称：差 2048 计数 = 180° 一样）
    n2, a2 = closing_axis(gm, 62.4)                             # 杯子：按轮廓朝向
    assert a2 == 62.4 and np.allclose(n2, n_of(62.4))


@pytest.mark.parametrize("xy, n", [
    (CELLS["B"], N_BOTTLE), (CELLS["C"], N_BOTTLE), ((351.8, 223.5), N_BOTTLE), ((345.8, 226.6), N_BOTTLE), ((310.6, 162.7), N_BOTTLE),
    (CELLS["B"], n_of(82.0)), ((346.5, 233.0), n_of(82.0)), ((326.8, 150.7), n_of(81.6)), ((325.2, 150.6), n_of(81.1)), (CELLS["C"], n_of(81.6))])
def test_threshold_leaves_cells_b_and_c_exactly_as_tested_today(xy, n):
    """B、C 格（瓶子、杯子今天都夹住过）：|L·n| 不到 8 px，一点不挪。"""
    s = landing_shift(field(), xy, n, CLIP)
    assert s["applied"] is False and s["shift"] == [0.0, 0.0] and abs(s["e"]) < 8, s


@pytest.mark.parametrize("xy, n, want", [(D_AIMS[0], N_BOTTLE, 16.9), (D_AIMS[1], N_BOTTLE, 15.7), (CELLS["D"], N_BOTTLE, 17.6),
                                         ((249.0, 239.9), n_of(62.4), None)])
def test_exact_solve_at_cell_d(xy, n, want):
    """D 格：沿合爪方向解 q = p − (L(q)·n) n。一次算（只看 p 点）会少约 2 px；解完以后按场算沿 n 不再差。"""
    F = field()
    s = landing_shift(F, xy, n, CLIP)
    shift = np.array(s["shift"])
    one_shot = abs(landing_at(F, xy) @ n)
    assert s["applied"] and not s["clipped"] and s["iterations"] <= 5 and abs(s["residual_px"]) < 0.05, s
    assert np.allclose(shift, (shift @ n) * n, atol=0.02) and shift @ n > 0           # 只沿 n 挪，方向和 L·n 相反
    assert s["shift_px"] > one_shot + 1.5, (s["shift_px"], one_shot)
    if want is not None:
        assert abs(s["shift_px"] - want) < 0.3, s


def test_shift_is_clipped_and_says_so():
    F = field()
    s = landing_shift(dict(F, clip_px=10.0), CELLS["D"], N_BOTTLE, CLIP)
    assert s["clipped"] and s["shift_px"] == 10.0 and abs(np.hypot(*s["shift"]) - 10.0) < 0.02 and s["unclipped_px"] > 17, s
    big = dict(F, wx=[3 * v for v in F["wx"]], wy=[3 * v for v in F["wy"]], clip_px=50.0)       # 场文件写的上限比项目二的 20 大：按 20 截
    s = landing_shift(big, CELLS["D"], N_BOTTLE, CLIP)
    assert s["clipped"] and s["clip_px"] == CLIP and abs(np.hypot(*s["shift"]) - CLIP) < 0.02, s
    assert landing_shift(F, CELLS["D"], N_BOTTLE, CLIP)["clipped"] is False


def test_the_shift_moves_the_cap_back_toward_the_centre_in_the_wrist_camera():
    """物理方向（不是拿场自己验场）：瓶子拍参考时试挪量出的雅可比（ref.json，手腕画面 x 是两指合拢的方向）
    第一行 e_x ≈ 0.037 dx − 6.72 dy。D 格悬停照片里瓶盖在中心右边约 +125 px（偏向一根手指），修正要让它往左：J_row · shift < 0。"""
    ref = json.loads((config.REPO / "libraries/objects/toner/wrist_ref/upright/ref.json").read_text())
    J_row = np.array(ref["jacobian"]["J"][0])
    assert np.allclose(J_row, [0.037, -6.723], atol=0.01)
    for xy in (*D_AIMS, CELLS["D"]):
        s = landing_shift(field(), xy, N_BOTTLE, CLIP)
        assert s["applied"] and J_row @ np.array(s["shift"]) < -60, (xy, s, J_row @ np.array(s["shift"]))


def test_only_the_upright_cup_and_bottle_opt_in():
    """物体库里只有立着的杯子和瓶子写了 aim_correct（躺着的、药盒、挂件、物体本身都不写）；写的值适配器都认。
    2026-12-18 起这两处也是规则 upright_landing_correct 给的（tests/test_strategy.py 核对两边一致）；新物体由 rt capture fit 按 tall_landing_correct 写在顶层，
    库里现有的四件不是 fit 建的，顶层没有。"""
    seen = []
    for oid in library.list_ids("objects"):
        od = library.obj(oid)
        assert "aim_correct" not in od, oid
        for pose, var in (od.get("poses") or {}).items():
            v = (var or {}).get("aim_correct")
            P2Backend.aim_correct_ok(v)
            if v is not None:
                seen.append((oid, pose, v))
    assert sorted(seen) == [("cup", "upright", "landing_field"), ("toner", "upright", "landing_field")], seen
    for bad in ("landing", True, 1, "LANDING_FIELD"):
        with pytest.raises(ValueError):
            P2Backend.aim_correct_ok(bad)
