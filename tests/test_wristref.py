"""手腕参考画面的纯计算部分（不碰硬件、不用项目二）：做差找模板、模板匹配、标定雅可比、换算要挪多少。"""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from nexarm_rt import wristref  # noqa: E402


def scenes(seed=0):
    """一张有纹理的"桌面"，和同一张上摆了一个带条纹的椭圆（当瓶子）。"""
    rng = np.random.default_rng(seed)
    bg = cv2.GaussianBlur(rng.normal(110, 40, (480, 640)).astype(np.float32), (0, 0), 3)
    bg = np.clip((bg - bg.mean()) * 3 + 110, 0, 255).astype(np.uint8)
    empty = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
    bottle = empty.copy()
    m = np.zeros((480, 640), np.uint8)
    cv2.ellipse(m, (320, 260), (60, 90), 0, 0, 360, 255, -1)
    stripes = (np.sin(np.arange(640) / 6.0)[None, :] * 60 + 190).astype(np.uint8)
    stripes = np.repeat(stripes, 480, axis=0)
    bottle[m > 0] = np.stack([stripes] * 3, -1)[m > 0]
    return empty, bottle


def shifted(img, dx, dy):
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def test_template_is_where_the_bottle_was_added():
    empty, bottle = scenes()
    t = wristref.make_template(empty, bottle)
    assert t["ok"], t
    x, y, w, h = t["bbox"]
    assert x <= 260 and x + w >= 380 and y <= 170 and y + h >= 350        # 椭圆整个在里面
    assert w <= 320 and h <= 240                                         # 不超过画面的一半
    assert t["mask"].shape == (h, w) and abs(t["center"][0] - 320) < 3 and abs(t["center"][1] - 260) < 3
    assert wristref.make_template(empty, empty)["reason"] == "no_change"
    assert wristref.make_template(empty, 255 - empty)["reason"] == "change_too_large"


def test_match_finds_how_far_the_bottle_moved_and_scores_a_wrong_scene_low():
    empty, bottle = scenes()
    t = wristref.make_template(empty, bottle)
    for dx, dy in ((0, 0), (17.5, -9), (-60, 40), (90, 70)):
        m = wristref.match(shifted(bottle, dx, dy), bottle, t["bbox"], t["mask"])
        assert m["score"] > 0.95 and abs(m["e"][0] - dx) < 0.6 and abs(m["e"][1] - dy) < 0.6, (dx, dy, m)
    other, _ = scenes(seed=1)
    assert wristref.match(other, bottle, t["bbox"], t["mask"])["score"] < 0.5          # 画面里没有瓶子：分数低，不该挪


def test_jacobian_fit_and_the_shift_that_cancels_an_image_error():
    J = np.array([[8.0, 1.0], [-1.0, 9.0]])
    p = 4.0
    rows = [([0, 0], [0.3, -0.2])]
    for o in ([p, 0], [-p, 0], [0, 0], [0, p], [0, -p], [0, 0]):
        rows.append((o, list(J @ np.array(o, float) + np.array([0.3, -0.2]))))
    fit = wristref.fit_jacobian(rows)
    assert np.allclose(fit["J"], J, atol=1e-3) and fit["rms_px"] < 0.01 and fit["cond"] < 1.5
    e = [30.0, -25.0]
    need = wristref.needed_shift(fit["J"], e)
    assert np.allclose(J @ np.array(need) + np.array(e), 0, atol=1e-6)
    step = wristref.limit_step([9.0, 12.0], 5.0)
    assert np.isclose(np.hypot(*step), 5.0) and np.isclose(step[0] / step[1], 0.75)
    assert wristref.limit_step([1.0, 1.0], 5.0) == [1.0, 1.0]


# 2026-12-08 23:19 真机 rt capture wristref 的标定：7 下的指令（用假舵机按同样的开关重算出来的，和当晚日志里每下的 delta 一致）和读数
REAL_OFFSETS = [[0, 0], [4, 0], [-4, 0], [0, 0], [0, 4], [0, -4], [0, 0]]
REAL_TARGETS = [[1906, 1778, 1913, 2549, 1812], [1909, 1771, 1939, 2568, 1815], [1903, 1785, 1887, 2530, 1809], [1906, 1778, 1913, 2549, 1812],
                [1923, 1777, 1912, 2547, 1829], [1887, 1779, 1914, 2551, 1793], [1906, 1778, 1913, 2549, 1812]]
REAL_READINGS = [[1902, 1776, 1901, 2553, 1808], [1902, 1769, 1924, 2564, 1809], [1906, 1766, 1885, 2535, 1808], [1906, 1764, 1898, 2544, 1808],
                 [1920, 1762, 1896, 2544, 1828], [1891, 1760, 1894, 2544, 1796], [1904, 1758, 1894, 2544, 1808]]


def test_actual_offsets_split_the_tracking_error_into_a_shift_and_what_a_shift_cannot_explain():
    """读数 − 指令：能用平移解释的部分算进实际偏移量，解释不了的（肩关节单独往下沉）单列出来，不混进标定。"""
    M = np.array([[0.75, 4.25], [-1.75, -0.25], [6.5, -0.25], [4.75, -0.5]])      # 计数 / 基准像素（真机那一片的量级）
    O = np.array(REAL_OFFSETS, float)
    T = np.round(np.array([1906, 1778, 1913, 2549]) + O @ M.T)
    lag = np.array([[0.5, -0.3], [-1.0, 0.2], [0.8, 0.6], [-0.4, -1.1], [0.3, 0.9], [-0.6, -0.2], [0.2, 0.4]])  # 平移方向上没走到的
    sag = np.array([0, -3, -6, -9, -12, -15, -18], float)                                                         # 肩关节每下沉 3
    R = np.round(T + lag @ M.T + np.outer(sag, [0, 1, 0, 0]))
    got = wristref.actual_offsets(O, np.hstack([T, T[:, :1]]), np.hstack([R, R[:, :1]]))
    assert np.allclose(got["M"], M, atol=0.3)
    # 肩关节单独沉下去的那部分有一点会被当成平移（肩关节在 M 里也有分量），大部分留在平面外
    assert np.allclose(got["actual"], O + lag, atol=1.6)
    assert got["off_plane"][6][1] < -14 and abs(got["off_plane"][0][1]) < 2
    assert got["err"][6][1] == R[6][1] - T[6][1]


def test_on_the_real_calibration_the_shoulder_sank_out_of_the_shifting_plane():
    """当晚的数：三次回到同一个指令，肩关节一次比一次低；这部分不是平移，按读数也换算不进去。"""
    got = wristref.actual_offsets(REAL_OFFSETS, REAL_TARGETS, REAL_READINGS)
    k, j, v = wristref.worst_joint(enumerate(got["off_plane"]))
    assert wristref.JOINT_NAMES[j] == "肩关节" and v < -20 and k == 6
    assert [got["err"][k][1] for k in (0, 3, 6)] == [-2, -14, -20]
    with pytest.raises(ValueError):
        wristref.actual_offsets([[0, 0], [1, 0], [2, 0]], REAL_TARGETS[:3], REAL_READINGS[:3])     # 只在一个方向上挪过：拟合不出


def test_followed_says_how_much_of_a_commanded_step_the_arm_actually_made():
    assert wristref.followed([100, 200, 300, 400], [100, 200, 300, 400], [110, 200, 320, 400], [110, 200, 320, 400]) == 1.0
    assert wristref.followed([100, 200, 300, 400], [100, 200, 300, 400], [110, 200, 320, 400], [102, 200, 304, 400]) == 0.2
    assert wristref.followed([100, 200, 300, 400], [100, 200, 300, 400], [100, 200, 300, 400], [101, 200, 300, 400]) is None
