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
