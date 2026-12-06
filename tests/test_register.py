"""登记的视觉部分，用合成图片：一张"桌面"，上面画不同颜色、不同大小的长方块。"""

import cv2
import numpy as np

from nexarm_rt import register


def table() -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.clip(np.full((register.H, register.W, 3), (120, 170, 210), np.int16) + rng.integers(-4, 5, (register.H, register.W, 3)), 0, 255).astype(np.uint8)


def put(img, center, size, angle, color):
    out = img.copy()
    box = cv2.boxPoints((center, size, angle)).astype(np.int32)
    cv2.fillPoly(out, [box], color)
    return out


BLUE, RED = (200, 120, 40), (40, 40, 200)


def test_footprint_geometry():
    c = register.candidates(put(table(), (300, 200), (90, 30), 25, BLUE), table())
    assert len(c) == 1
    f = c[0]
    assert abs(f["center"][0] - 300) < 2 and abs(f["center"][1] - 200) < 2
    assert abs(f["length"] - 90) < 5 and abs(f["width"] - 30) < 5 and abs(f["angle"] - 25) < 3


def test_background_from_photos_of_the_object_itself():
    shots = [put(table(), (150 + 80 * k, 100 + 40 * k), (90, 30), 30 * k, BLUE) for k in range(5)]
    bg = register.background(shots)
    assert len(register.candidates(shots[2], bg)) == 1 and not register.candidates(table(), bg)


def test_register_three_then_locate_among_distractors():
    empty = table()
    reg = [register.candidates(put(empty, (200 + 60 * k, 150 + 30 * k), (90, 30), 40 * k, BLUE), empty)[0] for k in range(3)]
    app = register.build_appearance(reg)
    scene = put(put(empty, (450, 250), (90, 30), 70, BLUE), (150, 100), (130, 80), 10, (30, 30, 30))    # 药盒 + 一块更大的"手臂影子"
    assert register.candidates(scene, empty)[0]["area"] > 5000                                         # 最大的一块不是它
    got = register.locate(scene, empty, app)
    assert got is not None and abs(got["center"][0] - 450) < 3 and abs(got["center"][1] - 250) < 3
    # 另一种物体：大小差不多但颜色不同，或颜色相同但形状不同，都不该被认成它
    assert register.locate(put(empty, (300, 200), (90, 30), 0, RED), empty, app) is None
    assert register.locate(put(empty, (300, 200), (45, 40), 0, BLUE), empty, app) is None
    assert register.locate(empty, empty, app) is None
