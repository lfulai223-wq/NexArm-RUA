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


def _fp(length, width, hist_bin, region="start", **kw):
    h = np.zeros(144, np.float32)
    h[hist_bin] = 1.0
    return dict(center=[300.0, 200.0], angle=0.0, length=float(length), width=float(width), area=float(length * width), hist=h, region=region, **kw)


def test_a_blob_goes_to_the_registered_object_it_resembles_most():
    """两种登记过的物体尺寸相近、颜色有一半重合：一块轮廓两边都"对得上"时，只算颜色更像的那个物体的（2026-12-07 真机认错过）。"""
    a = register.build_appearance([_fp(60, 30, 3), _fp(62, 31, 3)])
    b = register.build_appearance([_fp(58, 30, 9), _fp(61, 29, 9)])
    blob = _fp(60, 30, 3)
    blob["hist"] = np.zeros(144, np.float32)
    blob["hist"][[3, 9]] = 0.4, 0.6                       # 更像 b
    assert register.match(blob, a, min_hist=0.3)["match"] and register.match(blob, b)["match"]
    assert register.claim(blob, b, [a]) is not None
    blob["hist"][[3, 9]] = 0.55, 0.45                     # 更像 a：b 不能要
    assert register.claim(blob, b, [a]) is None and register.claim(blob, a, [b]) is not None
    # 尺寸对不上的对手不算数（整块）；拆出来的一块只比颜色
    mixed = np.zeros(144, np.float32)
    mixed[[3, 9]] = 0.5, 0.5
    big = register.build_appearance([dict(_fp(200, 100, 3), hist=mixed), dict(_fp(210, 100, 3), hist=mixed)])
    blob["hist"][[3, 9]] = 0.4, 0.6                       # 和 big 的颜色 0.9，和 b 0.6；但 big 的尺寸对不上
    assert register.claim(blob, b, [big]) is not None
    assert register.claim(dict(blob), b, [big], part=True) is None


def test_size_range_uses_only_photos_from_the_same_region():
    """同一个物体在起点区和垫子上的轮廓大小能差一倍多：给了区域就只用那个区域的登记照片定范围；那个区域照片不够（< 2 张）退回全部照片。"""
    app = register.build_appearance([_fp(100, 50, 3, "start"), _fp(110, 52, 3, "start"), _fp(50, 25, 3, "pad"), _fp(52, 26, 3, "pad")])
    assert register.size_range(app, "length") == [50 * 0.6, 110 * 1.4]
    assert register.size_range(app, "length", "start") == [100 * 0.6, 110 * 1.4]
    small_one = _fp(50, 25, 3)
    assert register.match(small_one, app)["match"] and not register.match(small_one, app, region="start")["match"]
    assert register.match(small_one, app, region="pad")["match"]
    one = register.build_appearance([_fp(100, 50, 3, "start"), _fp(110, 52, 3, "start"), _fp(50, 25, 3, "pad")])
    assert register.size_range(one, "length", "pad") == register.size_range(one, "length")


def test_base_point_of_an_upright_tall_object():
    """立着的细长物体：底在长轴靠画面下方那一头、离最下端半个宽度。躺着的、不够细长的不给。数字是 2026-12-06 示范放下的瓶子。"""
    b = register.base_point(dict(center=[388.7, 87.3], angle=-90.0, length=49.0, width=22.0, pose="upright"))
    assert abs(b[0] - 388.7) < 0.1 and abs(b[1] - 100.8) < 0.1
    assert register.base_point(dict(center=[388.7, 87.3], angle=90.0, length=49.0, width=22.0, pose="upright"))[1] > 100
    assert register.base_point(dict(center=[388.7, 87.3], angle=-90.0, length=49.0, width=22.0, pose="lying")) is None
    assert register.base_point(dict(center=[388.7, 87.3], angle=-90.0, length=24.0, width=17.0, pose="upright")) is None


def test_registered_photos_are_not_taken_for_another_object():
    """库里现有物体的登记照片（每张留出来）：新的匹配不把任何一张认成别的物体。只查库数据，不碰硬件。"""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("eval_confusion", Path(__file__).resolve().parents[1] / "scripts/eval_confusion.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fps = mod.load(Path(__file__).resolve().parents[1] / "libraries")       # 仓库里真的库，不是测试用的临时库
    assert len(fps) >= 3
    res = mod.evaluate(fps)
    assert res["new"]["taken_for_another"] == 0
    assert res["new"]["found"] >= res["new"]["photos"] - 1          # 垫子上立着的瓶子只有 1 张登记照片，留出来就没有覆盖


def test_area_must_fit_the_pose_it_was_read_as():
    """整体尺寸范围是几种姿态合起来的，太宽；面积还要对得上认出的姿态（真机 12-07 22:17：药盒的一端 478 px 被当成立着的杯子）。"""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("eval_confusion", Path(__file__).resolve().parents[1] / "scripts/eval_confusion.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fps = mod.load(Path(__file__).resolve().parents[1] / "libraries")["cup"]
    app = register.build_appearance(fps)
    up = next(f for f in fps if f.get("region") == "start" and f.get("pose") == "upright")
    assert register.match(up, app, region="start")["match"]
    small = dict(up, area=up["area"] * 0.58)                            # 细长度不变（还认成立着），面积只有登记的 58%
    m = register.match(small, app, region="start")
    assert m["pose"] == "upright" and not m["pose_rivals"] and m["size_ok"] and not m["pose_size_ok"] and not m["match"]
    lo, hi = register.pose_area_range(app, "upright", "start")
    assert lo < up["area"] < hi and register.pose_area_range(app, "upright", "nowhere") is None      # 没有这个区域的照片：不查
