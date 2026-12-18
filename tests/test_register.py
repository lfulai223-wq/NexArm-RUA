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


# ---- 细长物体被做差切成几段（2026-12-13 筷子，见 register.merge_collinear）----
WOOD = (60, 110, 170)


def _stick(img, center, length, angle, gap=0, gap_at=0.6, offset=0.0, bend=0.0):
    """画一根 length × 7 的"筷子"。gap > 0：在 gap_at 处留一截桌面色（做差看不出来），切成两段；
    offset：第二段沿法向平移这么多像素；bend：第二段多转这么多度。"""
    u = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    n = np.array([-u[1], u[0]])
    c = np.asarray(center, float)
    if not gap:
        return put(img, tuple(c), (length, 7), angle, WOOD)
    l1 = length * gap_at - gap / 2
    l2 = length - l1 - gap
    a = c - u * length / 2 + u * l1 / 2
    b = c + u * length / 2 - u * l2 / 2 + n * offset
    return put(put(img, tuple(a), (l1, 7), angle, WOOD), tuple(b), (l2, 7), angle + bend, WOOD)


def _stick_app(empty):
    reg = [register.candidates(_stick(empty, (220 + 60 * k, 160 + 20 * k), 190, -15 + 10 * k), empty)[0] for k in range(3)]
    return register.build_appearance(reg)


def test_a_thin_object_split_in_two_is_put_back_together():
    empty = table()
    app = _stick_app(empty)
    assert register.is_thin(app)
    scene = _stick(empty, (320, 240), 190, -13, gap=25)
    assert len(register.candidates(scene, empty)) == 2 and register.locate(scene, empty, app, split=False) is None
    got = register.locate(scene, empty, app)
    assert got is not None and got.get("merged") == 2
    assert abs(got["center"][0] - 320) < 4 and abs(got["center"][1] - 240) < 4 and abs(got["angle"] + 13) < 3
    assert abs(got["length"] - 190) < 6 and got["width"] < 12


def test_pieces_that_are_not_on_one_line_are_not_merged():
    empty = table()
    app = _stick_app(empty)
    for kw in (dict(offset=10), dict(bend=25), dict(gap=80)):                 # 错开一根筷子宽、拐弯、隔得太远
        scene = _stick(empty, (320, 240), 190, -13, **{"gap": 25, **kw})
        assert register.merge_collinear(register.candidates(scene, empty)) == [], kw
        assert register.locate(scene, empty, app) is None, kw


def test_only_thin_registered_objects_get_merged():
    empty = table()
    reg = [register.candidates(put(empty, (200 + 60 * k, 150 + 30 * k), (90, 30), 40 * k, BLUE), empty)[0] for k in range(3)]
    app = register.build_appearance(reg)
    assert not register.is_thin(app)
    two = put(put(empty, (280, 200), (45, 30), 0, BLUE), (345, 200), (45, 30), 0, BLUE)   # 一个方块被切成两半：不拼
    assert register.locate(two, empty, app) is None
    assert register.merge_collinear(register.candidates(two, empty)) == []           # 粗的块根本不参加


def _thin_line(img, center, length, angle, px=2, color=WOOD):
    u = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))]) * length / 2
    c = np.asarray(center, float)
    out = img.copy()
    cv2.line(out, tuple(int(v) for v in c - u), tuple(int(v) for v in c + u), color, px, cv2.LINE_AA)
    return out


def test_a_thin_object_seen_as_a_hairline_is_found_without_the_opening():
    """2026-12-13 21:31 真机：筷子斜着摆，做差只剩 1–3 px 宽的线，5×5 开运算把它整条抹掉，两次都没找到。"""
    empty = table()
    app = _stick_app(empty)
    scene = _thin_line(empty, (330, 235), 178, 54)
    assert register.candidates(scene, empty) == []                              # 原来的做差：什么都没有
    got = register.locate(scene, empty, app)
    assert got is not None and got.get("thin")
    assert abs(got["center"][0] - 330) < 3 and abs(got["center"][1] - 235) < 3 and abs(got["angle"] - 54) < 3
    assert register.locate(scene, empty, app, split=False) is None                  # 放完复查（只认整块）不走细线退路：宁可漏，不让队列再去抓一次
    # 颜色不对、太短、或者登记的不是细长物体：都不认
    assert register.locate(_thin_line(empty, (330, 235), 178, 54, color=(200, 60, 40)), empty, app) is None
    assert register.locate(_thin_line(empty, (330, 235), 40, 54), empty, app) is None
    box = register.build_appearance([register.candidates(put(empty, (200 + 60 * k, 150 + 30 * k), (90, 30), 40 * k, WOOD), empty)[0] for k in range(3)])
    assert register.locate(scene, empty, box) is None


def _inside(x0, x1, y0, y1):
    """测试用的区域范围（相机像素就是基准像素）：和 register.in_bounds 同一个判断。"""
    return lambda c, margin: register.in_bounds(c, dict(x=[x0, x1], y=[y0, y1]), margin)


def test_a_match_outside_the_region_does_not_hide_a_hairline_inside_it():
    """2026-12-13 复查：垫子边那一条（整块、在区域外）先被挑中，后面的细线退路就不跑了，斜着的筷子照样 not_found。"""
    empty = table()
    app = _stick_app(empty)
    scene = _stick(_thin_line(empty, (330, 235), 178, 54), (330, 110), 150, 3)         # 区域外一整根（做差看得见的粗线）+ 区域里一根细线
    inside = _inside(236, 379, 143, 266)
    assert register.locate(scene, empty, app)["center"][1] < 120                       # 不给范围：挑中区域外那根，细线退路没跑
    got = register.locate(scene, empty, app, inside=inside)
    assert got is not None and got.get("thin") and abs(got["center"][1] - 235) < 3


def test_the_hairline_fallback_wants_its_centre_inside_the_region_proper():
    """细线中心落在区域外扩的那 10 px 里不算（复查：垫子边挪几个像素就落在这一圈）；整块照旧按外扩算。"""
    empty = table()
    app = _stick_app(empty)
    hair = _thin_line(empty, (330, 137), 178, 54)                                      # 中心 y = 137：在 143 往外 10 px 以内
    assert register.locate(hair, empty, app, inside=_inside(236, 379, 143, 266)) is None
    assert register.locate(hair, empty, app, inside=_inside(236, 379, 130, 266)) is not None
    whole = _stick(empty, (330, 137), 190, 5)
    assert register.locate(whole, empty, app, inside=_inside(236, 379, 143, 266)) is not None


def test_merging_a_dashed_row_stays_cheap():
    """复查：一排虚线似的短段，组合数随段数指数增长（16 段 6724 组）。只看最长的几段。"""
    import time

    empty = table()
    img = empty
    for k in range(16):
        img = put(img, (60 + 32 * k, 200), (22, 9), 0, WOOD)
    cands = register.candidates(img, empty)
    assert len(cands) >= 12
    t = time.time()
    register.merge_collinear(cands)
    assert time.time() - t < 0.5


def test_fragments_next_to_the_chosen_blob_are_reported():
    """登记时的碎块提醒（本人 2026-12-18 定）：选中的那一块旁边 12 像素以内还有别的变化块就报出来——哪怕它小到不算候选（N01 的瓶盖 93 像素）。
    离得远的、选中的那一块自己不报。"""
    empty = table()
    img = empty.copy()
    cv2.rectangle(img, (300, 180), (322, 202), (250, 250, 250), -1)           # 瓶身：够大，是候选
    cv2.rectangle(img, (335, 186), (344, 195), (250, 250, 250), -1)           # 瓶盖：隔 13 像素，面积不到 AREA 的下限
    cv2.rectangle(img, (420, 120), (428, 128), (250, 250, 250), -1)           # 远处的另一小块：不报
    cands = register.candidates(img, empty)
    assert len(cands) == 1 and cands[0]["area"] >= register.AREA[0]           # 小的两块都不是候选
    frags = register.fragments_near(img, empty, cands[0]["contour"])
    assert len(frags) == 1 and frags[0]["area"] < register.AREA[0], frags
    assert abs(frags[0]["center"][0] - 339.5) < 3 and abs(frags[0]["center"][1] - 190.5) < 3, frags
    alone = empty.copy()
    cv2.rectangle(alone, (300, 180), (322, 202), (250, 250, 250), -1)
    assert register.fragments_near(alone, empty, register.candidates(alone, empty)[0]["contour"]) == []
    # 隔得更近的（这里 8 像素）做差的闭运算已经并成一块，不是碎块：登记进去的就是整个物体
    close = empty.copy()
    cv2.rectangle(close, (300, 180), (322, 202), (250, 250, 250), -1)
    cv2.rectangle(close, (330, 186), (339, 195), (250, 250, 250), -1)
    one = register.candidates(close, empty)
    assert len(one) == 1 and one[0]["length"] > 35 and register.fragments_near(close, empty, one[0]["contour"]) == []

