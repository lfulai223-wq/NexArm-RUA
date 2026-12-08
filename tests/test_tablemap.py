"""桌面高度：几个量过的点拟合平面；离量过的点太远不给。不碰硬件。"""

import json

import pytest

from nexarm_rt import config, tablemap

# 2026-12-06 真机量的 4 个桌面点（libraries/scenes/desk_v1/table_touch.jsonl 里的 center_ref 和 k）
TOUCH = [((307.5, 204.5), 0.343), ((343.25, 173.75), 0.263), ((343.25, 235.25), 0.183), ((271.75, 235.25), 0.393)]
# 另外 9 次真机"往下探碰到桌面"：位置、桌面相对抓取层的高度（= 开始高度 0.35 − 走了多少）。躺着的杯子 8 次、躺着的瓶子 1 次（runs/ 里的 rtguard 结果）
GUARD = [((345.1, 219.6), -0.161), ((336.3, 229.8), -0.241), ((334.8, 230.3), -0.199), ((340.8, 234.1), -0.150), ((338.1, 241.0), -0.173),
         ((326.8, 235.9), -0.241), ((338.8, 228.7), -0.173), ((362.2, 242.0), -0.139), ((347.6, 220.3), -0.161)]


def _write(sandbox, rows):
    p = sandbox / "lib/scenes/desk_v1/table_touch.jsonl"
    p.write_text("".join(json.dumps(dict(target=dict(center_ref=list(c)), k=k, contact=True)) + "\n" for c, k in rows))


def test_plane_from_four_touch_points_predicts_nine_independent_contacts(sandbox):
    assert tablemap.table_k("desk_v1", 340, 230) is None                 # 没量过：不给
    _write(sandbox, TOUCH)
    assert config.lib_dir() == sandbox / "lib"
    for (x, y), k in TOUCH:
        assert tablemap.table_k("desk_v1", x, y)["k"] == pytest.approx(-k, abs=0.011)
    err = [abs(tablemap.table_k("desk_v1", x, y)["k"] - k) for (x, y), k in GUARD]
    assert max(err) < 0.045 and sum(err) / len(err) < 0.03               # 最大 0.042 个 UP，约 2 mm


def test_no_answer_far_from_measured_points_or_with_too_few(sandbox):
    _write(sandbox, TOUCH)
    assert tablemap.table_k("desk_v1", 376.1, 224.7)["nearest_px"] < tablemap.COVER_PX      # 挂件示范的位置：离最近的点 34 px，给
    assert tablemap.table_k("desk_v1", 250.0, 150.0) is None and tablemap.table_k("desk_v1", 420.0, 230.0) is None
    _write(sandbox, TOUCH[:2])
    assert tablemap.table_k("desk_v1", 320, 200) is None
    _write(sandbox, [((300, 200), 0.3), ((320, 200), 0.3), ((340, 200), 0.3)])                # 三个点在一条线上：定不出平面
    assert tablemap.table_k("desk_v1", 320, 200) is None
