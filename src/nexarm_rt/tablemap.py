"""桌面在哪：起点区里一个位置的桌面，比项目二手教的抓取层低多少个 UP。

数据是 `rt capture touch` 量的桌面点（libraries/scenes/<场景>/table_touch.jsonl：在一个位置的抓取位一步步往下，指尖碰到桌面时走了多少）。
几个点拟合成一个平面 k(x, y)，x、y 是支架相机基准画面的像素。和 library.py 一层，不 import 上层。

2026-12-07 核对：4 个点（12-06 量的）拟合的平面，对另外 9 次真机"往下探碰到桌面"的记录（躺着的杯子 8 次、躺着的瓶子 1 次，位置都在这 4 个点
附近 25 px 以内）最大差 0.042 个 UP（约 2 mm）。量法不同（那 9 次是连续下探），所以这是两种量法之间的差，不只是平面的误差。
只对量这些点时的相机位置和手教表有效；相机被碰动、重新手教之后要重量。
"""
from __future__ import annotations

import json

from . import config

COVER_PX = 40.0        # 离最近的桌面点超过这么多像素就不给（量的点之间隔约 70 px，取一半多一点；外推更远没有核对过）
MIN_POINTS = 3


def points(scene_id: str) -> list[tuple[float, float, float]]:
    """(x, y, k)：k 是桌面相对抓取层的高度，单位 UP，往下为负。只收碰到了的点；k 取"指令 ≈ 读数"的那个位置，不取触发时的指令。"""
    p = config.lib_dir() / "scenes" / scene_id / "table_touch.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("contact") and r.get("k") is not None and (r.get("target") or {}).get("center_ref"):
            x, y = r["target"]["center_ref"]
            out.append((float(x), float(y), -float(r["k"])))
    return out


def plane(pts: list[tuple[float, float, float]]):
    """最小二乘平面 k = a·x + b·y + c。点不够或者几乎在一条线上返回 None。"""
    import numpy as np

    if len(pts) < MIN_POINTS:
        return None
    P = np.asarray(pts, float)
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    if np.linalg.matrix_rank(A - [A[:, 0].mean(), A[:, 1].mean(), 0.0], tol=1.0) < 3:
        return None
    coef, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    return [float(v) for v in coef]


def table_k(scene_id: str, x: float, y: float) -> dict | None:
    """这个位置的桌面高度（相对抓取层，UP）。没有数据、点不够、或者离量过的点太远：None（调用方不许自己猜）。"""
    pts = points(scene_id)
    coef = plane(pts)
    if coef is None:
        return None
    nearest = min(((px - x) ** 2 + (py - y) ** 2) ** 0.5 for px, py, _ in pts)
    if nearest > COVER_PX:
        return None
    return dict(k=round(coef[0] * x + coef[1] * y + coef[2], 3), nearest_px=round(nearest, 1), n_points=len(pts))
