"""手腕相机读"物体左右两边在哪"：从登记时的一两张近照学颜色和宽度，之后在标尺那一行找它。

抓取的通用规则是项目二已有的那条：两根手指内沿到物体边缘都留出至少 gap_ok 个像素就可以下降（robot.py 的 GAP_OK）。
规则本身和物体无关；和物体有关的只有"边缘在哪"。项目二的读法只认药盒的蓝色印刷和固定宽度，这里把它推广成
"登记时学到的颜色 + 登记时量到的宽度"。只依赖 numpy 和 OpenCV，输入是拍好的图片。
"""

from __future__ import annotations

import cv2
import numpy as np

BINS = (12, 6, 4)                 # 色调、饱和度、亮度各分几档
BAND = 20                         # 标尺行上下各取多少行
WIDTH_SLACK = 10                  # 运行时宽度允许比登记时差多少像素
MIN_CONTRAST = 0.15               # 区间内外"像物体"的程度至少差这么多，否则说读不出


def _bins(band: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV).astype(np.int32)
    h = hsv[..., 0] * BINS[0] // 180
    s = hsv[..., 1] * BINS[1] // 256
    v = hsv[..., 2] * BINS[2] // 256
    return (h * BINS[1] + s) * BINS[2] + v


def learn(samples: list[tuple[np.ndarray, float, float]], geom: dict) -> dict:
    """samples：[(手腕照片, 左边缘, 右边缘)]，边缘是标尺行上的像素，登记时由人（或看图的模型）标一次。"""
    n = BINS[0] * BINS[1] * BINS[2]
    obj, bg = np.ones(n), np.ones(n)          # 加一平滑
    y, fl, fr = geom["ruler_y"], geom["finger_left"], geom["finger_right"]
    for img, left, right in samples:
        b = _bins(img[y - BAND:y + BAND + 1])
        inside = np.zeros(img.shape[1], bool)
        inside[int(left) + 5:int(right) - 4] = True
        outside = np.zeros(img.shape[1], bool)
        outside[fl:max(fl, int(left) - 5)] = True
        outside[int(right) + 6:fr + 1] = True
        obj += np.bincount(b[:, inside].ravel(), minlength=n)
        bg += np.bincount(b[:, outside].ravel(), minlength=n)
    ratio = (obj / obj.sum()) / (obj / obj.sum() + bg / bg.sum())
    return dict(ratio=ratio, width=float(np.median([r - l for _, l, r in samples])), n_samples=len(samples))


def read_edges(img: np.ndarray, model: dict, geom: dict) -> dict:
    """在两指之间找一段宽度接近登记宽度、最像物体的区间。返回 {ok, left, right, contrast} 或 {ok: False, reason}。"""
    if img is None or img.ndim != 3:
        return {"ok": False, "reason": "missing_image"}
    y, fl, fr = geom["ruler_y"], geom["finger_left"], geom["finger_right"]
    score = model["ratio"][_bins(img[y - BAND:y + BAND + 1])].mean(axis=0)
    score = cv2.GaussianBlur(score.reshape(1, -1).astype(np.float32), (0, 0), 3).ravel()
    pre = np.concatenate(([0.0], np.cumsum(score)))
    best = None
    w0 = int(round(model["width"]))
    for w in range(max(20, w0 - WIDTH_SLACK), w0 + WIDTH_SLACK + 1):
        for left in range(fl, fr - w + 1):
            inner = (pre[left + w] - pre[left]) / w
            flank = (pre[left] - pre[fl] + pre[fr + 1] - pre[left + w]) / max(fr + 1 - fl - w, 1)
            c = inner - flank
            if best is None or c > best[0]:
                best = (c, left, left + w)
    if best is None:
        return {"ok": False, "reason": "wider_than_opening"}
    if best[0] < MIN_CONTRAST:
        return {"ok": False, "reason": "contrast_too_low", "contrast": round(float(best[0]), 3)}
    return {"ok": True, "left": int(best[1]), "right": int(best[2]), "contrast": round(float(best[0]), 3)}


def gaps(edges: dict, geom: dict) -> dict:
    """通用抓取规则：两边空隙都够就可以下降。"""
    gl, gr = edges["left"] - geom["finger_left"], geom["finger_right"] - edges["right"]
    return dict(gap_left=gl, gap_right=gr, clear=bool(gl >= geom["gap_ok_px"] and gr >= geom["gap_ok_px"]))
