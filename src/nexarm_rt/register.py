"""物体登记的视觉部分：固定相机、固定场景下，从 1–3 张照片里提取"这个物体长什么样"。

做法：和空桌面做差得到几块变化 → 登记时人确认哪一块是物体 → 最小外接矩形给出中心、朝向、长、宽、面积（都是像素）→ 轮廓内的色调-饱和度直方图。
这些量只在同一个相机位置、同一种灯光下有效，这正是登记要存的东西；真实尺寸不需要量。
抓多高、夹多宽由那一次示教给，不在这个文件里。

只依赖 numpy 和 OpenCV，不碰相机：输入是已经拍好的图片。
"""

from __future__ import annotations

import cv2
import numpy as np

W, H = 640, 360                 # 和项目二一样，在这个分辨率上做
DIFF_T = 28                     # 三个通道里差得最多的那个超过它才算"变了"
AREA = (300, 12000)             # 轮廓面积范围（像素）；比它小的是噪声，比它大的多半是手臂或人


def small(img: np.ndarray) -> np.ndarray:
    return img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def background(images: list[np.ndarray]) -> np.ndarray:
    """没有专门拍空桌面时：同一个物体摆在不同位置的几张照片，逐像素取中位数就是空桌面。"""
    return np.median(np.stack([small(i) for i in images]), axis=0).astype(np.uint8)


def candidates(img: np.ndarray, empty: np.ndarray, roi: np.ndarray | None = None) -> list[dict]:
    """和空桌面做差，返回范围内每一块变化（大的在前）。roi 是一个多边形（像素），只在里面找。

    不只返回最大的一块：机械臂姿态稍有不同、手的影子都会各成一块，哪一块是物体要靠外观去挑（见 locate）。
    """
    img, empty = small(img), small(empty)
    diff = cv2.absdiff(cv2.GaussianBlur(img, (5, 5), 0), cv2.GaussianBlur(empty, (5, 5), 0)).max(axis=2)
    mask = (diff > DIFF_T).astype(np.uint8) * 255
    if roi is not None:
        keep = np.zeros_like(mask)
        cv2.fillPoly(keep, [np.asarray(roi, np.int32)], 255)
        mask &= keep
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k, iterations=2)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out = []
    for c in sorted(cs, key=cv2.contourArea, reverse=True):
        if not AREA[0] <= cv2.contourArea(c) <= AREA[1]:
            continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        if w < h:
            w, h, ang = h, w, ang + 90
        fill = np.zeros_like(mask)
        cv2.drawContours(fill, [c], -1, 255, -1)
        hist = cv2.calcHist([hsv], [0, 1], fill, [18, 8], [0, 180, 0, 256]).flatten()
        hist /= max(hist.sum(), 1e-9)
        out.append(dict(center=[float(cx), float(cy)], angle=float((ang + 90) % 180 - 90), length=float(w), width=float(h),
                        area=float(cv2.contourArea(c)), hist=hist, contour=c))
    return out


def locate(img: np.ndarray, empty: np.ndarray, app: dict, roi: np.ndarray | None = None) -> dict | None:
    """在一张新照片里找登记过的物体：所有变化块里，尺寸对得上、颜色最像的那一块。没有就是 None。"""
    best = None
    for c in candidates(img, empty, roi):
        m = match(c, app)
        if m["match"] and (best is None or m["hist_score"] > best["hist_score"]):
            best = dict(c, **m)
    return best


def build_appearance(fps: list[dict], margin: float = 0.4) -> dict:
    """几张登记照片 → 外观记录：长、宽、面积各取范围再放宽 margin，直方图取平均。

    margin 默认 0.4：同一个药盒在画面不同位置、不同朝向下，轮廓长度能差到 1.5 倍（透视加侧面露出多少），
    见 docs/roadmap.md 2026-12-06 的离线检查。
    """
    def rng(key):
        v = [f[key] for f in fps]
        return [float(min(v) * (1 - margin)), float(max(v) * (1 + margin))]

    return dict(n_photos=len(fps), length=rng("length"), width=rng("width"), area=rng("area"),
                hist=np.mean([f["hist"] for f in fps], axis=0), margin=margin)


def match(fp: dict, app: dict, min_hist: float = 0.5) -> dict:
    """一块轮廓是不是登记过的这个物体：尺寸在范围内，颜色分布够像（直方图交集，0–1）。"""
    size_ok = all(app[k][0] <= fp[k] <= app[k][1] for k in ("length", "width", "area"))
    score = float(np.minimum(fp["hist"], app["hist"]).sum())
    return dict(match=bool(size_ok and score >= min_hist), size_ok=bool(size_ok), hist_score=round(score, 3))


def save_appearance(path, app: dict) -> None:
    """外观记录存成 .npz（放在 libraries/objects/<id>/appearance.npz，只有数，不含照片）。"""
    np.savez(path, **{k: np.asarray(app[k]) for k in ("length", "width", "area", "hist", "n_photos", "margin")})
