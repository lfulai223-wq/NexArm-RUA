"""手腕相机"对正到参考画面"（本人 2026-12-08 定）：立着的瓶子，到了夹取高度按手腕相机平移对正；对正的标准是本人手摆瓶子拍的参考画面。

参考画面（rt capture wristref）：机械臂停在示范的夹取高度、夹爪张开，先拍一张两指之间空着的；本人把瓶子立着摆进去，
合爪再张开（夹爪自己把瓶子推到两指正中），再拍一张。两张做差得到瓶子在画面里占的那一块（模板和掩码；
两指在两张里位置一样，做差时自动去掉）。本人原地转一下瓶子再来一张，标签朝向不同的几张都留着，运行时取最像的那张。
最后在夹取高度前后左右各试挪几个基准像素，量出"挪 1 个基准像素，画面里的瓶子动多少像素"（2×2 的雅可比）。

运行时：同样的高度、同样的手腕朝向（物体库 align.wrist_rel，手腕相对底座的转角固定）拍一张，用模板找瓶子在哪，
和参考位置差几个像素，用雅可比换成要挪多少个基准像素。只依赖 numpy 和 OpenCV，输入是拍好的图片，不碰硬件。
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

DIFF_MIN = 30            # 灰度差超过这个算"变了"（空的和摆了瓶子的两张之间）。Claude 定的初值
MASK_MIN_FRAC = 0.01     # 变化的那一块至少占画面这么多，否则当成"没摆进来"
MASK_MAX_FRAC = 0.6      # 最多占这么多，否则当成"整幅都变了"（光线、相机被碰）
TPL_MAX_FRAC = 0.5       # 模板最多占画面宽、高的一半：剩下的是能找的范围
MASK_GROW = 7            # 掩码往外扩几个像素，把瓶子的轮廓（和背景的交界）也算进去
BLUR = 2.0               # 匹配前的高斯模糊（像素）


def _gray(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.GaussianBlur(g.astype(np.float32), (0, 0), BLUR)


def make_template(empty: np.ndarray, ref: np.ndarray) -> dict:
    """空的和摆了瓶子的两张（同一个姿态拍的）→ 模板的范围和掩码。返回 {ok, bbox: [x, y, w, h], mask, area_frac} 或 {ok: False, reason}。"""
    if empty is None or ref is None or empty.shape != ref.shape:
        return dict(ok=False, reason="missing_image")
    d = np.abs(_gray(ref) - _gray(empty))
    m = (d > DIFF_MIN).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return dict(ok=False, reason="no_change", area_frac=0.0)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    H, W = m.shape
    frac = float(stats[k, cv2.CC_STAT_AREA]) / (H * W)
    if frac < MASK_MIN_FRAC:
        return dict(ok=False, reason="change_too_small", area_frac=round(frac, 4))
    if frac > MASK_MAX_FRAC:
        return dict(ok=False, reason="change_too_large", area_frac=round(frac, 4))
    blob = cv2.dilate((lab == k).astype(np.uint8), np.ones((2 * MASK_GROW + 1,) * 2, np.uint8))
    x, y, w, h = (int(v) for v in stats[k, :4])
    x0, y0, x1, y1 = max(0, x - MASK_GROW), max(0, y - MASK_GROW), min(W, x + w + MASK_GROW), min(H, y + h + MASK_GROW)
    # 太大就以这一块的重心为中心裁小：模板占满画面就没有地方可找了
    cx, cy = cent[k]
    mw, mh = int(W * TPL_MAX_FRAC), int(H * TPL_MAX_FRAC)
    if x1 - x0 > mw:
        x0 = int(np.clip(round(cx - mw / 2), x0, x1 - mw))
        x1 = x0 + mw
    if y1 - y0 > mh:
        y0 = int(np.clip(round(cy - mh / 2), y0, y1 - mh))
        y1 = y0 + mh
    mask = (blob[y0:y1, x0:x1] * 255).astype(np.uint8)
    return dict(ok=True, bbox=[x0, y0, x1 - x0, y1 - y0], mask=mask, area_frac=round(frac, 4), center=[round(float(cx), 1), round(float(cy), 1)])


def _subpix(r: np.ndarray, x: int, y: int) -> tuple[float, float]:
    """峰值附近抛物线插值，得到小数像素。"""
    def one(a, b, c):
        den = a - 2 * b + c
        return 0.0 if abs(den) < 1e-9 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))

    H, W = r.shape
    dx = one(r[y, x - 1], r[y, x], r[y, x + 1]) if 0 < x < W - 1 else 0.0
    dy = one(r[y - 1, x], r[y, x], r[y + 1, x]) if 0 < y < H - 1 else 0.0
    return x + dx, y + dy


def match(img: np.ndarray, ref: np.ndarray, bbox: list[int], mask: np.ndarray) -> dict:
    """在 img 里找参考画面 ref 里 bbox 那一块（只比掩码里的像素）。返回瓶子相对参考位置挪了多少像素（e = 现在 − 参考）和匹配分数。"""
    if img is None or img.shape != ref.shape:
        return dict(ok=False, reason="missing_image")
    x, y, w, h = bbox
    tpl = _gray(ref)[y:y + h, x:x + w]
    r = cv2.matchTemplate(_gray(img), tpl, cv2.TM_CCOEFF_NORMED, mask=mask)
    r = np.nan_to_num(r, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, best, _, (px, py) = cv2.minMaxLoc(r)
    sx, sy = _subpix(r, px, py)
    # 第二高的峰（挖掉最高峰附近）：差得少说明画面里有不止一处像它，只记录
    rad = max(4, min(w, h) // 4)
    r2 = r.copy()
    r2[max(0, py - rad):py + rad + 1, max(0, px - rad):px + rad + 1] = -1.0
    second = float(r2.max()) if r2.size else -1.0
    return dict(ok=True, e=[round(sx - x, 2), round(sy - y, 2)], score=round(float(best), 3), second=round(second, 3))


def match_best(img: np.ndarray, ref: dict) -> dict:
    """和参考的每一张比（标签朝向不同的几张），取分数最高的。"""
    best = None
    for i, s in enumerate(ref["shots"]):
        m = match(img, s["image"], s["bbox"], s["mask"])
        if m.get("ok") and (best is None or m["score"] > best["score"]):
            best = dict(m, shot=i + 1)
    return best or dict(ok=False, reason="no_shot")


def fit_jacobian(rows: list[tuple[list[float], list[float]]]) -> dict:
    """[(挪的基准像素 [dx, dy], 画面里瓶子的位置 e [ex, ey])] → e ≈ J·o + b 的 J（最小二乘，带常数项）。"""
    O = np.array([r[0] for r in rows], float)
    E = np.array([r[1] for r in rows], float)
    A = np.hstack([O, np.ones((len(O), 1))])
    sol, *_ = np.linalg.lstsq(A, E, rcond=None)
    J, b = sol[:2].T, sol[2]
    res = E - A @ sol
    return dict(J=[[round(float(v), 3) for v in row] for row in J], b=[round(float(v), 2) for v in b],
                rms_px=round(float(np.sqrt((res ** 2).sum(1).mean())), 2), cond=round(float(np.linalg.cond(J)), 2),
                px_per_ref=[round(float(np.linalg.norm(J[:, 0])), 2), round(float(np.linalg.norm(J[:, 1])), 2)],
                res_px=[round(float(v), 2) for v in np.linalg.norm(res, axis=1)])


# ---- 机械臂实际走到了哪 ----
# 舵机只有位置控制，小幅平移时读数常常走不到指令（死区；肩关节扛着整条手臂，往上走不动、每条命令往下沉几个计数）。
# 2026-12-08 真机：三次回到同一个指令，肩关节读数 1776 → 1764 → 1758。所以标定和对正都按读数算实际挪了多少，不把指令当成位置。
JOINT_NAMES = ("底座", "肩关节", "肘关节", "腕俯仰", "腕旋转")


def actual_offsets(offsets, targets, readings) -> dict:
    """平移的指令和读数 → 机械臂实际挪了多少基准像素。

    offsets：每一下指令的偏移量（基准像素）；targets：每一下发下去的关节指令；readings：走完的读数（都只看前 4 个关节，
    腕旋转固定跟着底座）。M（每挪 1 个基准像素各关节变多少）由指令本身拟合（项目二的手教表在这一小片里近似线性）。
    读数 − 指令 分成两部分：能用平移解释的那部分算进实际偏移量 actual；解释不了的（例如肩关节单独往下沉，是高度变了）是 off_plane。
    """
    O = np.asarray(offsets, float)
    T = np.asarray(targets, float)[:, :4]
    R = np.asarray(readings, float)[:, :4]
    if len(O) < 3 or np.linalg.matrix_rank(O - O.mean(0), tol=1e-6) < 2:
        raise ValueError("指令的偏移量要在两个方向上都有变化，才拟合得出每个基准像素对应多少计数")
    A = np.hstack([O, np.ones((len(O), 1))])
    sol, *_ = np.linalg.lstsq(A, T, rcond=None)
    M = sol[:2].T                                           # 4 × 2：计数 / 基准像素
    err = R - T
    d = np.linalg.lstsq(M, err.T, rcond=None)[0].T          # 每一下：误差里能用平移解释的部分（基准像素）
    off = err - d @ M.T
    return dict(M=[[round(float(v), 3) for v in row] for row in M], actual=(O + d).round(3).tolist(),
                err=err.astype(int).tolist(), off_plane=off.round(1).tolist())


def worst_joint(rows) -> tuple[int, int, float]:
    """[(第几下, 每个关节的数)] → 绝对值最大的那个：(第几下, 第几个关节, 数)。"""
    k, j, v = max(((k, j, float(v)) for k, vals in rows for j, v in enumerate(vals)), key=lambda t: abs(t[2]))
    return k, j, v


def followed(before, target_before, target, reading) -> float | None:
    """这一下指令要关节变 target − target_before，读数实际变了 reading − before：沿指令方向走了几成（前 4 个关节）。指令没变时是 None。"""
    d = np.subtract(target[:4], target_before[:4]).astype(float)
    m = np.subtract(reading[:4], before[:4]).astype(float)
    n = float(d @ d)
    return None if n == 0 else round(float(m @ d) / n, 2)


def needed_shift(J, e) -> list[float]:
    """画面里差 e 个像素 → 机械臂要挪多少个基准像素（让 J·挪动 = −e）。"""
    return [float(v) for v in -np.linalg.solve(np.asarray(J, float), np.asarray(e, float))]


def limit_step(step, step_max: float) -> list[float]:
    """一次最多挪 step_max（按长度等比缩短，方向不变）。这是每次走多少的步长，不是安全限位；累计上限由启动器拒绝。"""
    s = np.asarray(step, float)
    n = float(np.linalg.norm(s))
    return [float(v) for v in (s if n <= step_max or n == 0 else s * (step_max / n))]


def step_to_send(step, step_max: float) -> list[float]:
    """要发给启动器的一步：先按 limit_step 限长，再往零的方向截到两位小数。每个分量只变小，长度就不会超过 step_max
    （四舍五入会：2026-12-09 03:49 限到 12 的一步四舍五入成 (−11.1, 4.56)，长 12.0002，启动器按超过上限拒绝）。"""
    import math

    return [math.trunc(v * 100) / 100 for v in limit_step(step, step_max)]


# ---- 库里的参考 ----
def ref_dir(lib: Path, oid: str, pose: str) -> Path:
    return Path(lib) / "objects" / oid / "wrist_ref" / pose


def load(d: Path) -> dict | None:
    """读一份参考（ref.json 和它的照片、掩码）。缺任何一个文件就是 None。"""
    d = Path(d)
    p = d / "ref.json"
    if not p.exists():
        return None
    meta = json.loads(p.read_text())
    shots = []
    for s in meta.get("shots", []):
        if not s.get("use", True):
            continue
        img, mask = cv2.imread(str(d / s["image"])), cv2.imread(str(d / s["mask"]), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            return None
        shots.append(dict(s, image=img, mask=mask))
    if not shots or not meta.get("jacobian"):
        return None
    return dict(meta, shots=shots)


def aim_fraction(target, center, base) -> dict:
    """瓶子刚好在两指中间时（拍参考那一刻）机械臂瞄的点 target，换成相对这个瓶子轮廓的位置（都是支架相机基准像素）：
    k = 沿"轮廓中心 → 瓶底点"走了几成（0 = 中心，1 = 瓶底点），side = 垂直这条线偏了多少（图像坐标 y 朝下：正 = 顺着中心 → 瓶底点看过去的右手边）。
    以后瞄"中心 + k ×（瓶底点 − 中心）"，就是按这一次量的真值瞄。"""
    t, c, b = (np.asarray(v, float) for v in (target, center, base))
    d = b - c
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        raise ValueError("瓶底点和中心重合，量不出方向")
    u = d / n
    v = t - c
    return dict(k=round(float(v @ u) / n, 3), side_ref_px=round(float(u[0] * v[1] - u[1] * v[0]), 2), base_minus_center_ref_px=round(n, 2))
