"""物体登记的视觉部分：固定相机、固定场景下，从 1–3 张照片里提取"这个物体长什么样"。

做法：和空桌面做差得到几块变化 → 登记时人确认哪一块是物体 → 最小外接矩形给出中心、朝向、长、宽、面积（都是像素）→ 轮廓内的色调-饱和度直方图。
这些量只在同一个相机位置、同一种灯光下有效，这正是登记要存的东西；真实尺寸不需要量。
抓多高、夹多宽由那一次示教给，不在这个文件里。

只依赖 numpy 和 OpenCV，不碰相机：输入是已经拍好的图片。
"""

from __future__ import annotations

import contextlib

import cv2
import numpy as np

VERSION = 1                     # 定位器的版本：改了"哪一块是物体"的判断或它的常数就加 1，记进定位结果，离线回放和对照实验靠它分组（2026-12-18 起）
W, H = 640, 360                 # 和项目二一样，在这个分辨率上做
DIFF_T = 28                     # 三个通道里差得最多的那个超过它才算"变了"
ROI_PAD = 40                    # 区域范围是"物体中心"能到的范围；找轮廓时四边各放宽这么多像素，免得靠边的物体被切掉一截
AREA = (150, 12000)             # 轮廓面积范围（像素）；比它小的当噪声，比它大的多半是手臂或人。下限原来是 300（按药盒定的）：
                                # 2026-12-06 真相机上金属小杯子倒扣在垫子上只有 274，被当成噪声丢了；同一批 7 张真照片里下限降到 60 也没有多出别的块
MIN_HIST = 0.5                  # 颜色分（直方图交集）到这个数才算对得上；原来是 match 的默认参数，2026-12-18 提成常数（数没变），好记进定位结果

# 决定"哪一块是物体"的常数的名字（定义散在这个文件各处）。params() 把现在的值收成一份，rtlocate 记进每次定位的结果；
# 离线回放（scripts/replay_locate.py）用 locate(params=…) 只在那一次调用里换掉其中几个。改这些常数的默认值要把 VERSION 加 1。
# ROI_PAD 在这里只是记录：范围是适配器按它算好放进 rtlocate 命令里的，回放时已经定了。
# 登记时才用的（FRAGMENT_*、build_appearance 的 margin）不在这里：它们改的是外观记录，不是这一次定位。
PARAM_NAMES = ("DIFF_T", "ROI_PAD", "AREA", "MIN_HIST", "IN_BOUNDS_MARGIN", "THIN_BOUNDS_MARGIN", "THIN_MIN_HIST", "THIN_MIN_ELONG",
               "MERGE_MAX_SEGS", "MERGE_ANGLE_DEG", "MERGE_OFF_PX", "MERGE_GAP_PX", "MERGE_SEG_MAX_WIDTH",
               "POSE_TIE", "AXIS_MIN_ELONG", "AXIS_TOL_DEG", "REGION_MIN_PHOTOS")


def params() -> dict:
    """现在生效的定位参数（上面那些常数），普通的数和列表，能直接写进 JSON。"""
    g = globals()
    return {k: list(g[k]) if isinstance(g[k], tuple) else g[k] for k in PARAM_NAMES}


@contextlib.contextmanager
def _params_overridden(over: dict):
    """只在这一段里把几个常数换掉，出来时（包括出错时）换回去。只给离线回放用：真机路径（启动器的 rtlocate）不传 params，走不到这里。
    做法是临时改模块里的常数，所以不能在多线程里用。名字不认识、类型对不上都报错，不猜。"""
    g = globals()
    new = {}
    for k, v in over.items():
        if k not in PARAM_NAMES:
            raise ValueError(f"没有这个定位参数：{k}（有的：{', '.join(PARAM_NAMES)}）")
        old = g[k]
        if isinstance(old, tuple):
            if not isinstance(v, (list, tuple)) or len(v) != len(old) or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
                raise ValueError(f"{k} 要 {len(old)} 个数，给的是 {v!r}")
            new[k] = tuple(v)
        elif isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{k} 要一个数，给的是 {v!r}")
        else:
            new[k] = float(v) if isinstance(old, float) else int(v) if float(v).is_integer() else v
    saved = {k: g[k] for k in new}
    g.update(new)
    try:
        yield
    finally:
        g.update(saved)


def small(img: np.ndarray) -> np.ndarray:
    return img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def padded_box(bounds: dict, pad: float = ROI_PAD) -> list[list[float]]:
    """场景库里的 bounds_px（{x: [小, 大], y: [小, 大]}）→ 放宽后的四个角。"""
    (x0, x1), (y0, y1) = bounds["x"], bounds["y"]
    return [[x0 - pad, y0 - pad], [x1 + pad, y0 - pad], [x1 + pad, y1 + pad], [x0 - pad, y1 + pad]]


def in_bounds(center, bounds: dict, margin: float = 10.0) -> bool:
    """物体中心在不在区域范围里（外扩 margin 像素，和项目二 GraspMap.inside 的外扩一样）。找轮廓时范围放宽了 ROI_PAD，
    放宽出去的那一圈可能已经是别的区域（2026-12-06 真机：起点区放宽后盖到放置垫，垫子上的杯子被当成起点区里的）。"""
    return bool(bounds["x"][0] - margin <= center[0] <= bounds["x"][1] + margin and bounds["y"][0] - margin <= center[1] <= bounds["y"][1] + margin)


def background(images: list[np.ndarray]) -> np.ndarray:
    """没有专门拍空桌面时：同一个物体摆在不同位置的几张照片，逐像素取中位数就是空桌面。"""
    return np.median(np.stack([small(i) for i in images]), axis=0).astype(np.uint8)


def change_mask(img: np.ndarray, empty: np.ndarray, roi: np.ndarray | None = None, thin: bool = False) -> np.ndarray:
    """和空桌面做差得到的"变了的地方"（0 / 255，640×360）。roi 是一个多边形（像素），只留里面的。

    thin=True：不做 5×5 的开运算（它把窄于约 5 px 的线整条抹掉），只做闭运算。只给细长物体用（见 locate 的最后一步）。
    """
    img, empty = small(img), small(empty)
    diff = cv2.absdiff(cv2.GaussianBlur(img, (5, 5), 0), cv2.GaussianBlur(empty, (5, 5), 0)).max(axis=2)
    mask = (diff > DIFF_T).astype(np.uint8) * 255
    if roi is not None:
        keep = np.zeros_like(mask)
        cv2.fillPoly(keep, [np.asarray(roi, np.int32)], 255)
        mask &= keep
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(mask if thin else cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k, iterations=2)


def changed(img: np.ndarray, empty: np.ndarray, roi: np.ndarray | None = None, min_area: float = AREA[0]) -> dict:
    """这个范围里有没有东西（"区域是不是空的"用）：和空桌面做差后，面积到 min_area 的每一块都算，不设上限——
    手、手臂、几件连成的一大块都是"有东西"（candidates 会把太大的丢掉，那是为了挑物体）。不认是什么，只说有没有。
    返回 {area_px: 这些块的面积和, blobs: [{area, center}]（大的在前）}。"""
    cs, _ = cv2.findContours(change_mask(img, empty, roi), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for c in sorted(cs, key=cv2.contourArea, reverse=True):
        a = float(cv2.contourArea(c))
        if a < min_area:
            continue
        m = cv2.moments(c)
        blobs.append(dict(area=round(a, 1), center=[round(m["m10"] / m["m00"], 1), round(m["m01"] / m["m00"], 1)]))
    return dict(area_px=round(sum(b["area"] for b in blobs), 1), blobs=blobs)


def candidates(img: np.ndarray, empty: np.ndarray, roi: np.ndarray | None = None, thin: bool = False) -> list[dict]:
    """和空桌面做差，返回范围内每一块变化（大的在前）。roi 是一个多边形（像素），只在里面找。

    不只返回最大的一块：机械臂姿态稍有不同、手的影子都会各成一块，哪一块是物体要靠外观去挑（见 locate）。
    """
    img, empty = small(img), small(empty)
    mask = change_mask(img, empty, roi, thin=thin)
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


FRAGMENT_GAP_PX = 12       # 选中的那一块旁边这么多像素以内的别的变化块算"碎块"。Claude 定的，见 fragments_near。
                           # 更近的（画面里隔约 11 像素以内）change_mask 的闭运算已经并成一块，所以实际报的是隔约 12–15 像素的。
                           # 2026-12-18 在库里和 RT-New 试点的 28 张登记照片上回放：12 报 4 张（N01 01 的瓶盖 93 像素，就是要抓的那次；
                           # plush 03、plush 06、n02 02 各有几十像素的小块）；放到 20 多报 2 张、28 再多报 2 张，多出来的都不是物体的一部分
FRAGMENT_MIN_AREA = 10     # 比这还小的不报（噪点）。Claude 定的


def fragments_near(img: np.ndarray, empty: np.ndarray, contour: np.ndarray, gap: int = FRAGMENT_GAP_PX,
                   min_area: int = FRAGMENT_MIN_AREA) -> list[dict]:
    """登记时用：选中的那一块（contour，candidates 给的）旁边 gap 像素以内，还有没有别的变化块——包括小到不算候选的。

    起因（2026-12-13 N01 眼药水瓶）：白瓶子在浅色桌面上做差被切成两块，瓶身 22.8 px 长，瓶盖那块 93 像素、不到 AREA 的下限被丢掉；
    登记进去的只是瓶身，换个位置整只瓶子连成一块（43.8 px）就超出尺寸范围，认不出来。只报、不拦：挂件的绳、影子也会报
    （库里现有登记照片里 plush 03 旁边有 128 像素的一块），由人看 overlay 决定要不要换个位置重拍。
    不限区域范围（整幅画面的差分）：物体的另一半伸到范围外也算。返回 [{area, center}]，大的在前。
    """
    mask = change_mask(img, empty, None)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    blob = np.zeros_like(mask)
    cv2.drawContours(blob, [contour], -1, 255, -1)
    near = cv2.dilate(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1)))
    out = []
    for j in range(1, n):
        comp = lab == j
        if int(st[j, cv2.CC_STAT_AREA]) < min_area or (blob[comp] > 0).any() or not (near[comp] > 0).any():
            continue                         # 噪点 / 就是选中的那一块（或者包着它的那一块）/ 离得远
        out.append(dict(area=int(st[j, cv2.CC_STAT_AREA]), center=[round(float(cen[j][0]), 1), round(float(cen[j][1]), 1)]))
    return sorted(out, key=lambda f: -f["area"])


def locate(img: np.ndarray, empty: np.ndarray, app: dict, roi: np.ndarray | None = None, rivals: list[dict] | None = None,
           region: str | None = None, split: bool = True, vp=None, inside=None, params: dict | None = None) -> dict | None:
    """在一张新照片里找登记过的物体：所有变化块里，尺寸对得上、颜色最像的那一块。没有就是 None。

    rivals 是库里别的物体的外观：一块轮廓如果更像别的物体（那个物体的尺寸也对得上、颜色分更高），就不算这个物体的。
    region 给了，尺寸范围只用在这个区域拍的登记照片（同一个物体在起点区和垫子上因为透视能差一倍多，合在一起范围太宽）。
    2026-12-07 真机：四个物体同时在起点区，瓶子、"杯子 + 瓶子"连成的一块都被当成过挂件。
    split=False：只认整块，不拆连在一起的大块（放完复查"还在不在原处"用：拆出来的块可能是邻居的一部分，认错了会让队列去抓别的东西）。
    vp：这张照片（相机像素）里竖直线的消失点，认"立着"用（见 _pose_by_axis）。不给就用登记照片里的竖直方向。
    inside(center, margin)：这个中心（相机像素）在不在区域范围里（区域的 bounds_px 外扩 margin）。给了就先把范围外的块去掉再挑：
    调用方本来也不要范围外的（p2 的 observe 报 outside_region），但它先被挑中会让后面几步退路不跑（2026-12-13 复查：垫子边那一条挡掉了斜着的筷子）。
    params：只在这一次调用里换掉几个定位参数（{名字: 值}，名字见 PARAM_NAMES）。离线回放比变体用；不给（真机路径）就是模块里的常数，什么都不变。
    """
    if params:
        with _params_overridden(params):
            return locate(img, empty, app, roi, rivals=rivals, region=region, split=split, vp=vp, inside=inside)

    def mine(c, part=False):
        return claim(c, app, rivals, region, part, vp=vp)

    def ok_at(c, margin=IN_BOUNDS_MARGIN):
        return inside is None or bool(inside(c["center"], margin))

    best = None
    for c in candidates(img, empty, roi):
        if not ok_at(c):
            continue
        m = mine(c)
        if m and (best is None or m["hist_score"] > best["hist_score"]):
            best = dict(c, **m)
    if best is None and split:
        # 没有哪一块对得上：可能是它挨着别的东西，做差后连成了一大块。把比它大的块按形状拆开，再挑一次。
        small_img = small(img)
        hsv = cv2.cvtColor(small_img, cv2.COLOR_BGR2HSV)
        for c in candidates(img, empty, roi):
            if c["area"] <= size_range(app, "area", region)[1]:
                continue
            # 这一整块本身就对得上库里别的物体：它是那个物体，不拆开找（2026-12-07 01:48 真机：躺着的瓶子被拆开，瓶口那一块被当成杯子抓走了）
            if any(match(c, r, region=region, vp=vp)["match"] for r in rivals or []):
                continue
            for part in split_blob(small_img, hsv, c["contour"]):
                if not ok_at(part):
                    continue
                m = mine(part, part=True)
                if m and (best is None or m["hist_score"] > best["hist_score"]):
                    best = dict(part, split=True, **m)
    if best is None and split and is_thin(app):
        # 细长物体（筷子）被做差切成了几段：中间一截和桌面颜色太近，没算成"变了"。把在一条线上、首尾挨着的几段拼起来再挑一次
        for m_c in merge_collinear(candidates(img, empty, roi)):
            if not ok_at(m_c):
                continue
            m = mine(m_c)
            if m and (best is None or m["hist_score"] > best["hist_score"]):
                best = dict(m_c, **m)
    if best is None and split and is_thin(app):
        # 细长物体斜着摆时做差只剩 1–3 px 宽的一条线，开运算把它整条抹掉了（2026-12-13 21:31 真机：筷子约 54°，两次都没找到）。
        # 换不做开运算的做差再找一次；这时的轮廓面积（细线的多边形面积）说明不了什么，只查长、宽、够不够细长、颜色。
        # 细线更容易是别的东西（垫子边、桌面纹路，颜色分 0.50–0.69），所以比整块多三道（2026-12-13 复查后加）：
        # 中心要在区域范围里、不外扩（THIN_BOUNDS_MARGIN）；颜色分到 THIN_MIN_HIST；只在 split=True 时用——
        # 放完复查（split=False）认错了会说"还在原处"，让队列再去抓一次，宁可漏
        thin_c = candidates(img, empty, roi, thin=True)          # 够不够细长由 match(thin=True) 查；拼段由 merge_collinear 自己挑细段
        for c in thin_c + merge_collinear(thin_c):
            if not ok_at(c, THIN_BOUNDS_MARGIN):
                continue
            m = claim(c, app, rivals, region, vp=vp, thin=True)
            if m and m["hist_score"] >= THIN_MIN_HIST and (best is None or m["hist_score"] > best["hist_score"]):
                best = dict(c, thin=True, **m)
    return best


IN_BOUNDS_MARGIN = 10.0              # 和 in_bounds 的默认外扩一样（也和项目二 GraspMap.inside 一样）
THIN_BOUNDS_MARGIN = 0.0             # 细线退路：中心要在区域范围里面，不外扩（复查：垫子边挪几个像素，中心就落在外扩的那 10 px 里）
THIN_MIN_HIST = 0.7                  # 细线退路的颜色分下限：12-13 真机筷子 0.73–0.84；垫子边、桌面纹路的细线 0.50–0.69（复查量的）
MERGE_MAX_SEGS = 8                   # 拼段最多看最长的这么几段：一排虚线似的短段会让组合数指数增长（复查：16 段 6724 组、4 秒）
THIN_MIN_ELONG = float(np.log(8.0))   # 登记照片长宽比的中位数到 8 以上才算"细长物体"，才拼段（筷子 26；爽肤水瓶躺着约 3，药盒约 2）
MERGE_ANGLE_DEG = 10.0                # 两段的朝向最多差这么多度
MERGE_OFF_PX = 4.0                    # 一段的中心离另一段中线最多这么远（像素，640×360 的画面）
MERGE_GAP_PX = 40.0                   # 两段相邻的两头之间最多空这么长
MERGE_SEG_MAX_WIDTH = 15.0            # 只拼本身就细的段（宽度像素），粗的块（手、影子、别的物体）不参加


def is_thin(app: dict) -> bool:
    """登记的物体是不是很细长（筷子这类）：按每张登记照片的长宽比的中位数。"""
    lengths, widths = app.get("lengths"), app.get("widths")
    if lengths is None or widths is None or not len(lengths):
        return False
    r = [np.log(max(float(l), 1e-6) / max(float(w), 1e-6)) for l, w in zip(lengths, widths)]
    return float(np.median(r)) >= THIN_MIN_ELONG


def _collinear(a: dict, b: dict) -> bool:
    da = (a["angle"] - b["angle"] + 90.0) % 180.0 - 90.0
    if abs(da) > MERGE_ANGLE_DEG:
        return False
    ua = np.array([np.cos(np.radians(a["angle"])), np.sin(np.radians(a["angle"]))])
    d = np.asarray(b["center"], float) - np.asarray(a["center"], float)
    t = float(d @ ua)
    if abs(float(d[0] * ua[1] - d[1] * ua[0])) > MERGE_OFF_PX:          # b 的中心离 a 的中线
        return False
    gap = abs(t) - (a["length"] + b["length"]) / 2
    if not -min(a["length"], b["length"]) / 2 < gap <= MERGE_GAP_PX:   # 首尾挨着：不大段重叠，空隙不太长
        return False
    # 拼起来还是直的：外接矩形的宽不比两段里宽的那段多出 2 × MERGE_OFF_PX（短的一段自己的朝向不准，不拿它的中线量）
    return _union([a, b])["width"] <= max(a["width"], b["width"]) + 2 * MERGE_OFF_PX


def _union(parts: list[dict]) -> dict:
    pts = np.vstack([p["contour"].reshape(-1, 2) for p in parts]).astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    if w < h:
        w, h, ang = h, w, ang + 90
    area = float(sum(p["area"] for p in parts))                         # 只算真的变了的像素，不算中间的空隙
    hist = sum(p["hist"] * p["area"] for p in parts) / max(area, 1e-9)
    return dict(center=[float(cx), float(cy)], angle=float((ang + 90) % 180 - 90), length=float(w), width=float(h), area=area,
                hist=hist, contour=cv2.convexHull(pts.astype(np.int32)), merged=len(parts))


def merge_collinear(cands: list[dict]) -> list[dict]:
    """细长物体被做差切成几段时，把朝向一致、在一条线上、首尾挨着的段拼起来（2026-12-13 20:52 真机：筷子中间约 25 px 一截和桌面颜色太近，
    切成 107 px 和 65 px 两段，各自都对不上登记的尺寸）。返回拼出来的块（两段及以上），只拼本身就细的段。尺寸、颜色是不是这个物体由调用方再查。"""
    segs = sorted((c for c in cands if c["width"] <= MERGE_SEG_MAX_WIDTH and c["length"] >= 2 * c["width"]),
                  key=lambda c: -c["length"])[:MERGE_MAX_SEGS]
    out, seen = [], set()
    groups = [[i] for i in range(len(segs))]
    changed = True
    while changed:                                  # 一段一段往上接，直到接不上
        changed = False
        for g in list(groups):
            u = _union([segs[i] for i in g]) if len(g) > 1 else segs[g[0]]
            for j in range(len(segs)):
                if j in g or not _collinear(u, segs[j]):
                    continue
                ng = sorted([*g, j])
                if tuple(ng) not in seen:
                    seen.add(tuple(ng))
                    groups.append(ng)
                    out.append(_union([segs[i] for i in ng]))
                    changed = True
    return out


def claim(fp: dict, app: dict, rivals: list[dict] | None = None, region: str | None = None, part: bool = False, vp=None,
          thin: bool = False) -> dict | None:
    """这一块轮廓算不算这个物体的：自己对得上（match），并且库里没有别的物体更像它。算就返回 match 的结果，不算返回 None。

    整块：别的物体尺寸也对得上、颜色分更高，才让给它。拆出来的一块（part）：尺寸说明不了什么（它可能只是别的物体的一部分），只比颜色。
    thin：不做开运算找出来的细线（只给细长物体），自己不查面积；别的物体照常按它们自己的尺寸（含面积）比。
    """
    m = match(fp, app, region=region, vp=vp, thin=thin)
    if not m["match"]:
        return None
    for r in rivals or []:
        mr = match(fp, r, region=region, vp=vp)
        if mr["hist_score"] > m["hist_score"] and (part or mr["match"]):
            return None
    return m


def split_blob(img: np.ndarray, hsv: np.ndarray, contour) -> list[dict]:
    """把连在一起的一大块拆成几块：每个"鼓起来的地方"（到边缘距离的局部最大）当一个种子，分水岭沿图像里的边界分开。

    2026-12-06 真机：立着的杯子贴着药盒，做差后是一块 4145 px 的轮廓，杯子找不到；这样拆开后杯子那一块和登记外观的相似度 0.83。
    只在这一张照片上试过。拆出来的块会带一点邻居的边，中心有几个像素的偏差。
    """
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    d = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    n, _, _, cen = cv2.connectedComponentsWithStats(((d == cv2.dilate(d, np.ones((17, 17)))) & (d > 6)).astype(np.uint8))
    if n - 1 < 2:
        return []
    mk = np.zeros(img.shape[:2], np.int32)
    for i in range(1, n):
        x, y = int(cen[i][0]), int(cen[i][1])
        cv2.circle(mk, (x, y), max(2, int(0.5 * d[y, x])), i, -1)
    mk[cv2.dilate(mask, np.ones((5, 5))) == 0] = n
    ws = cv2.watershed(cv2.GaussianBlur(img, (3, 3), 0), mk)
    out = []
    for i in range(1, n):
        seg = ((ws == i) & (mask > 0)).astype(np.uint8) * 255
        cs, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        if cv2.contourArea(c) < AREA[0]:
            continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        if w < h:
            w, h, ang = h, w, ang + 90
        hist = cv2.calcHist([hsv], [0, 1], seg, [18, 8], [0, 180, 0, 256]).flatten()
        hist /= max(hist.sum(), 1e-9)
        out.append(dict(center=[float(cx), float(cy)], angle=float((ang + 90) % 180 - 90), length=float(w), width=float(h),
                        area=float(cv2.contourArea(c)), hist=hist, contour=c))
    return out


def build_appearance(fps: list[dict], margin: float = 0.4) -> dict:
    """几张登记照片 → 外观记录：长、宽、面积各取范围再放宽 margin，直方图取平均。

    margin 默认 0.4：同一个药盒在画面不同位置、不同朝向下，轮廓长度能差到 1.5 倍（透视加侧面露出多少），
    见 docs/roadmap.md 2026-12-06 的离线检查。
    """
    def rng(key):
        v = [f[key] for f in fps]
        return [float(min(v) * (1 - margin)), float(max(v) * (1 + margin))]

    return dict(n_photos=len(fps), length=rng("length"), width=rng("width"), area=rng("area"),
                lengths=[float(f["length"]) for f in fps], widths=[float(f["width"]) for f in fps], areas=[float(f["area"]) for f in fps],
                regions=[str(f.get("region") or "") for f in fps],
                hist=np.mean([f["hist"] for f in fps], axis=0), hists=np.stack([np.asarray(f["hist"], np.float32) for f in fps]), margin=margin,
                poses=[str(f.get("pose") or "") for f in fps], elong=[elongation(f) for f in fps],
                angles=[float(f.get("angle", 0.0)) for f in fps])


POSE_TIE = 0.05         # 细长度（log 长宽比）差在这以内的别的姿态，一起报出来（rivals）：分不清的不装作分得清


def elongation(fp: dict) -> float:
    return float(np.log(max(fp["length"], 1e-6) / max(fp["width"], 1e-6)))


AXIS_MIN_ELONG = float(np.log(1.5))     # 立着时轮廓长宽比到 1.5 以上的物体（瓶子）才按长轴方向认姿态；杯子立着是 1.35–1.44，不走这条
AXIS_TOL_DEG = 25.0


def upright_axis(center, vp) -> float:
    """立着的东西在画面里这一点的长轴方向（度，相机像素）：竖直线的像都指向竖直方向的消失点 vp。"""
    return float(np.degrees(np.arctan2(float(vp[1]) - float(center[1]), float(vp[0]) - float(center[0]))))


def _pose_by_axis(fp: dict, app: dict, vp=None) -> dict | None:
    """细长的物体（立着时轮廓也是长条）：立着的东西在斜着看的相机里沿"画面里的竖直方向"。
    长轴偏离它超过 AXIS_TOL_DEG：一定不是立着（躺着）。在它以内：立着，或者正好朝这个方向躺着——分不出来，所以把别的姿态一起报进 rivals。

    "竖直方向"：给了 vp（竖直线的消失点，相机像素）就按这块轮廓的位置算——从它的中心指向 vp；没给就用标了 upright 的登记照片里的方向（处处一样）。
    处处一样只在画面中间对：2026-12-12 02:17 真机，立着的爽肤水在 D 格（画面左边、靠底座）长轴偏了 28°，超过 25°，被认成躺着
    （支架相机从高处斜着往下拍，画面两边立着的东西往中间歪）。vp 由 42 条认成立着的读数拟合，见场景库 desk_v1 的 cameras.stand。

    2026-12-06 爽肤水瓶 6 张：立着的长轴 −90°、−88.5°；躺着的 4.4°、18.4°、14.0°、83.5°（最后这张就是分不出来的那种）。
    按细长度认只有 2/6。姿态的名字约定：立着叫 upright。
    """
    poses, elong, angles = [str(p) for p in app.get("poses", [])], app.get("elong", []), app.get("angles")
    up = [i for i, p in enumerate(poses) if p == "upright"]
    if angles is None or not up or "angle" not in fp or float(np.median([elong[i] for i in up])) < AXIS_MIN_ELONG:
        return None
    if vp is not None and fp.get("center") is not None:
        ref = upright_axis(fp["center"], vp)
    else:
        a = np.radians([2 * float(angles[i]) for i in up])           # 方向以 180° 为周期：角度翻倍再平均
        ref = float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) / 2)
    dev = abs(((float(fp["angle"]) - ref + 90) % 180) - 90)
    others = sorted({p for p in poses if p and p != "upright"})
    if dev <= AXIS_TOL_DEG:
        return dict(pose="upright", pose_photo=up[0] + 1, pose_rivals=others, axis_dev=round(dev, 1))
    if not others:
        return dict(pose=None, pose_photo=None, pose_rivals=[], axis_dev=round(dev, 1))
    return dict(pose="lying" if "lying" in others else others[0], pose_photo=None, pose_rivals=[], axis_dev=round(dev, 1))


def pose_of(fp: dict, app: dict, vp=None) -> dict:
    """这一块轮廓最像哪一张登记照片的摆放姿态（照片登记时标的：立着、躺着、倒扣……）。没有标过的照片不参与；一张都没标就是 None。

    只比轮廓的细长度（长 / 宽）：2026-12-06 金属杯 11 张照片，立着的 1.35–1.44，躺着和倒扣的 1.06–1.20，
    留一张出来按最近的那张认，"立着 / 不是立着"11/11；躺着和倒扣之间分不开（倒扣只有 1 张）。颜色直方图认姿态只有 8/11，没有用。
    """
    ax = _pose_by_axis(fp, app, vp)
    if ax is not None:
        return ax
    labelled = [(abs(elongation(fp) - float(e)), str(p), i + 1) for i, (p, e) in enumerate(zip(app.get("poses", []), app.get("elong", []))) if str(p)]
    if not labelled:
        return dict(pose=None, pose_photo=None, pose_rivals=[])
    d, pose, n = min(labelled)
    rivals = sorted({p for dd, p, _ in labelled if p != pose and dd - d <= POSE_TIE})
    return dict(pose=pose, pose_photo=n, pose_rivals=rivals)


REGION_MIN_PHOTOS = 2     # 一个区域至少有这么多张登记照片，才单独用它们定尺寸范围；不够就用全部照片的范围


def size_range(app: dict, key: str, region: str | None = None) -> list[float]:
    """尺寸范围（长 / 宽 / 面积，像素）。给了区域、而且外观记录里这个区域的登记照片够多，就只用那几张（同样放宽 margin）。"""
    regs = [str(r) for r in app.get("regions", [])] if "regions" in app else []
    vals = [float(v) for v, r in zip(app.get(key + "s", []), regs) if r == region] if region else []
    if len(vals) < REGION_MIN_PHOTOS:
        return [float(app[key][0]), float(app[key][1])]
    m = float(app.get("margin", 0.4))
    return [min(vals) * (1 - m), max(vals) * (1 + m)]


def base_point(fp: dict) -> list[float] | None:
    """立着的细长物体（瓶子）：它的底在照片里的位置。轮廓中心在物体半高处，斜着看的相机里比底偏上；验证"放在哪"要看底。

    做法：沿长轴往画面下方走"半个长度减半个宽度"（底面在画面里大约是一个宽度那么大的椭圆，它的中心离最下端半个宽度）。
    只对读成 upright、长宽比 ≥ 1.5 的轮廓给；别的返回 None。2026-12-06 示范放下的瓶子：中心 (388.7, 87.3)、49 × 22 px，
    这样算出的底 (388.7, 100.8) 离槽位目标 (391.8, 98.0) 约 4 px；按中心算差 11 px。只在两次摆放上核对过（另一次是 12-07 01:02）。
    """
    if fp.get("pose") != "upright" or elongation(fp) < AXIS_MIN_ELONG:
        return None
    a = np.radians(fp["angle"])
    u = np.array([np.cos(a), np.sin(a)])
    if u[1] < 0:
        u = -u                      # 画面里 y 向下：底在下面那一头
    c = np.asarray(fp["center"], float) + (fp["length"] / 2 - fp["width"] / 2) * u
    return [float(c[0]), float(c[1])]


def match(fp: dict, app: dict, min_hist: float | None = None, region: str | None = None, vp=None, thin: bool = False) -> dict:
    """一块轮廓是不是登记过的这个物体：尺寸在范围内，颜色分布够像（直方图交集，0–1）。

    颜色和每一张登记照片分别比，取最像的那张（外观记录里有 hists 时）。原来是和几张的平均比：同一个物体在木桌面和白垫子上
    反光的颜色差得多（2026-12-06 金属杯：垫子上那块和木桌面 6 张的平均只有 0.55），平均会把两种情况都冲淡。
    thin=True（细长物体的细线，见 locate）：面积和宽的下限都不查（做差只剩多宽的一条线看朝向和光照，21:31 那条量出 4.8 px，合成的 2 px 线 3.4），
    改查够不够细长（长宽比到 8）；长度范围、宽的上限照查。
    """
    if min_hist is None:
        min_hist = MIN_HIST             # 不给就是模块常数（0.5，和原来的默认值一样）
    if thin:
        size_ok = (size_range(app, "length", region)[0] <= fp["length"] <= size_range(app, "length", region)[1]
                   and fp["width"] <= size_range(app, "width", region)[1] and elongation(fp) >= THIN_MIN_ELONG)
    else:
        size_ok = all(lo <= fp[k] <= hi for k in ("length", "width", "area") for lo, hi in [size_range(app, k, region)])
    hists = np.atleast_2d(app["hists"]) if "hists" in app else np.atleast_2d(app["hist"])
    score = float(max(np.minimum(fp["hist"], h).sum() for h in hists))
    pose = pose_of(fp, app, vp)
    # 面积要对得上认出的姿态；姿态分不清（pose_rivals）时，对得上其中任何一种就行
    ranges = [pose_area_range(app, p, region) for p in [pose["pose"], *pose.get("pose_rivals", [])]]
    pose_size_ok = thin or any(r is None or r[0] <= fp["area"] <= r[1] for r in ranges)
    return dict(match=bool(size_ok and pose_size_ok and score >= min_hist), size_ok=bool(size_ok), pose_size_ok=bool(pose_size_ok),
                hist_score=round(score, 3), **pose)


def pose_area_range(app: dict, pose: str | None, region: str | None) -> list[float] | None:
    """认出的摆放姿态在这个区域的登记照片的面积范围（同样放宽 margin）。没有这个姿态、这个区域的照片就是 None（不查）。

    整体的尺寸范围是几种姿态合在一起的，太宽：2026-12-07 22:17 真机，药盒的一端（478 px）在杯子的整体范围里（285–1207），
    被当成立着的杯子抓过去；立着的杯子在起点区登记的是 820 px，放宽后下限 492，按姿态查就不算。
    同一批 12-06/07 有原图的定位里（杯子、瓶子），除了已知认错或连块的 3 次，其余 15 次面积是同姿态登记照片的 0.81–1.05 倍。
    姿态分不清时几种都算，所以 03:19 瓶子连着杯子的那块（2382 px，读成立着、也可能是躺着）照样拦不住：躺着的瓶子登记到 1726 px。
    """
    if not pose or region is None or "regions" not in app:
        return None
    vals = [float(a) for a, r, p in zip(app.get("areas", []), app["regions"], app.get("poses", [])) if str(r) == region and str(p) == pose]
    if not vals:
        return None
    m = float(app.get("margin", 0.4))
    return [min(vals) * (1 - m), max(vals) * (1 + m)]


def save_appearance(path, app: dict) -> None:
    """外观记录存成 .npz（放在 libraries/objects/<id>/appearance.npz，只有数，不含照片）。"""
    np.savez(path, **{k: np.asarray(app[k]) for k in ("length", "width", "area", "hist", "hists", "n_photos", "margin", "poses", "elong", "angles",
                                                     "lengths", "widths", "areas", "regions") if k in app})
