#!/usr/bin/env python3
"""离线检查"1–3 张照片登记一个物体"这条路，用项目二已有的手教照片（只读），不碰相机和机械臂。

    .venv/bin/python scripts/eval_registration.py [--json out.json]

数据：项目二 outputs/agent_teach/ 里 2026-11-25 夜里那一场的 20 张原始照片（药盒在起点区 20 个位置，相机没动过），
和 agent/calibration/teach_points.jsonl 里项目二当时记下的中心、朝向、长、宽。

问三个问题：
  1. 做差得到的中心、朝向，和项目二的颜色检测差多少？（项目二的结果不是真值，这是一致性，不是精度。）
  2. 轮廓的长、宽、面积在不同位置、不同朝向下有多稳？（登记时放宽多少才够。）
  3. 只用 1–3 张照片登记，其余照片里能不能把它找出来、会不会挑错成别的变化块（机械臂、影子）？
答不了的：能不能把它和别的物体分开。手头没有第二种物体的照片。
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import cv2
import numpy as np

from nexarm_rt import config, register

P2 = Path(config.machine()["p2"]["root"]).expanduser()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--exclude", type=int, nargs="*", default=[], help="不用的手教点编号（例如机械臂姿态不一样、和药盒连成一块的那张）")
    a = ap.parse_args()
    pts = [json.loads(l) for l in (P2 / "agent/calibration/teach_points.jsonl").read_text().splitlines()]
    pts = [p for p in pts if p["time"].startswith(("20261125", "20261126")) and p["point"] not in a.exclude]
    imgs = [register.small(cv2.imread(str(P2 / "outputs/agent_teach" / p["image"]))) for p in pts]
    empty = register.background(imgs)
    ref = np.array([p["box"]["center_ref"] for p in pts])
    # 只在起点区附近找：项目二记录的中心范围往外放 60 像素（原始画面和基准画面只差一个很小的仿射）
    lo, hi = ref.min(0) - 60, ref.max(0) + 60
    roi = [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]
    cands = [register.candidates(i, empty, roi) for i in imgs]
    # 哪一块是药盒：离项目二记录的中心最近的那块（40 像素以内）。相当于登记时人看一眼确认。
    truth = []
    for cs, c0 in zip(cands, ref):
        near = [c for c in cs if np.linalg.norm(np.array(c["center"]) - c0) < 40]
        truth.append(min(near, key=lambda c: np.linalg.norm(np.array(c["center"]) - c0)) if near else None)
    found = [k for k, t in enumerate(truth) if t is not None]
    out = dict(photos=len(pts), box_blob_found=len(found), photos_with_extra_blobs=int(sum(len(c) > 1 for c in cands)),
               largest_blob_is_box=int(sum(t is not None and t is cs[0] for t, cs in zip(truth, cands))))

    # 1. 和项目二的一致性：先拟合一个仿射（原始画面 → 基准画面），看残差
    mine = np.array([truth[k]["center"] for k in found])
    A, *_ = np.linalg.lstsq(np.c_[mine, np.ones(len(mine))], ref[found], rcond=None)
    res = np.linalg.norm(np.c_[mine, np.ones(len(mine))] @ A - ref[found], axis=1)
    dang = np.array([(truth[k]["angle"] - pts[k]["box"]["angle_ref"] + 90) % 180 - 90 for k in found])
    dang_c = (dang - np.median(dang) + 90) % 180 - 90
    out["center_vs_p2_px"] = dict(raw_offset_median=round(float(np.median(np.linalg.norm(mine - ref[found], axis=1))), 1),
                                  after_affine_median=round(float(np.median(res)), 2), after_affine_max=round(float(res.max()), 2))
    out["angle_vs_p2_deg"] = dict(offset=round(float(np.median(dang)), 1), median_abs=round(float(np.median(np.abs(dang_c))), 1),
                                  max_abs=round(float(np.abs(dang_c).max()), 1))

    # 2. 轮廓尺寸的稳定性
    for key in ("length", "width", "area"):
        v = np.array([truth[k][key] for k in found])
        p2v = np.array([pts[k]["box"][key] for k in found])
        out[f"{key}_px"] = dict(min=round(float(v.min()), 1), median=round(float(np.median(v)), 1), max=round(float(v.max()), 1),
                                spread=round(float(v.max() / v.min()), 2), p2_median=round(float(np.median(p2v)), 1))

    # 3. n 张登记、其余照片里定位：挑出来的那块必须就是药盒那块才算对；挑了别的块算"认错"
    def trial(combo, margin):
        app = register.build_appearance([truth[k] for k in combo], margin)
        ok = wrong = 0
        rest = [k for k in found if k not in combo]
        for k in rest:
            got = register.locate(imgs[k], empty, app, roi)
            if got is not None and np.allclose(got["center"], truth[k]["center"]):
                ok += 1
            elif got is not None:
                wrong += 1
        return ok / len(rest), wrong

    rng = random.Random(0)
    out["locate_after_registration"] = {}
    for n in (1, 2, 3):
        combos = list(itertools.combinations(found, n))
        rng.shuffle(combos)
        for margin in (0.25, 0.4):
            r = [trial(c, margin) for c in combos[:200]]
            rates = [x[0] for x in r]
            out["locate_after_registration"][f"{n}_photos_margin_{margin}"] = dict(
                splits=len(r), mean=round(float(np.mean(rates)), 3), min=round(float(min(rates)), 3),
                splits_all_found=int(sum(x == 1.0 for x in rates)), wrong_blob_picked=int(sum(x[1] for x in r)))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
