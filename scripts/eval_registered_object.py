#!/usr/bin/env python3
"""离线检查一个用照片登记的物体：只用其中 n 张登记，其余的照片里找不找得回同一块（中心差 5 px 以内）。不碰硬件，只读库里的照片。

用法：.venv/bin/python scripts/eval_registered_object.py earcase
"""

import json
import sys
from itertools import combinations

import cv2
import numpy as np

from nexarm_rt import config, register


def main() -> None:
    oid = sys.argv[1]
    odir = config.lib_dir() / "objects" / oid
    reg = json.loads((odir / "registration.json").read_text())
    sdir = config.lib_dir() / "scenes" / reg["scene"]
    photos = reg["photos"]
    imgs = [cv2.imread(str(odir / p["file"])) for p in photos]
    empties = {r: cv2.imread(str(sdir / f"empty_{r}.png")) for r in {p["region"] for p in photos}}
    fps = [dict(p, hist=np.asarray(p["hist"], np.float32)) for p in photos]

    def found(app: dict, k: int) -> bool:
        got = register.locate(imgs[k], empties[photos[k]["region"]], app)       # 不限范围：整幅画面里找
        return got is not None and float(np.hypot(got["center"][0] - fps[k]["center"][0], got["center"][1] - fps[k]["center"][1])) < 5

    pairs = [float(np.minimum(fps[i]["hist"], fps[j]["hist"]).sum()) for i, j in combinations(range(len(fps)), 2)]
    out = dict(object=oid, photos=len(photos), times=[photos[0]["time"], photos[-1]["time"]],
               length_px=[round(min(p["length"] for p in photos), 1), round(max(p["length"] for p in photos), 1)],
               width_px=[round(min(p["width"] for p in photos), 1), round(max(p["width"] for p in photos), 1)],
               area_px=[round(min(p["area"] for p in photos)), round(max(p["area"] for p in photos))],
               hist_pairs=None if not pairs else dict(min=round(min(pairs), 3), median=round(float(np.median(pairs)), 3), max=round(max(pairs), 3)),
               held_out={})
    for n in range(1, min(3, len(photos) - 1) + 1):
        ok = tot = 0
        for train in combinations(range(len(photos)), n):
            app = register.build_appearance([fps[i] for i in train])
            for k in range(len(photos)):
                if k not in train:
                    tot, ok = tot + 1, ok + found(app, k)
        out["held_out"][f"register_with_{n}"] = dict(found=ok, of=tot)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
