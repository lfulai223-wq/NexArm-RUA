#!/usr/bin/env python3
"""离线检查"从 1–3 张近照学会读边缘"：用项目二存档的手腕照片（只读），对照是项目二自己的读数。

    .venv/bin/python scripts/eval_wrist_reader.py

数据：项目二 outputs/agent_runs/log.jsonl 里每条 wrist 命令的原始照片和它当时自动读出的左右边缘（只认药盒的读法）。
做法：随机抽 n 张当"登记照片"（用项目二的读数当人标的边缘），学颜色和宽度，在其余照片上读，和项目二的读数比。
项目二的读数不是真值；这里量的是：推广后的读法在它擅长的物体上有没有退步。
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np

from nexarm_rt import config, library, wrist

P2 = Path(config.machine()["p2"]["root"]).expanduser()


def main() -> None:
    geom = library.scene("desk_v1")["wrist"]
    rows = []
    for line in (P2 / "outputs/agent_runs/log.jsonl").open(errors="ignore"):
        if '"auto_edges"' not in line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        e = d.get("auto_edges") or {}
        if e.get("ok") and d.get("raw") and Path(d["raw"]).exists():
            rows.append((d["raw"], float(e["left"]), float(e["right"])))
    rng = random.Random(0)
    rng.shuffle(rows)
    test = rows[:400]
    imgs = {r[0]: cv2.imread(r[0]) for r in test}
    out = dict(archived_readings=len(rows), test_images=len(test), gap_ok_px=geom["gap_ok_px"], by_n={})
    for n in (1, 3, 10):
        accs = []
        for rep in range(10):
            train = rng.sample(rows[400:], n)
            model = wrist.learn([(cv2.imread(p), l, r) for p, l, r in train], geom)
            read = err = agree = unsafe = 0
            for p, l, r in test:
                e = wrist.read_edges(imgs[p], model, geom)
                if not e["ok"]:
                    continue
                read += 1
                err += max(abs(e["left"] - l), abs(e["right"] - r)) <= 10
                mine = wrist.gaps(e, geom)["clear"]
                theirs = wrist.gaps(dict(left=l, right=r), geom)["clear"]
                agree += mine == theirs
                unsafe += mine and not theirs          # 我说可以下降、项目二说不行：危险的那种不一致
            accs.append((read / len(test), err / max(read, 1), agree / max(read, 1), unsafe / max(read, 1)))
        a = np.array(accs)
        out["by_n"][n] = dict(read_rate=[round(float(a[:, 0].mean()), 3), round(float(a[:, 0].min()), 3)],
                              edges_within_10px=[round(float(a[:, 1].mean()), 3), round(float(a[:, 1].min()), 3)],
                              gap_rule_agrees=[round(float(a[:, 2].mean()), 3), round(float(a[:, 2].min()), 3)],
                              says_clear_when_p2_says_not=[round(float(a[:, 3].mean()), 4), round(float(a[:, 3].max()), 4)])
    out["note"] = "每个 n 重复 10 次随机登记；每项是 [平均, 最差]（最后一项是 [平均, 最大]）"
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
