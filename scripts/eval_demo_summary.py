#!/usr/bin/env python3
"""离线检查 nexarm_rt.demo.summarise：拿项目二存档的示范（只读），看它读出的"夹住时夹爪读数"和采集时记在 meta.json 里的差多少。

用法：.venv/bin/python scripts/eval_demo_summary.py [数据目录 ...]     默认 pad_script_raw 和 pad_teleop_raw
"""

import json
import sys
from pathlib import Path

import numpy as np

from nexarm_rt import config, demo

ROOT = Path(config.machine()["p2"]["root"]).expanduser() / "data"


def main() -> None:
    for name in sys.argv[1:] or ["pad_script_raw", "pad_teleop_raw"]:
        eps = sorted((ROOT / name).glob("ep_*/joints.txt"))
        diffs, bad, grasp_spread, holds, pose_err, rel_dt = [], [], [], [], [], []
        for j in eps:
            s = demo.summarise(j)
            meta = json.loads((j.parent / "meta.json").read_text())
            ref = (meta.get("grip") or {}).get("reading")
            if not s["ok"]:
                bad.append((j.parent.name, s["error"]))
                continue
            if ref is not None:
                diffs.append(s["hold_reading"] - ref)
            grasp_spread.append(s["held_s"])
            holds.append(s["hold_reading"])
            _, w = demo.parse(j)
            k = int(np.searchsorted(w[:, 0], s["t_close"])) - 1          # 合爪开始前最后一条指令：脚本示范里就是抓取位的目标
            pose_err.append(float(np.abs(np.array(s["grasp_joints"]) - w[k, 1:6]).max()))
            t_rel = (meta.get("teleop") or {}).get("t_release")
            if t_rel:
                rel_dt.append(t_rel - s["t_release"])
        d = np.array(diffs, float)
        print(json.dumps(dict(dataset=name, episodes=len(eps), read_ok=len(eps) - len(bad), with_reference=len(d),
                              hold_reading_minus_meta=None if not len(d) else dict(
                                  median=float(np.median(d)), p5=float(np.percentile(d, 5)), p95=float(np.percentile(d, 95)),
                                  max_abs=float(np.abs(d).max()), within_5=round(float((np.abs(d) <= 5).mean()), 3)),
                              hold_reading=dict(median=float(np.median(holds)), min=float(np.min(holds)), max=float(np.max(holds))),
                              grasp_pose_vs_last_command=dict(median=float(np.median(pose_err)), p95=float(np.percentile(pose_err, 95)),
                                                              max=float(np.max(pose_err))),
                              takeover_after_release_s=None if not rel_dt else dict(
                                  median=round(float(np.median(rel_dt)), 2), min=round(float(np.min(rel_dt)), 2), max=round(float(np.max(rel_dt)), 2)),
                              held_s_median=None if not grasp_spread else float(np.median(grasp_spread)),
                              failed=bad[:5]), ensure_ascii=False))


if __name__ == "__main__":
    main()
