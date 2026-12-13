#!/usr/bin/env python3
"""离线拟合项目二手教表（GraspMap）在起点区的开环落点误差场 L(x, y)，写进场景库的 landing_field.json。只读，不碰硬件。

L = 机械臂按手教表去某个点时，夹爪实际落在哪 − 这个点（支架相机基准像素）。数据是药盒的"look → 第一次 align"：
look 找到药盒中心 c、朝向 a，项目二 hover 过去（带它自己的 hover_bias 前馈 ff），第一次 align 在手腕相机里量出还差 e 像素、
按增益 g 换算成基准像素。要挪的总量（沿药盒短边 n = (−sin a, cos a)）o = −e/g + ff，所以 L(c)·n = −o。
药盒朝向各不一样，各个 n 合起来就能定出二维的 L。线性场：L = (wx·f, wy·f)，f = [1, u, v]，u = (x − 310)/60，v = (y − 200)/50
（项目二的 START_NORM），岭回归 0.5（常数项不罚）。配对规则和项目二 fit_hover_bias.py 一样（look 之后、nudge 之前的第一次 align）。

数据来源：项目二自己的运行记录 outputs/agent_runs/log.jsonl，加这个仓库 runs/*/p2/commands.jsonl（适配器发给项目二的每条命令和结果）。
用法：
  .venv/bin/python -B scripts/fit_landing_field.py                  # 只打印：系数、残差、留一法、B / C / D 格的 L
  .venv/bin/python -B scripts/fit_landing_field.py --write          # 再写 libraries/scenes/desk_v1/landing_field.json
项目二的 grasp_map.py 只在这个进程里按文件加载（不写 __pycache__），项目二的目录一个字节不写。
2026-12-12 的分析（after-12-06，n = 49）：wx = [−0.801, −8.252, 0.234]，wy = [−2.674, 4.999, −4.891]，rms 4.6 px。
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True      # 加载项目二的 grasp_map.py 之前：不在它的目录里留 __pycache__

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from nexarm_rt import config  # noqa: E402
from nexarm_rt.backends.p2_launch import closing_axis, landing_at, landing_shift  # noqa: E402

P2_FILES = ("agent/calibration/teach_points.jsonl", "agent/grasp_map.py")     # 场跟着这两份走：手教表或拟合方式一改，场就作废
CELLS = {"B": (339.6, 238.5), "C": (310.6, 154.3), "D": (244.8, 244.8)}         # evals/t1_1212 的三个格子（基准像素）


def p2_grasp_map(root: Path):
    spec = importlib.util.spec_from_file_location("p2_grasp_map", root / "agent" / "grasp_map.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def p2_log_events(path: Path):
    for line in path.open():
        try:
            x = json.loads(line)
        except json.JSONDecodeError:
            continue
        yield x


def runs_events(path: Path):
    """适配器的 commands.jsonl → 和项目二日志同样的一行：time（本地时间，秒）、cmd、结果的各项。"""
    for line in path.open():
        try:
            x = json.loads(line)
        except json.JSONDecodeError:
            continue
        r = x.get("result") or {}
        if not isinstance(r, dict) or not x.get("words"):
            continue
        yield dict(r, time=datetime.fromtimestamp(float(x["t"])).isoformat(timespec="seconds"), cmd=[str(w) for w in x["words"]])


def pairs(events, src: str) -> list[dict]:
    """look（起点区、找到了）→ 之后第一次 align（中间没有 nudge、rtlocate、rtaim、别的 look）。"""
    rows, look, waiting = [], None, False
    for x in events:
        c0 = (x.get("cmd") or [None])[0]
        if c0 == "look":
            look, waiting = (x, True) if ("--pad" not in x["cmd"] and x.get("found")) else (None, False)
            continue
        if c0 in ("rtlocate", "rtaim"):
            look, waiting = None, False
            continue
        if c0 == "nudge" and waiting:
            waiting = False
        if c0 == "align" and waiting and look is not None and x.get("error_px") is not None:
            waiting = False
            rows.append(dict(time=x["time"], src=src, c=[float(v) for v in look["center_ref"]], a=float(look["angle_deg"]),
                             ff=float(look.get("feedforward_ref") or 0.0), e=float(x["error_px"]), g=x.get("gain")))
    return rows


def gather(root: Path, runs: Path) -> list[dict]:
    rows = pairs(p2_log_events(root / "outputs" / "agent_runs" / "log.jsonl"), "p2_log")
    for f in sorted(runs.glob("*/p2/commands.jsonl")):
        meta = f.parents[1] / "run.yaml"
        if meta.exists() and "backend: p2\n" not in meta.read_text():      # 只要真机：p2fake、mock 的不算
            continue
        rows += pairs(runs_events(f), f.parents[1].name)
    seen, out = set(), []
    for r in rows:
        key = (r["time"], tuple(r["c"]))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def norm_time(s: str) -> str:
    return s.replace(" ", "T")


def fit(rows: list[dict], norm, ridge: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """L·n = −o 的岭回归：返回 (w（6 个：wx 再 wy）, 设计矩阵, 目标)。"""
    x0, sx, y0, sy = norm
    M, y = [], []
    for r in rows:
        a = np.radians(r["a"])
        n = np.array([-np.sin(a), np.cos(a)])
        f = np.array([1.0, (r["c"][0] - x0) / sx, (r["c"][1] - y0) / sy])
        M.append(np.r_[n[0] * f, n[1] * f])
        y.append(-r["o"])
    M, y = np.array(M), np.array(y)
    R = ridge * np.eye(6)
    R[0, 0] = R[3, 3] = 0.0
    return np.linalg.solve(M.T @ M + R, M.T @ y), M, y


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--since", default="2026-12-06T00:00", help="只用这以后的配对（本地时间，含）")
    ap.add_argument("--until", default="2026-12-12T16:41", help="只用这以前的配对（本地时间，按给的精度含这一分钟）")
    ap.add_argument("--ridge", type=float, default=0.5)
    ap.add_argument("--threshold-px", type=float, default=8.0, help="写进文件：|L·n| 到这个数才修正（约 1.7 倍残差）")
    ap.add_argument("--clip-px", type=float, default=20.0, help="写进文件：修正量上限（项目二的 ALIGN_TOTAL_MAX）")
    ap.add_argument("--iterations", type=int, default=5, help="写进文件：精确解最多迭代几步")
    ap.add_argument("--wrist-rel", type=int, default=-94, help="打印用：瓶子手腕固定在 底座 + 这么多计数（物体库 toner 的 align.wrist_rel）")
    ap.add_argument("--scene", default="desk_v1")
    ap.add_argument("--write", action="store_true", help="写场景库的 landing_field.json")
    a = ap.parse_args()
    root = Path(config.machine()["p2"]["root"]).expanduser()
    gm_mod = p2_grasp_map(root)
    norm = tuple(float(v) for v in gm_mod.START_NORM)
    since, until = norm_time(a.since), norm_time(a.until)

    rows = [r for r in gather(root, config.runs_dir()) if r["g"] not in (None, 0)
            and since <= r["time"][:len(since)] and r["time"][:len(until)] <= until]
    for r in rows:
        r["o"] = -r["e"] / float(r["g"]) + r["ff"]          # 沿 n 要挪的总量（基准像素，和 align 挪的同号）
    if len(rows) < 12:
        raise SystemExit(f"窗口 {since} .. {until} 里只有 {len(rows)} 对，不拟合")
    w, M, y = fit(rows, norm, a.ridge)
    rms = float(np.sqrt(np.mean((y - M @ w) ** 2)))
    loo = []
    for i in range(len(rows)):
        wi, _, _ = fit(rows[:i] + rows[i + 1:], norm, a.ridge)
        loo.append(float(M[i] @ wi - y[i]))
    loo_rms = float(np.sqrt(np.mean(np.square(loo))))
    srcs = sorted({r["src"] for r in rows})
    F = dict(norm=list(norm), wx=[round(float(v), 4) for v in w[:3]], wy=[round(float(v), 4) for v in w[3:]],
             threshold_px=a.threshold_px, clip_px=a.clip_px, iterations=a.iterations)
    print(json.dumps(dict(n=len(rows), wx=F["wx"], wy=F["wy"], rms_px=round(rms, 2), loo_rms_px=round(loo_rms, 2),
                          first=min(r["time"] for r in rows), last=max(r["time"] for r in rows),
                          from_p2_log=sum(r["src"] == "p2_log" for r in rows), from_runs=sum(r["src"] != "p2_log" for r in rows)),
                     ensure_ascii=False))
    gm = gm_mod.GraspMap(gm_mod.load())
    nb, ab = closing_axis(gm, 0.0, a.wrist_rel, gm_mod.CPD)
    print(f"瓶子（手腕 = 底座 {a.wrist_rel:+d} 计数）的合爪方向：手教表里配这个转角的药盒朝向 {ab:.1f}°，n = ({nb[0]:+.3f}, {nb[1]:+.3f})")
    for name, xy in CELLS.items():
        L = landing_at(F, xy)
        s = landing_shift(F, xy, nb, a.clip_px)
        print(f"  {name} {xy}: L = ({L[0]:+.1f}, {L[1]:+.1f})  |L| = {np.hypot(*L):.1f}  L·n瓶子 = {L @ nb:+.1f}  "
              f"修正 {'是' if s['applied'] else '否'} shift = {s['shift']}  ({s['iterations']} 步{'，被截' if s['clipped'] else ''})")
    print(f"留一法：rms {loo_rms:.2f} px，最大 |误差| {max(abs(v) for v in loo):.1f} px（拟合残差 rms {rms:.2f}）")
    if not a.write:
        return
    out = config.lib_dir() / "scenes" / a.scene / "landing_field.json"
    doc = dict(
        id=f"{a.scene}_landing_{datetime.now():%Y%m%d}",
        note=("项目二 26 点手教表在起点区的开环落点误差场：L(x, y) = 按手教表去 (x, y) 时夹爪实际落点 − (x, y)，基准像素。"
              "立着的瓶子和杯子（物体库 poses.upright.aim_correct: landing_field）在悬停之前沿合爪方向 n 抵消它：|L·n| ≥ threshold_px 才修，"
              "解 q = p − (L(q)·n) n，超过 clip_px 截到 clip_px。数据是药盒 look → 第一次 align 的配对（药盒自己有项目二的 hover_bias 和对正，不用这个）。"
              "什么时候作废：项目二的手教表（teach_points.jsonl）或 grasp_map.py 改了（下面的哈希对不上，启动器拒绝，code landing_field_stale）；"
              "支架相机被碰动、重新标定、机械臂拆装（哈希看不出来，要本人想着重拟）。重拟：scripts/fit_landing_field.py --write。"),
        model="linear", norm=F["norm"], wx=F["wx"], wy=F["wy"], ridge=a.ridge, n=len(rows), rms_px=round(rms, 2), loo_rms_px=round(loo_rms, 2),
        window=dict(since=since, until=until),
        sources=dict(p2_log="outputs/agent_runs/log.jsonl（项目二）", runs="runs/*/p2/commands.jsonl（这个仓库，只算 backend: p2）",
                     pairs_p2_log=sum(r["src"] == "p2_log" for r in rows), runs_used=[s for s in srcs if s != "p2_log"]),
        p2_sha256={name: sha256(root / name) for name in P2_FILES},
        threshold_px=a.threshold_px, clip_px=a.clip_px, iterations=a.iterations,
        fitted=datetime.now().isoformat(timespec="seconds"), by="scripts/fit_landing_field.py")
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    print(f"写了 {out}")


if __name__ == "__main__":
    main()
