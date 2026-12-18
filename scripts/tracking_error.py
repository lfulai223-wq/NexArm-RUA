"""从真机运行日志统计各关节"指令和读数差多少"（只读，不碰硬件，不进执行路径）。

    .venv/bin/python scripts/tracking_error.py                       # 打印
    .venv/bin/python scripts/tracking_error.py --out runs/calib/tracking_error.json

"自建模 / 自校准"方向的第二件离线小事（本人 2026-12-18 定）。用的都是已经记下来的数：

1. **静差**：`runs/**/p2/arm_hold.jsonl`（2026-12-09 起，启动器每次开串口记一行，`p2_launch.install_hold`）。
   `last` 是上一条命令最后发出去的指令，`reading` 是这一条命令开串口时的第一次读数，`age` 是两者隔了多少秒。
   读数 − 指令就是机械臂停着、扛着自重时差多少。"上一条指令"有两种来历，分开报：前一条命令走到的目标（走到以后的差），
   和前一条命令开串口时没保持、把目标重设成读数（重设以后又变了多少）。
2. **运动中的最大滞后**：`runs/**/p2/commands.jsonl` 里 `hover`、`carry` 结果的 `max_lag`
   （项目二每个周期算的 |指令 − 读数|，取 5 个关节、整段轨迹的最大值），和跟不上指令急停（`fault: tracking`）的次数。
3. **到停靠位**：`park` 结果里的读数减停靠位指令（`machine.yaml` 的 `p2.park.joints`），是刚走到时的差。

**读的时候要知道的限制**
- 静差只在机械臂去过的姿态上有数（停靠位、起点区上方、垫子上方），不是按工作空间扫出来的。
- 主口径只算"保持了上一条指令"的那些行：条件是 5 个关节都离指令 30 计数以内、600 秒以内，所以分布在 ±30 处被截断；
  超出的（`too_far`：断过电、手扳过、夹着东西顶住，分不开）单独数个数，不算进分布。
- 读数本身的分辨率：舵机手册写精度 0.3°（约 3.4 计数），没有回差的数。
- 换算成 mm 用的是 `scripts/fk_check.py` 的名义模型（商家固件约定，没有独立真值），只当量级看。
- 关节编号是上层用的那套（12-05 肩关节拆装之前的）；项目二 `robot.Arm` 读写的就是这套，换算在更底下一层。
- 带 `fake_*` 文件的目录是假硬件（p2fake）跑的，不算。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np

from nexarm_rt import config

JOINTS = ("底座", "肩", "肘", "腕俯仰", "腕旋转")
SERVO_RES = 3.4                 # 舵机手册的精度 0.3° 约合的计数
PARK_NEAR = 60                  # 指令离停靠位每个关节都在这么多计数以内，算"在停靠位"（和适配器 view 用的一样）
AGE_BINS = ((0.0, 5.0), (5.0, 60.0), (60.0, 600.0))


def _fk():
    spec = importlib.util.spec_from_file_location("fk_check", Path(__file__).with_name("fk_check.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def real_dirs(runs: Path, name: str) -> list[Path]:
    """runs 下面所有真机跑出来的 p2/<name>（同目录有 fake_* 的是假硬件，跳过）。"""
    return [f for f in sorted(runs.rglob(f"p2/{name}")) if not any(f.parent.glob("fake_*"))]


def read_jsonl(f: Path) -> list[dict]:
    out = []
    try:
        lines = f.read_text().splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict):
            out.append(r)
    return out


def dist(v) -> dict:
    """一组带符号的数：个数、中位数、均值、5/95 分位、|.| 的中位数、90 分位、最大。"""
    v = np.asarray(v, float)
    if not len(v):
        return dict(n=0)
    a = np.abs(v)
    return dict(n=int(len(v)), median=float(np.median(v)), mean=float(v.mean()), p5=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)),
                abs_median=float(np.median(a)), abs_p90=float(np.percentile(a, 90)), abs_max=float(a.max()),
                within_res=float((a <= SERVO_RES).mean()))


def hold_rows(runs: Path) -> tuple[list[dict], dict]:
    """所有真机的开串口记录，按时间排成一条链（启动器的保持记录是所有命令共用的一份），并给每行标上它那条"上一条指令"是怎么来的。

    origin：`moved` = 前一条命令把机械臂走到了一个新目标（读数 − 指令是走到以后的差）；
    `reset` = 前一条命令开串口时没保持、把目标重设成了当时的读数，之后没再动（读数 − 指令是重设以后又变了多少）；
    前一条命令原样保持了指令的，沿用再前面的来源，`repeat` 记它是第几次看同一条指令。`after` 是定下这条指令的那条命令。
    分不出来的情况：项目二自己的 `grip`、`pick` 合爪、`move` 在命令中途从读数重新出发，这里会算成 `moved`，
    所以 `pick` 之后那些行的差接近 0 不说明到位准（"走到别的目标以后"里有 60 行这样的），按命令细分时只列 hover、descend。
    """
    files = real_dirs(runs, "arm_hold.jsonl")
    seen, chain, why = set(), [], Counter()
    for f in files:
        for r in read_jsonl(f):
            key = (r.get("t"), r.get("word"))
            if key in seen or len(r.get("reading") or []) < 5:       # 同一行被拷到别处（备份目录）时只算一次
                continue
            seen.add(key)
            chain.append(r)
    chain.sort(key=lambda r: r["t"])
    rows, origin, after, repeat, prev = [], None, None, 0, None
    for r in chain:
        held = r.get("used") is True and len(r.get("last") or []) >= 5
        if held:
            last = [int(v) for v in r["last"][:5]]
            linked = prev is not None and float(r["t"]) - float(r.get("age", 0.0)) >= float(prev["t"]) - 1.0   # 指令确实是前一行那条命令之后写的
            if linked and prev.get("used") is True and last == [int(v) for v in prev["sent"][:5]]:
                repeat += 1                                           # 前一条命令没改指令：同一条指令又看了一次
            elif linked and last == [int(v) for v in prev["reading"][:5]]:
                origin, after, repeat = "reset", prev["word"], 0
            else:
                origin, after, repeat = "moved", (prev["word"] if linked else "?"), 0
            rows.append(dict(r, origin=origin, after=after, repeat=repeat,
                             prev_reading=prev["reading"][:5] if repeat else None, prev_t=prev["t"] if repeat else None))
        else:
            why[r.get("why") or "?"] += 1
        prev = r
    return rows, dict(files=len(files), not_held=dict(why))


def static_report(rows: list[dict], park: list[int], fk) -> dict:
    cmd = np.array([r["last"][:5] for r in rows], float)
    err = np.array([r["reading"][:5] for r in rows], float) - cmd
    moved = np.array([r["origin"] == "moved" for r in rows])
    reset = np.array([r["origin"] == "reset" for r in rows])
    first = np.array([r["repeat"] == 0 for r in rows])
    at_park = (cmd == np.asarray(park, float)).all(axis=1)
    near_park = (np.abs(cmd - np.asarray(park, float)) <= PARK_NEAR).all(axis=1)
    after = np.array([r["after"] for r in rows])

    def block(m) -> dict:
        out = {JOINTS[j]: dist(err[m, j]) for j in range(5)}
        out["n"] = int(m.sum())
        if m.any():
            d = np.array([fk.jacobian(c[:4]) @ e[:4] for c, e in zip(cmd[m], err[m])])
            n = np.linalg.norm(d, axis=1)
            out["指尖_mm"] = dict(dist_median=float(np.median(n)), dist_p90=float(np.percentile(n, 90)), dz_median=float(np.median(d[:, 2])),
                                dz_p5=float(np.percentile(d[:, 2], 5)), dz_p95=float(np.percentile(d[:, 2], 95)))
        return out

    creep = {}
    rep = [r for r in rows if r["repeat"] and not r.get("released")]
    for lo, hi in AGE_BINS:
        d = np.array([np.array(r["reading"][:5], float) - np.array(r["prev_reading"], float) for r in rep if lo <= r["t"] - r["prev_t"] < hi])
        creep[f"{lo:g}-{hi:g}s"] = dict(n=int(len(d)), **({} if not len(d) else {JOINTS[j]: dict(mean=float(d[:, j].mean()), p5=float(np.percentile(d[:, j], 5)),
                                                                                         p95=float(np.percentile(d[:, j], 95))) for j in (1, 2, 3)}))
    days: dict[str, list] = {}
    for r, e, ok in zip(rows, err, moved & first & ~near_park):
        if ok:
            days.setdefault(_day(r["t"]), []).append(e)
    return dict(
        n=len(rows), t_first=_day(min(r["t"] for r in rows)), t_last=_day(max(r["t"] for r in rows)),
        moved_park=block(moved & at_park), moved_elsewhere=block(moved & first & ~near_park),
        moved_after={w: block(moved & first & ~near_park & (after == w)) for w in ("hover", "descend")},
        reset=block(reset & first), creep=creep,
        by_day={d: dict(n=len(v), **{JOINTS[j]: float(np.median(np.array(v)[:, j])) for j in (1, 2, 3)}) for d, v in sorted(days.items())},
    )


def _day(t: float) -> str:
    from datetime import datetime

    return datetime.fromtimestamp(float(t)).strftime("%Y-%m-%d")


def moving_report(runs: Path, park: list[int]) -> dict:
    lag: dict[str, list[int]] = {"hover": [], "carry": []}
    faults, arrive, seen, n_files = [], [], set(), 0
    for f in real_dirs(runs, "commands.jsonl"):
        n_files += 1
        for r in read_jsonl(f):
            words, res = r.get("words") or [], r.get("result")
            if not words or not isinstance(res, dict):
                continue
            key = (r.get("t"), words[0])
            if key in seen:
                continue
            seen.add(key)
            w = words[0]
            if w in lag and isinstance(res.get("max_lag"), (int, float)):
                lag[w].append(int(res["max_lag"]))
            if res.get("fault") == "tracking":
                faults.append(dict(day=_day(r["t"]), word=w, joint=int(res.get("joint", -1)) + 1, lag=res.get("lag")))
            if w == "park" and res.get("at") == "park" and len(res.get("joints") or []) >= 5:
                e = np.array(res["joints"][:5], float) - np.asarray(park, float)
                if np.abs(e).max() <= 100:               # 12-07 之前的停靠位是另一个姿态，那些行不比
                    arrive.append(e)
    arrive = np.array(arrive) if arrive else np.zeros((0, 5))
    return dict(files=n_files, max_lag={w: dist(v) for w, v in lag.items()}, tracking_faults=faults,
                park_arrival=dict(n=int(len(arrive)), **{JOINTS[j]: dist(arrive[:, j]) for j in range(5)}))


def report(runs: Path) -> dict:
    park = [int(v) for v in config.machine()["p2"]["park"]["joints"]]
    rows, meta = hold_rows(runs)
    out: dict = dict(runs=str(runs), park=park, hold=meta)
    out["static"] = static_report(rows, park, _fk()) if rows else dict(n=0)
    out["moving"] = moving_report(runs, park)
    return out


def _line(name: str, d: dict) -> str:
    if not d.get("n"):
        return f"  {name:<4} 没有数据"
    return (f"  {name:<4} n={d['n']:<4d} 中位数 {d['median']:+6.1f}  均值 {d['mean']:+6.1f}  5–95 分位 {d['p5']:+6.1f} … {d['p95']:+6.1f}  "
            f"|差| 中位数 {d['abs_median']:4.1f}、90 分位 {d['abs_p90']:4.1f}、最大 {d['abs_max']:4.0f}  ≤{SERVO_RES} 计数的占 {d['within_res'] * 100:3.0f}%")


def _block(name: str, b: dict) -> None:
    print(f"[{name}]（{b['n']} 行）")
    if not b["n"]:
        return
    for j in JOINTS:
        print(_line(j, b[j]))
    t = b["指尖_mm"]
    print(f"  按名义模型换算到指尖：|位移| 中位数 {t['dist_median']:.1f} mm、90 分位 {t['dist_p90']:.1f} mm；"
          f"高度 中位数 {t['dz_median']:+.1f} mm（5–95 分位 {t['dz_p5']:+.1f} … {t['dz_p95']:+.1f}）")


def show(r: dict) -> None:
    s, h = r["static"], r["hold"]
    print(f"== 静差：读数 − 正在保持的指令（计数；{h['files']} 个真机 arm_hold.jsonl）==")
    if not s.get("n"):
        print("没有数据")
    else:
        print(f"{s['n']} 行（{s['t_first']} 到 {s['t_last']}）；开串口时没保持、不算进分布的：{h['not_held']}")
        _block(f"走到停靠位以后，指令就是停靠位 {r['park']}，含重复看的", s["moved_park"])
        _block("走到别的目标以后，第一次看", s["moved_elsewhere"])
        for w, b in s["moved_after"].items():
            _block(f"其中 {w} 之后", b)
        _block("目标被重设成读数以后，第一次看（又变了多少）", s["reset"])
        print("[同一条指令隔一会儿再看，读数变了多少]（看停着会不会接着沉；均值，5–95 分位）")
        for k, v in s["creep"].items():
            print(f"  {k:>9} n={v['n']:<4d} " + "；".join(f"{j} {v[j]['mean']:+.2f}（{v[j]['p5']:+.0f} … {v[j]['p95']:+.0f}）" for j in JOINTS[1:4] if j in v))
        print("[走到别的目标以后，按天，中位数]")
        for d, v in s["by_day"].items():
            print(f"  {d} n={v['n']:<4d} 肩 {v['肩']:+.1f}  肘 {v['肘']:+.1f}  腕俯仰 {v['腕俯仰']:+.1f}")
    m = r["moving"]
    print(f"\n== 运动中的最大滞后（计数；{m['files']} 个真机 commands.jsonl）==")
    for w, d in m["max_lag"].items():
        if d.get("n"):
            print(f"  {w:<6} n={d['n']:<4d} 中位数 {d['median']:.0f}、90 分位 {d['abs_p90']:.0f}、最大 {d['abs_max']:.0f}")
    f = m["tracking_faults"]
    print(f"  跟不上指令急停 {len(f)} 次" + ("：" + "；".join(f"{x['day']} {x['word']} 关节 {x['joint']} 差 {x['lag']}" for x in f) if f else ""))
    a = m["park_arrival"]
    print(f"\n== 刚走到停靠位时：读数 − 停靠位指令（{a['n']} 次）==")
    for j in JOINTS:
        print(_line(j, a[j]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(config.runs_dir()), help="运行日志目录（只读）")
    ap.add_argument("--out", help="把结果另存成 JSON（不给就只打印）")
    a = ap.parse_args()
    r = report(Path(a.runs))
    show(r)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n")
        print(f"已存 {out}")


if __name__ == "__main__":
    main()
