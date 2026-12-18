"""按商家固件的约定算正运动学，在项目二的手教点上看它自己对不对得上（只读，不碰硬件，不进执行路径）。

    .venv/bin/python scripts/fk_check.py                 # 打印
    .venv/bin/python scripts/fk_check.py --out runs/calib/fk_check.json   # 另存一份结果

这是"自建模 / 自校准"方向的第一件离线小事（本人 2026-12-18 定）。它只回答一个问题：
不拟合任何参数，直接用商家固件里的连杆常数和零位约定，机械臂的关节读数算出来的指尖位置自洽到什么程度。

**它不是什么**：没有任何独立真值（尺子、网格、倾角仪都没量过），所以这里的数都是内部一致性——
"26 个贴着桌面的手教抓取点算出来在不在一个平面上"，不是"算出来的位置离真实位置多远"。
运行时不用它：抓取仍然走项目二的手教表，这个脚本不被 `src/` 里任何代码 import。

来源（商家资料包，`~/nexarm-teleop-latency/vendor-nexarm/NexArm机械臂/`，CLAUDE.md 硬规则 4；登记在 `docs/reuse-inventory.md` 第 8 节）：
- 连杆常数 `LINKS_MM`：`1.教程资料/1. 快速入门/02 NexArm出厂程序/Nex_Arm/Nex_Arm/at32_firmware.h`（协处理器固件的字节数组）
  偏移 0x552c 起的 6 个 float32：110.45、225.0、36.97、145.0、0.0、130.23。固件没给它们起名字；
  "L1、L2、d、L3、L4"是按教程（`1.教程资料/3. 运动控制/3. 运动控制教程.pdf` 1–2 页）里模型的顺序推的。
- 零位约定：同目录 `system_task_handle.cpp` 的 `PS3_SERVO_HOME = {2048, 2087, 1198, 1238}`，注释和上下文说它是
  `arm.move(200, 0, 200, 俯仰 0)` 的结果。下面 `angles()` 里四个关节的方向和零点就是让这一组计数落在 (200, 0, 200)、俯仰 0 上定的，
  再用出厂动作组里的桌面抓取姿势核对过（合爪俯仰约 −91°，12-12 离线分析，`docs/roadmap.md` 2026-12-18）。
  所以"零位姿态对上了"本身不是独立验证，只说明约定没抄错。
- 这里只抄了数字，没有复制商家的源码；`system_task_handle.cpp` 里有写死的 Wi-Fi 密码，本脚本只读它的那一行常量。

关节编号是 12-05 肩关节拆装之前的（上层一直用的那套）；项目二的手教点是 11-25 到 12-03 录的，本来就是这套编号。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
from pathlib import Path

import numpy as np

from nexarm_rt import config

K_DEG = 360.0 / 4096.0                                   # 一个计数多少度（舵机手册：0–4095 一圈）
LINKS_MM = dict(L1=110.45, L2=225.0, D=36.97, L3=145.0, L4=130.23)
HOME_COUNTS = (2048, 2087, 1198, 1238)                   # 商家固件 PS3_SERVO_HOME
HOME_TARGET = (200.0, 0.0, 200.0, 0.0)                   # 它对应的 arm.move(x, y, z, 俯仰)
FW_REL = "vendor-nexarm/NexArm机械臂/1.教程资料/1. 快速入门/02 NexArm出厂程序/Nex_Arm/Nex_Arm"
FW_OFFSET = 0x552C
FW_FLOATS = (110.45, 225.0, 36.97, 145.0, 0.0, 130.23)
TEACH_REL = "agent/calibration/teach_points.jsonl"
NAMED = {                                               # 几个认识的姿态，只用来看一眼数量级
    "本项目停靠位 park": (1192, 1680, 2485, 2824),
    "项目二 START_LOW（记录里写指尖几乎贴桌面）": (2057, 1604, 1514, 2069),
}


def angles(counts, off=(0.0, 0.0, 0.0)):
    """计数 → 商家模型里的角度（度）：底座偏航、肩、肘、腕俯仰。off 是加在肩、肘、腕俯仰上的零位偏置（度）。"""
    c = np.asarray(counts, float)
    yaw = -K_DEG * (c[..., 0] - 2048)                    # 左为正
    t2 = 90 + K_DEG * (c[..., 1] - 2048) + off[0]        # 2048 = 大臂竖直
    t3 = -90 + K_DEG * (c[..., 2] - 2048) + off[1]       # 2048 = 小臂和大臂成 90°
    t4 = -K_DEG * (c[..., 3] - 2048) + off[2]            # 2048 = 腕伸直
    return yaw, t2, t3, t4


def tcp(counts, off=(0.0, 0.0, 0.0)):
    """计数（前 4 个关节）→ 指尖位置 (x, y, z) mm 和合爪俯仰（度）。

    坐标：原点在底座旋转轴上、底座底面的高度（**不是桌面**：桌面比它低多少没量过），+x 正前，+y 左，+z 上。
    指尖取连杆 L4 的末端；它是不是两指合拢处的中点没定义过。
    """
    yaw, t2, t3, t4 = angles(counts, off)
    a2, a23, a234 = np.radians(t2), np.radians(t2 + t3), np.radians(t2 + t3 + t4)
    L = LINKS_MM
    r = L["L2"] * np.cos(a2) + L["D"] * np.sin(a2) + L["L3"] * np.cos(a23) + L["L4"] * np.cos(a234)
    z = L["L1"] + L["L2"] * np.sin(a2) - L["D"] * np.cos(a2) + L["L3"] * np.sin(a23) + L["L4"] * np.sin(a234)
    y = np.radians(yaw)
    return np.stack([r * np.cos(y), r * np.sin(y), z], -1), t2 + t3 + t4


def jacobian(counts) -> np.ndarray:
    """指尖位置对前 4 个关节的灵敏度，mm / 计数，形状 (3, 4)。中心差分。"""
    c = np.asarray(counts, float)[:4]
    cols = []
    for j in range(4):
        d = np.zeros(4)
        d[j] = 1.0
        cols.append((tcp(c + d)[0] - tcp(c - d)[0]) / 2.0)
    return np.stack(cols, -1)


def firmware_check(p1_root: Path) -> dict:
    """商家固件文件还在的话，把常数重新读一遍对上（只读）。文件不在就说不在，不算错。"""
    d = p1_root / FW_REL
    out: dict = {"dir": str(d)}
    try:
        text = (d / "at32_firmware.h").read_text(encoding="utf-8", errors="ignore")
        blob = bytes(int(h, 16) for h in re.findall(r"0x([0-9A-Fa-f]{2})\b", text))
        got = [round(v, 2) for v in struct.unpack_from("<6f", blob, FW_OFFSET)]
        out["links"] = dict(found=got, match=got == [round(v, 2) for v in FW_FLOATS])
    except (OSError, struct.error) as e:
        out["links"] = dict(found=None, why=f"{type(e).__name__}")
    try:
        text = (d / "system_task_handle.cpp").read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"PS3_SERVO_HOME[^{;]*\{([^}]*)\}", text)
        got = [int(v) for v in re.findall(r"\d+", m.group(1))] if m else None
        out["home"] = dict(found=got, match=got is not None and tuple(got[:4]) == HOME_COUNTS)
    except OSError as e:
        out["home"] = dict(found=None, why=f"{type(e).__name__}")
    return out


def plane(p: np.ndarray) -> dict:
    """z = a + b·x + c·y 的最小二乘：倾角、残差、留一法。"""
    A = np.c_[np.ones(len(p)), p[:, 0], p[:, 1]]
    cf, *_ = np.linalg.lstsq(A, p[:, 2], rcond=None)
    res = p[:, 2] - A @ cf
    loo = []
    for i in range(len(p)):
        m = np.arange(len(p)) != i
        c2, *_ = np.linalg.lstsq(A[m], p[m, 2], rcond=None)
        loo.append(abs(p[i, 2] - A[i] @ c2))
    return dict(tilt_deg=math.degrees(math.atan(math.hypot(cf[1], cf[2]))), rms=float(np.sqrt((res ** 2).mean())),
                loo_median=float(np.median(loo)), loo_max=float(np.max(loo)))


def level_offset(G: np.ndarray, which: int, span: float = 15.0, step: float = 0.05) -> dict:
    """只动一个零位偏置（0 = 肩，1 = 肘），找让这些抓取点高度最齐（标准差最小）的值。扫网格，不求导。"""
    best = None
    for d in np.arange(-span, span + step / 2, step):
        off = [0.0, 0.0, 0.0]
        off[which] = float(d)
        p, pitch = tcp(G, off)
        s = float(p[:, 2].std())
        if best is None or s < best["z_sd"]:
            best = dict(deg=round(float(d), 2), counts=round(float(d) / K_DEG), z_sd=s, z_mean=float(p[:, 2].mean()),
                        pitch_mean=float(np.mean(pitch)))
    return best


def affine_loo(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    A = np.c_[src, np.ones(len(src))]
    out = []
    for i in range(len(src)):
        m = np.arange(len(src)) != i
        M, *_ = np.linalg.lstsq(A[m], dst[m], rcond=None)
        out.append(float(np.linalg.norm(A[i] @ M - dst[i])))
    return np.array(out)


def teach_report(rows: list[dict]) -> dict:
    """项目二的手教点（每个点：药盒中心的基准像素、悬停关节、抓取关节）在名义模型下长什么样。"""
    G = np.array([r["grasp"][:4] for r in rows], float)
    H = np.array([r["hover"][:4] for r in rows], float)
    px = np.array([r["box"]["center_ref"] for r in rows], float)
    pg, pitch = tcp(G)
    ph, _ = tcp(H)
    lift = np.linalg.norm(ph - pg, axis=1)
    off_vertical = np.degrees(np.arctan2(np.hypot(*(ph - pg)[:, :2].T), (ph - pg)[:, 2]))
    loo = affine_loo(px, pg[:, :2])
    c0 = np.median(G, 0)
    J = jacobian(c0)
    return dict(
        n=len(rows),
        grasp_z=dict(mean=float(pg[:, 2].mean()), sd=float(pg[:, 2].std(ddof=1)), min=float(pg[:, 2].min()), max=float(pg[:, 2].max())),
        grasp_pitch=dict(mean=float(pitch.mean()), sd=float(pitch.std(ddof=1))),
        plane=plane(pg),
        level_by_shoulder=level_offset(G, 0),
        level_by_elbow=level_offset(G, 1),
        hover_minus_grasp=dict(mean=float(lift.mean()), sd=float(lift.std(ddof=1)), min=float(lift.min()), max=float(lift.max()),
                               off_vertical_median_deg=float(np.median(off_vertical)), off_vertical_max_deg=float(off_vertical.max())),
        pixel_to_xy_affine_loo=dict(median=float(np.median(loo)), p90=float(np.percentile(loo, 90)), max=float(loo.max())),
        median_grasp=dict(counts=[float(v) for v in c0], tcp=[float(v) for v in tcp(c0)[0]],
                          mm_per_count=[float(np.linalg.norm(J[:, j])) for j in range(4)],
                          dz_per_count=[float(J[2, j]) for j in range(4)]),
    )


def report(p1_root: Path, p2_root: Path) -> dict:
    home_xyz, home_pitch = tcp(HOME_COUNTS)
    out: dict = dict(
        model=dict(links_mm=LINKS_MM, deg_per_count=K_DEG, home_counts=list(HOME_COUNTS), home_target=list(HOME_TARGET)),
        home=dict(xyz=[float(v) for v in home_xyz], pitch=float(home_pitch),
                  err_mm=float(np.linalg.norm(home_xyz - np.array(HOME_TARGET[:3])))),
        firmware=firmware_check(p1_root),
        named={k: dict(counts=list(c), xyz=[float(v) for v in tcp(c)[0]], pitch=float(tcp(c)[1])) for k, c in NAMED.items()},
    )
    f = p2_root / TEACH_REL
    try:
        rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    except OSError as e:
        out["teach"] = dict(file=str(f), why=f"读不到：{type(e).__name__}")
    else:
        out["teach"] = dict(file=str(f), **teach_report(rows))
    return out


def show(r: dict) -> None:
    h, fw = r["home"], r["firmware"]
    print("== 约定核对 ==")
    print(f"固件零位 {r['model']['home_counts']} → ({h['xyz'][0]:.1f}, {h['xyz'][1]:.1f}, {h['xyz'][2]:.1f}) mm，俯仰 {h['pitch']:.2f}°"
          f"（商家指令 {tuple(r['model']['home_target'])}，差 {h['err_mm']:.1f} mm）")
    for key, name in (("links", "连杆常数"), ("home", "PS3_SERVO_HOME")):
        v = fw[key]
        print(f"商家固件里的{name}：" + ("读不到（" + v.get("why", "") + "），用脚本里抄的数" if v["found"] is None
                                  else f"{v['found']}，{'和脚本里的一致' if v['match'] else '**和脚本里的不一致**'}"))
    for k, v in r["named"].items():
        print(f"{k} {v['counts']} → ({v['xyz'][0]:.0f}, {v['xyz'][1]:.0f}, {v['xyz'][2]:.0f}) mm，俯仰 {v['pitch']:.0f}°")
    t = r["teach"]
    print(f"\n== 项目二手教点（{t['file']}）==")
    if "why" in t:
        print(t["why"])
        return
    z, p, pl, hv = t["grasp_z"], t["grasp_pitch"], t["plane"], t["hover_minus_grasp"]
    print(f"{t['n']} 个抓取点，名义模型、不拟合：")
    print(f"  指尖高度 {z['mean']:.1f} ± {z['sd']:.1f} mm（{z['min']:.1f} – {z['max']:.1f}）；合爪俯仰 {p['mean']:.1f} ± {p['sd']:.1f}°")
    print(f"  带倾斜的平面：倾 {pl['tilt_deg']:.1f}°，残差 RMS {pl['rms']:.1f} mm，留一法中位数 {pl['loo_median']:.1f}、最大 {pl['loo_max']:.1f} mm")
    for key, name in (("level_by_shoulder", "只加肩关节偏置"), ("level_by_elbow", "只加肘关节偏置")):
        v = t[key]
        print(f"  {name}把平面摆平：{v['deg']:+.2f}°（{v['counts']:+d} 计数），高度标准差 {v['z_sd']:.2f} mm，"
              f"平均高度 {v['z_mean']:.1f} mm，俯仰 {v['pitch_mean']:.1f}°")
    print(f"  悬停到抓取 {hv['mean']:.1f} ± {hv['sd']:.1f} mm（{hv['min']:.1f} – {hv['max']:.1f}），"
          f"偏离竖直中位数 {hv['off_vertical_median_deg']:.1f}°、最大 {hv['off_vertical_max_deg']:.1f}°")
    a = t["pixel_to_xy_affine_loo"]
    print(f"  像素 → 正运动学 xy 的仿射，留一法：中位数 {a['median']:.1f} mm，90 分位 {a['p90']:.1f}，最大 {a['max']:.1f}")
    m = t["median_grasp"]
    print(f"  中位抓取姿势 {[round(v) for v in m['counts']]}，每计数指尖移动（mm）："
          + "、".join(f"{n} {v:.2f}（高度 {dz:+.2f}）" for n, v, dz in zip(("底座", "肩", "肘", "腕俯仰"), m["mm_per_count"], m["dz_per_count"])))
    print("\n以上都是内部一致性，没有独立真值；原点在底座底面的高度，不是桌面。")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mc = config.machine()
    ap.add_argument("--p2-root", default=str(Path(mc["p2"]["root"]).expanduser()), help="项目二目录（只读）")
    ap.add_argument("--p1-root", default=str(Path("~/nexarm-teleop-latency").expanduser()), help="项目一目录，商家资料包在它下面（只读）")
    ap.add_argument("--out", help="把结果另存成 JSON（不给就只打印）")
    a = ap.parse_args()
    r = report(Path(a.p1_root), Path(a.p2_root))
    show(r)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n")
        print(f"已存 {out}")


if __name__ == "__main__":
    main()
