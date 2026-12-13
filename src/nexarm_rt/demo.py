"""从一条示范的关节记录里读出登记要用的三样东西：在哪合的爪、夹住时夹爪停在多少、在哪松的手。

关节记录是项目二 AGENT_JOINT_LOG 的格式：每行"时刻 w|r 六个数"，w 是写给从臂的目标，r 是从臂读数（关节计数）。
这里的数都是关节计数，只在标定和适配器内部用；不进技能接口。

只依赖 numpy，不碰硬件。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

CLOSED_OVER_OPEN = 40      # 夹爪读数比张开时多这么多算"合着"（项目二 _gripper_closed 用的也是 GRIP_OPEN + 40）
MIN_CLOSED_S = 0.2         # 合着至少这么久才算夹过（项目二 TELEOP_GRIP_MIN：10 个周期）
STILL = 3                  # 夹爪读数在 0.2 秒里变化不超过这么多计数算"停住了"


def parse(path) -> tuple[np.ndarray, np.ndarray]:
    """返回 (读数行, 指令行)，每行 [时刻, 六个关节]。读坏的行（越界、掉线特征值）丢掉。"""
    rows = {"r": [], "w": []}
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if len(f) != 8 or f[1] not in rows:
            continue
        v = [float(x) for x in f[2:]]
        if f[1] == "r" and not all(0 <= x <= 4095 for x in v):
            continue
        rows[f[1]].append([float(f[0]), *v])
    return np.array(rows["r"], float).reshape(-1, 7), np.array(rows["w"], float).reshape(-1, 7)


def summarise(path) -> dict:
    """一条示范 → 合爪处的姿态、夹住时的夹爪读数和指令、松手处的姿态。读不出来时 ok = False 并说明原因。"""
    r, w = parse(path)
    if len(r) < 50:
        return dict(ok=False, error="关节记录太短")
    t, g = r[:, 0], r[:, 6]
    g_open = float(np.median(g[:20]))
    closed = g > g_open + CLOSED_OVER_OPEN
    # 找最长的一段连续"合着"
    edges = np.flatnonzero(np.diff(np.concatenate([[0], closed.astype(int), [0]])))
    spans = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if t[b - 1] - t[a] >= MIN_CLOSED_S]
    if not spans:
        return dict(ok=False, error="这条记录里夹爪没有合过", gripper_open=g_open)
    a, b = max(spans, key=lambda s: t[s[1] - 1] - t[s[0]])
    # N02 中断记录以夹爪停在限位结束，最后一个稳定值不能充当松手。
    if b == len(g):
        return dict(ok=False, error="记录在夹爪仍闭合时结束，缺少松手证据", gripper_open=g_open)
    # 夹住的平台：合着的这一段里，夹爪读数停住的那些时刻
    win = max(2, int(round(0.2 / max(float(np.median(np.diff(t))), 1e-3))))
    seg = g[a:b]
    still = np.array([seg[max(0, i - win):i + 1].max() - seg[max(0, i - win):i + 1].min() <= STILL for i in range(len(seg))])
    still[:win] = False
    if not still.any():
        return dict(ok=False, error="夹爪合上以后读数一直在变，读不出夹住时停在哪", gripper_open=g_open)
    hold_read = float(np.median(seg[still]))
    i_hold = a + int(np.flatnonzero(still)[0])          # 第一次停住
    i_rel = a + int(np.flatnonzero(still)[-1])          # 最后一次停住（之后开始张开）
    wt = w[:, 0]

    def cmd_at(ti: float) -> list[int] | None:
        k = int(np.searchsorted(wt, ti, side="right")) - 1
        return None if k < 0 else [int(v) for v in w[k, 1:]]

    def pose(i0: int, i1: int) -> list[int]:
        return [int(round(v)) for v in np.median(r[max(0, i0):max(i0 + 1, i1), 1:6], axis=0)]

    hold_cmd = cmd_at(t[i_hold])
    grasp, release = pose(a - win, a), pose(i_rel - win, i_rel + 1)
    lift = [int(round(v)) for v in (r[a:b, 1:6].max(axis=0) - r[a:b, 1:6].min(axis=0))]
    return dict(ok=True, frame="joint_counts", gripper_open=round(g_open), grasp_joints=grasp, release_joints=release,
                hold_reading=round(hold_read), hold_command=None if hold_cmd is None else hold_cmd[5],
                closing_s=round(float(t[i_hold] - t[a]), 2), held_s=round(float(t[i_rel] - t[i_hold]), 2),
                t_close=float(t[a]), t_release=float(t[i_rel]), moved_while_held=lift, n_reads=int(len(r)), n_writes=int(len(w)))
