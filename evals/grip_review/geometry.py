"""Offline empty-jaw geometry. Never issue commands or extrapolate."""
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

DIRECTIONS = ("closing", "opening")


def number(row, key):
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(key)
    return value


def analyze(rows):
    runs, setup, seen = {}, None, set()
    for row in rows:
        identity = tuple(row[k].strip() for k in ("hardware_id", "pose", "contact_band"))
        if not all(identity) or (setup is not None and identity != setup):
            raise ValueError("missing or mixed geometry")
        setup = identity
        if (row["phase"], row["object_id"], row["occluded"], row["view_registered"]) != (
                "stable", "empty", "no", "yes"):
            raise ValueError("requires unobstructed registered empty-jaw measurements")
        run, direction = row["session"].strip(), row["direction"]
        if not run or direction not in DIRECTIONS or not row["wrist_frame"].strip():
            raise ValueError("missing session, direction or reference")
        t = number(row, "timestamp")
        if t in seen or t <= 0:
            raise ValueError("invalid or reused timestamp")
        seen.add(t)
        q, cmd, gap, err = [number(row, k) for k in (
            "feedback_6", "sent_6", "gap_mm", "gap_uncertainty_mm")]
        if not (0 <= q <= 4095 and 0 <= cmd <= 4095 and gap >= 0 and err > 0):
            raise ValueError("invalid position, gap or uncertainty")
        runs.setdefault(run, {}).setdefault(direction, []).append((t, q, gap, err))
    if len(runs) < 3:
        raise ValueError("need at least three complete cycles")
    curves = {d: [] for d in DIRECTIONS}
    for cycle in runs.values():
        for d in DIRECTIONS:
            points = sorted(cycle.get(d, []), reverse=(d == "opening"))
            if len(points) < 5:
                raise ValueError("need five positions per direction per cycle")
            _, q, gap, err = np.array(points).T
            if np.any(np.diff(q) <= 0) or np.any(np.diff(gap) > 0):
                raise ValueError("non-monotone sweep, review source measurements")
            curves[d].append((q, gap, err))
    lo = max(q[0] for group in curves.values() for q, _, _ in group)
    hi = min(q[-1] for group in curves.values() for q, _, _ in group)
    if lo >= hi:
        raise ValueError("no common interval")
    grid = sorted({float(x) for group in curves.values() for q, _, _ in group
                   for x in q if lo <= x <= hi})
    report = dict(setup=setup, cycles=len(runs), feedback_grid=grid)
    means = {}
    for d, group in curves.items():
        values = np.array([np.interp(grid, q, gap) for q, gap, _ in group])
        means[d] = values.mean(axis=0)
        residuals = []
        for i, (q, gap, _) in enumerate(group):
            mask = (q >= lo) & (q <= hi)
            if mask.sum() < 3:
                raise ValueError("too few measured points in common interval")
            held_out = np.delete(values, i, axis=0).mean(axis=0)
            pred = np.interp(q[mask], grid, held_out)
            residuals.extend(abs(gap[mask] - pred))
        report[d] = dict(mean_gap_mm=means[d].tolist(),
                         max_repeat_range_mm=float(np.ptp(values, axis=0).max()),
                         max_held_out_error_mm=float(max(residuals)),
                         held_out_count=len(residuals),
                         max_input_uncertainty_mm=float(max(e.max() for _, _, e in group)))
    report["max_direction_difference_mm"] = float(abs(means["closing"] - means["opening"]).max())
    return report


if __name__ == "__main__":
    with Path(sys.argv[1]).open(encoding="utf-8-sig", newline="") as f:
        try:
            print(json.dumps(analyze(csv.DictReader(f)), ensure_ascii=False, indent=2))
        except (KeyError, TypeError, ValueError) as error:
            sys.exit(f"未生成标定曲线，{error}")
