"""Offline P0 evidence inventory. No control interfaces or actuator outputs."""
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
import math
from pathlib import Path
import pickle
from statistics import median

import cv2

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/p0_grip_20261213"
CAP = ROOT / "runs/capture/20261213"


class Frames(pickle.Unpickler):
    # These local recordings contain only lists of (float, JPEG bytes).
    def find_class(self, module, name):
        raise pickle.UnpicklingError("unexpected object")


def stable(times, values, t):
    """Require readings bracketing t and reaching +/-100ms without gaps."""
    if not math.isfinite(t):
        return None
    i = bisect_right(times, t - .1) - 1
    j = bisect_left(times, t + .1)
    if i < 0 or j >= len(times):
        return None
    q = values[i:j+1]
    if None in q or max(q) - min(q) > 5:
        return None
    if any(times[k+1] - times[k] > .05 for k in range(i,j)):
        return None
    return median(q), min(q), max(q)


def trace(d):
    times, values = [], []
    for line in (d / "joints.txt").read_text().splitlines():
        t, kind, *axes = line.split()
        if kind != "r":
            continue
        q = list(map(int, axes))
        times.append(float(t))
        values.append(q[-1] if len(q) == 6 and all(0 <= x <= 4095 for x in q) else None)
    if not all(math.isfinite(t) for t in times) or times != sorted(times):
        raise ValueError(d)
    return times, values


def inventory():
    base = ROOT.parent / "nexarm-imitation/data"
    with (OUT / "stable_candidates.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["source","episode","frame_index","timestamp","feedback_median",
                         "feedback_min","feedback_max","contact"])
        for group in ("agent_raw","pad_teleop_raw","pad_script_raw"):
            totals = Counter()
            for path in sorted((base/group).glob("ep_*/wrist.pkl")):
                times, values = trace(path.parent)
                totals["episodes"] += 1
                totals["invalid_reads"] += values.count(None)
                totals["episodes_with_invalid"] += int(None in values)
                with path.open("rb") as stream:
                    frames = Frames(stream).load()
                for idx, (t, jpeg) in enumerate(frames):
                    totals["frames"] += 1
                    match = stable(times, values, t)
                    if match and jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9"):
                        writer.writerow([group,path.parent.name,idx,t,*match,"unknown"])
                        totals["stable"] += 1
                        totals["peak"] = max(totals["peak"],match[0])
            print(group,dict(totals))


def span(row, threshold):
    # Only for the two visually reviewed 640x480 N02 views.
    if max(row[250:266]) >= threshold or max(row[431:446]) >= threshold:
        return None
    left = [x for x in range(266,306) if row[x] >= threshold]
    right = [x for x in range(395,431) if row[x] >= threshold]
    if not left or not right:
        return None
    return left[0], right[-1], right[-1] - left[0] + 1


def static():
    with (OUT / "static_pixels.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["image","row","threshold","left","right","span_px"])
        for name in ("142851_n02_gap_wrist.png","150141_p0_static_wrist.png"):
            im = cv2.imread(str(CAP/"img"/name), cv2.IMREAD_GRAYSCALE)
            if im.shape != (480,640):
                raise ValueError(name)
            for threshold in (90,120,150):
                widths = []
                for y in range(420,466):
                    result = span(im[y], threshold)
                    if result is None:
                        raise ValueError((name,y,threshold))
                    w.writerow([name,y,threshold,*result])
                    widths.append(result[-1])
                print(name, threshold, min(widths),median(widths),max(widths))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    static()
    inventory()
