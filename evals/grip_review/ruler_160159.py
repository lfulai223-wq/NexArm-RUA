"""Offline, frame-specific paper-plane projection. No joint association."""
import json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/p0_grip_20261213"


def measure():
    meta = json.loads((OUT / "160159_ruler.json").read_text())
    im = cv2.imread(str(ROOT / "runs/capture/20261213/img" / meta["wrist"]), 0)
    if im is None or im.shape != (480, 640):
        raise ValueError("expected unscaled wrist frame")
    line = im[242:244].mean(axis=0)
    ticks = []
    for seed in meta["tick_candidates_x_px"]:
        patch = line[seed-6:seed+7]
        if np.median(patch) - patch.min() < 5:
            raise ValueError("tick contrast")
        ticks.append(int(seed-6+patch.argmin()))
    pitch, offset = np.polyfit(np.arange(len(ticks))*5, ticks, 1)
    spans = {}
    for y in (242, 246, 250, 280, 310, 330):
        row = im[y-1:y+2].mean(axis=0)
        spans[y] = []
        for threshold in (39, 41, 43, 45):
            left = 160 + int(np.flatnonzero(row[160:230] > threshold)[0])
            right = 464 + int(np.flatnonzero(row[465:520] <= threshold)[0])
            spans[y].append([left, right, right-left+1])
    widths = [v[2] for v in spans[242]]
    return dict(source=meta["wrist"], operator_confirmed_both_bases_on_paper=True,
                label_pitch_mm=10, tick_pitch_mm=5, tick_x=ticks,
                tick_fit_px_per_mm=round(float(pitch),3),
                max_residual_px=round(float(max(abs(ticks-(offset+pitch*np.arange(len(ticks))*5)))),2),
                thresholds=[39,41,43,45], edges_and_span_px=spans,
                projected_span_mm_at_row_242=round(float(np.median(widths)/pitch),2),
                threshold_sensitivity_mm=[round(float(x/pitch),2) for x in (min(widths),max(widths))],
                gap_mm=None, feedback_6=None,
                limitation="Projection only. Occluding contour depth and actual contact band unknown.")


if __name__ == "__main__":
    result = json.dumps(measure(), indent=2)
    (OUT / "160159_projection.json").write_text(result+"\n")
    print(result)
