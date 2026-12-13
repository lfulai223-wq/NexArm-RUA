"""Offline estimate for one wood chopstick in the open hover wrist image.

Use the locally measured edge colour and diameter range only at hover.
The reference x=351 at y=330 comes from project two's historical open-jaw ruler.
"""
import numpy as np


def axis(im):
    if im is None or im.shape != (480, 640, 3):
        raise ValueError("expected 640x480 BGR")
    points = []
    for y in range(300, 361):
        blue, green, red = np.median(im[y-3:y+4, 250:440], axis=0).T
        peaks = np.flatnonzero((red - blue > 50) & (green < 228))
        if not len(peaks):
            continue
        groups = np.split(peaks, np.where(np.diff(peaks) > 2)[0] + 1)
        if len(groups) != 2:
            continue
        left, right = [np.median(group) + 250 for group in groups]
        if 19 <= right - left <= 35:
            points.append((y - 330, (left + right) / 2))
    if len(points) < 20 or points[0][0] > 0 or points[-1][0] < 0:
        return dict(valid=False, rows=len(points))
    rows, centers = np.array(points).T
    slope, center = np.polyfit(rows, centers, 1)
    error = np.median(abs(centers - (slope * rows + center)))
    return dict(valid=bool(error < 2 and abs(slope) < .3), rows=len(points),
                center=round(float(center), 1), gap_to_351=round(float(center - 351), 1),
                mad=round(float(error), 2), tilt=round(float(slope), 3))
