"""Offline only. Replay T1 toner pad JPEGs and compare segmentation sensitivity."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import yaml

from nexarm_rt import register, verify

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text())


def replay(img, empty, apps, scene, affine, threshold, narrow=False):
    pad = scene["regions"]["pad"]
    bounds = pad["bounds_px"]
    inv = cv2.invertAffineTransform(affine)
    roi = pad["polygon_px"] if narrow else register.padded_box(bounds)
    roi = np.array(roi) @ inv[:, :2].T + inv[:, 2]
    vp = inv @ [*scene["cameras"]["stand"]["vertical_vp_px"], 1]
    with patch.object(register, "DIFF_T", threshold):
        got = register.locate(img, empty, apps[0], roi, apps[1:], "pad", vp=vp)
    if got is None:
        return {"state": "missing"}

    def point(p):
        return [round(float(v), 1) for v in affine @ [*p, 1]]

    center = point(got["center"])
    base = register.base_point(got)
    x, y = point(base) if base is not None else center
    state = "inside" if register.in_bounds(center, bounds) else "outside"
    angle = math.radians(got["angle"])
    dx, dy = affine[:, :2] @ [math.cos(angle), math.sin(angle)]
    yaw = round((math.degrees(math.atan2(dy, dx)) + 90) % 180 - 90, 1)
    delta = verify.deviation(dict(x=x, y=y, yaw=yaw), scene["slots"]["pad_1"]["pose_px"], pad["mm_per_px"])
    return dict(state=state, pose=got["pose"], x=center[0], y=center[1],
                score=got["hist_score"], along=delta["along_mm"] if state == "inside" else None,
                angle=delta["angle_deg"] if state == "inside" else None,
                across=delta["across_mm"] if state == "inside" else None)


def main():
    lib = ROOT / "libraries"
    desk = lib / "scenes/desk_v1"
    scene = yaml.safe_load((desk / "scene.yaml").read_text())
    empty = cv2.imread(str(desk / "empty_pad.png"))
    apps = []
    for obj in ("toner", "cup", "plush"):
        with np.load(lib / "objects" / obj / "appearance.npz") as a:
            apps.append(dict(a))
    rows = []
    for line in (ROOT / "evals/t1_1212/inputs.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if name.endswith(("scene.yaml", "empty_pad.png", "appearance.npz")):
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError(name)
    for line in (ROOT / "evals/t1_1212/results/first_pass.sha256").read_text().splitlines():
        digest, name = line.split()
        path = ROOT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(name)
        record = load(path)
        label, = [v for v in record["labels"] if v["object"] == "toner"]
        original = Path(label["evidence"][0])
        run = ROOT / "runs" / original.parts[-5] / "p2"
        frame = run / "agent_runs/img" / (original.stem + "_raw.jpg")
        img = cv2.imread(str(frame))
        if img is None or img.shape[:2] != (360, 640):
            raise ValueError(frame)
        affine = np.array(load(run / "calibration/stand_camera.json")["A"])
        command, = [v for v in map(json.loads, (run / "commands.jsonl").read_text().splitlines())
                    if Path((v.get("result") or {}).get("image", "")).name == original.name]
        live = command["result"]
        if live["align_source"] != "cache" or command["words"][4] != "pad":
            raise ValueError(frame)
        row = dict(trial=record["trial"], run=run.parent.name, label=label["label"],
                   verdict=label["verdict"], live_x=live["center_ref"][0], live_score=live["hist_score"],
                   live_mm=(label["measured"] or {}).get("across_mm"))
        for threshold in (24, 28, 32):
            sample = replay(img, empty, apps, scene, affine, threshold)
            if threshold == 28:
                row.update(sample)
            row[f"diff{threshold}"] = sample.get("across") if sample["state"] == "inside" else sample["state"]
        poly = replay(img, empty, apps, scene, affine, 28, narrow=True)
        row["polygon28"] = poly.get("across") if poly["state"] == "inside" else poly["state"]
        rows.append(row)
    if len(rows) != 10:
        raise ValueError("expected ten toner frames")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
