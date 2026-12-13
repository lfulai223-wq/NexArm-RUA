"""离线复核 三次 park 热身垫面原图和七次单件验收末帧。需要本机登记库及原图，不写历史记录。"""
import csv
import json
import os
import tempfile
from pathlib import Path

import cv2

from nexarm_rt import config, library, verify
from nexarm_rt.backends.p2 import P2Backend


def cases():
    yield "r_20261212_160642_b12c", "cup", "pass"
    yield "r_20261212_163416_d262", "cup", "pass"
    yield "r_20261212_164515_2c1f", "cup", "fail"
    with (config.REPO / "docs/dcell-20261213.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            yield row["run_id"], {"金属杯": "cup", "爽肤水瓶": "toner"}[row["物体"]], "pass"


def replay(folder, oid, work):
    scene = library.scene("desk_v1")
    frames = sorted((folder / "p2/agent_runs/img").glob("*_locate_raw.jpg"))
    if not frames:
        raise FileNotFoundError(f"{folder} 缺少未标绘的定位帧")
    small = cv2.imread(str(frames[-1]))
    if small is None or small.shape[:2] != (360, 640):
        raise ValueError(f"末帧尺寸或内容不符 {frames[-1]}")
    # 启动器接收 1080p 再按面积缩小。整数复制恢复接口尺寸，不补造图像细节。
    if not cv2.imwrite(str(work / "front.png"), cv2.resize(small, (1920, 1080), interpolation=cv2.INTER_NEAREST)):
        raise OSError("临时帧写入失败")
    os.environ["RT_P2_FAKE_FRONT"] = str(work / "front.png")
    backend = P2Backend(work, scene, fake=True)
    backend.arm_state = lambda: dict(ok=True, pose="park")  # 存档均在 park 拍摄，只测视觉
    return verify.verify_goal(library.recipe(oid + "_to_pad")["goal"], backend, scene)


def main():
    os.environ.pop("RT_ALLOW_HARDWARE", None)
    os.environ["RT_BACKEND"] = "p2fake"
    errors = []
    for run, oid, expected in cases():
        with tempfile.TemporaryDirectory() as temp:
            v = replay(config.runs_dir() / run, oid, Path(temp))
        print(json.dumps(dict(run=run, expected=expected, verdict=v["verdict"], reason=v["reason"],
                              pose=v.get("pose_read"), rivals=v.get("pose_rivals"), measured=v["measured"])))
        if v["verdict"] != expected or (expected == "fail" and v["reason"] != "placement_pose_off"):
            errors.append(run)
    if errors:
        raise SystemExit(f"回放结果不符 {errors}")


if __name__ == "__main__":
    main()
