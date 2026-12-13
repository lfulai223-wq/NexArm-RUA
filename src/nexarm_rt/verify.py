"""验证器：只吃配方里的 goal、自己拍的一次观测、场景库。不 import skills，不读技能返回值，不读任务层的文字。

verify_goal 看放好没有（要去看放置垫）；check_left_source 是不验证的运行放完之后的复查：物体还在不在原来拿它的区域（不动机械臂）；
check_region_clear 看一个区域是不是空的（下一件放上去之前垫子上不能有东西，见 verify_goal 认不出"垫子上已有别的东西时新放的那件"）。

判断是确定性的几何比较；看不清（挡住、相机动过）就说 uncertain，不猜。
"""

from __future__ import annotations

import math

from . import library
from .backends.base import Backend

VERSION = 3          # 3：独立检查物体库要求的放置姿态


def deviation(pose: dict, slot_pose: dict, mm_per_px: float) -> dict:
    """物体相对槽位的偏差：沿槽位长边 / 垂直长边（mm），角度按 180° 对称（度）。和项目二 vision.pad_error 同一个定义。"""
    a = math.radians(slot_pose["yaw"])
    dx, dy = pose["x"] - slot_pose["x"], pose["y"] - slot_pose["y"]
    along, across = dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)
    da = (pose["yaw"] - slot_pose["yaw"] + 90) % 180 - 90
    return dict(along_mm=round(along * mm_per_px, 1), across_mm=round(across * mm_per_px, 1), angle_deg=round(da, 1),
                along_px=round(along, 1), across_px=round(across, 1), mm_per_px=round(mm_per_px, 3))


def verify_goal(goal: dict, backend: Backend, scene: dict) -> dict:
    if goal["type"] != "object_at_slot":
        raise ValueError(f"不认识的目标类型 {goal['type']}")
    slot = scene["slots"][goal["slot"]]
    region = scene["regions"][slot["region"]]
    tol = dict(across_mm=slot["tol_mm"]["across"], along_mm=slot["tol_mm"]["along"], angle_deg=slot["tol_deg"])
    # 圆的物体（俯视没有朝向）：轮廓算出的角度没有意义，不查角度。这一项写在物体库里，不是技能告诉验证器的。
    obj = library.obj(goal["object"])
    yaw_free = bool((obj.get("shape") or {}).get("yaw_free"))
    if yaw_free:
        tol["angle_deg"] = None
    base = dict(goal=goal, tolerance=tol, method=f"{backend.name}_observe", version=VERSION)
    arm = backend.arm_state()        # 机械臂挡着画面时不看：按实测姿态判断，不信任何记录
    if not arm.get("ok") or arm.get("pose") != region["view_pose"]:
        return dict(base, verdict="uncertain", reason="view_blocked" if arm.get("ok") else "arm_unreadable", measured=None, evidence=[], camera={}, arm_pose=arm.get("pose"))
    ob = backend.observe(slot["region"], [goal["object"]])
    evidence = [ob.image] if ob.image else []
    if not ob.ok:
        return dict(base, verdict="uncertain", reason=ob.error, measured=None, evidence=evidence, camera=ob.camera)
    det = next((d for d in ob.detections if d.object == goal["object"]), None)
    if det is None:
        return dict(base, verdict="fail", reason="object_missing", measured=None, evidence=evidence, camera=ob.camera)
    # 立着的高物体：轮廓中心在半高处，斜着看比底偏上（瓶子约 17 mm），放得再准也会被判偏。观测里给了底的位置就按底量。
    base_px = (det.extra or {}).get("base_px")
    pose = dict(det.pose_px, **base_px) if base_px else det.pose_px
    m = dict(deviation(pose, slot["pose_px"], det.mm_per_px or region["mm_per_px"]), point="base" if base_px else "center")
    required = (obj.get("place") or {}).get("required_pose")
    if required and slot["region"] == "pad":
        # 原始姿态和为挑抓法选用的姿态可能不同。后者不能证明杯口朝上。
        extra = det.extra or {}
        read = extra.get("pose_read", extra.get("pose"))
        rivals = extra.get("pose_rivals") or []
        split = bool(extra.get("split"))
        base.update(required_pose=required, pose_read=read, pose_rivals=rivals, split=split)
        ambiguous = split or not read or (required in rivals if read != required else bool(rivals))
        if ambiguous or read != required:
            return dict(base, verdict="uncertain" if ambiguous else "fail",
                        reason="placement_pose_uncertain" if ambiguous else "placement_pose_off",
                        measured=m, evidence=evidence, camera=ob.camera)
    ok = (abs(m["across_mm"]) <= tol["across_mm"] and abs(m["along_mm"]) <= tol["along_mm"]
          and (yaw_free or abs(m["angle_deg"]) <= tol["angle_deg"]))
    return dict(base, verdict="pass" if ok else "fail", reason=None if ok else "placement_off", measured=m,
                evidence=evidence, camera=ob.camera)


SOURCE_CHECK_VERSION = 1


def check_left_source(goal: dict, region: str, backend: Backend, scene: dict) -> dict:
    """不验证的运行放完之后：物体还在不在原来拿它的区域。机械臂停在这个区域的拍照姿态，不动，只拍一张。

    verdict：still_there（还在 = 没搬走，多半是没夹住却判成了夹住）/ left（这个区域里找不到它了）/ uncertain（看不清，不猜）。
    left 只说明它离开了这个区域，不说明放好了：放置垫没有看。
    2026-12-07 真机三次毛绒挂件"做完"（03:27、03:33、20:42），松手时夹爪里是空的，下一张起点区照片里它都还在，离抓之前的位置 14、39、67 px：
    所以按"整个区域里还看得到它"判，不按"离原来的位置多近"判。
    只认整块轮廓（不拆连在一起的大块）：拆出来的块可能是邻居的一部分，认错了会让队列去抓别的东西。
    """
    obj = goal["object"]
    base = dict(check="left_source", object=obj, region=region, method=f"{backend.name}_observe", version=SOURCE_CHECK_VERSION)
    arm = backend.arm_state()        # 和验证器一样按实测姿态判断画面挡没挡，不信任何记录
    if not arm.get("ok") or arm.get("pose") != scene["regions"][region]["view_pose"]:
        return dict(base, verdict="uncertain", reason="view_blocked" if arm.get("ok") else "arm_unreadable", found_px=None, evidence=[], camera={}, arm_pose=arm.get("pose"))
    ob = backend.observe(region, [obj], whole_only=True)
    evidence = [ob.image] if ob.image else []
    if not ob.ok:
        return dict(base, verdict="uncertain", reason=ob.error, found_px=None, evidence=evidence, camera=ob.camera)
    det = next((d for d in ob.detections if d.object == obj), None)
    if det is None:
        return dict(base, verdict="left", reason=None, found_px=None, evidence=evidence, camera=ob.camera)
    return dict(base, verdict="still_there", reason="still_at_source", found_px=dict(det.pose_px), evidence=evidence, camera=ob.camera)


CLEAR_CHECK_VERSION = 1


def check_region_clear(region: str, backend: Backend, scene: dict) -> dict:
    """这个区域是不是空的。机械臂要已经在不挡它的拍照姿态；不动机械臂，只拍一张，和空桌面比（不认是什么物体）。

    verdict：clear / occupied / uncertain（机械臂挡着、相机被碰、后端做不了：看不清，不猜）。
    为什么要它：验证器是拿放置垫的照片和空垫子做差再找目标物体。垫子上还留着上一件时，两件连成一块、谁都对不上
    （真机 2026-12-06 21:52），放上去的那件会被判成没找到。所以同一个槽位连着放几件时，每放一件之前垫子要是空的。
    """
    base = dict(check="region_clear", region=region, method=f"{backend.name}_diff", version=CLEAR_CHECK_VERSION)
    arm = backend.arm_state()
    if not arm.get("ok") or arm.get("pose") != scene["regions"][region]["view_pose"]:
        return dict(base, verdict="uncertain", reason="view_blocked" if arm.get("ok") else "arm_unreadable", evidence=[], arm_pose=arm.get("pose"))
    got = backend.region_clear(region)
    evidence = [got["image"]] if got.get("image") else []
    if not got.get("ok"):
        return dict(base, verdict="uncertain", reason=got.get("error") or "unsupported", evidence=evidence, detail=got.get("detail"))
    return dict(base, verdict="clear" if got["clear"] else "occupied", reason=None if got["clear"] else "region_occupied", evidence=evidence,
                measured={k: got[k] for k in ("area_px", "blobs", "objects") if k in got})
