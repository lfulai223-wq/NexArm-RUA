"""Offline geometry review. No hardware imports, command generation or runtime overrides."""
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def window(width_mm, gap_mm, compression_mm, error_mm):
    """Conservative geometric intersection, in mm at the actual contact surface."""
    pairs = (width_mm, gap_mm, compression_mm)
    if any(not isinstance(p, (tuple, list)) or len(p) != 2 for p in pairs):
        return {"status": "missing_calibration"}
    values = [error_mm, *width_mm, *gap_mm, *compression_mm]
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
        return {"status": "invalid_input"}
    w0, w1 = width_mm
    g0, g1 = gap_mm
    c0, c1 = compression_mm
    if w0 <= 0 or any(a > b for a, b in pairs) or c1 >= w0:
        return {"status": "invalid_input"}
    if g0 >= w0 or g1 - error_mm <= w1:
        return {"status": "check_gripper_range"}
    lo = max(g0, w1 - c1 + error_mm)
    hi = min(g1, w0 - c0 - error_mm)
    if lo >= hi:
        return {"status": "no_margin"}
    return {"status": "geometry_only", "gap_interval_mm": [lo, hi]}


def review(case):
    # Object-specific observations and physical evidence take precedence over broad labels.
    if case.get("gap_too_large"):
        return "check_min_gap"
    if case.get("stable") is not True:
        return "recheck_contour"
    if case.get("family") == "plastic_bottle":
        if case.get("contents") == "liquid" and case.get("sealed_reported") is not True:
            return "check_seal"
        if case.get("contents") not in ("empty", "liquid"):
            return "check_contents"
        return "review_bottle_deformation"
    if case.get("contents") == "liquid" and case.get("structure") != "rigid":
        return "empty_sample_first"
    if case.get("contents") not in ("empty", "solid", "liquid"):
        return "check_contents"
    structure = case.get("structure")
    if structure not in ("thin_wall", "rigid", "compressible"):
        return "check_structure"
    if case.get("same_pose_reference") is True:
        return "retain_object_cap" if structure == "thin_wall" else "review_same_pose_reference"
    if structure == "compressible":
        return "measure_deformation"
    if structure == "thin_wall":
        return "measure_damage_limit"
    return "measure_contact_width"


def deformation(before, held, released, *, comparable, uncertainty):
    """Apparent width changes at one registered cross-section, not a force estimate."""
    if comparable is not True:
        return {"status": "unmatched_views"}
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
           for v in (before, held, released, uncertainty)):
        return {"status": "missing_measurement"}
    delta = before - held
    residual = before - released
    if abs(residual) > uncertainty:
        status = "review_residual"
    elif delta > uncertainty:
        status = "apparent_narrowing"
    elif delta < -uncertainty:
        status = "review_widening"
    else:
        status = "unresolved"
    return dict(status=status, change_ratio=delta / before, residual_ratio=residual / before)


def assess(case):
    result = {"review": review(case)}
    if case.get("family") == "plastic_bottle":
        result["family"] = "plastic_bottle"
        result["transfer_grip_settings"] = False
        m = case.get("wrist") or {}
        result["deformation"] = deformation(m.get("before"), m.get("held"), m.get("released"),
                                              comparable=m.get("comparable"), uncertainty=m.get("uncertainty"))
    if result["review"] in ("check_seal", "review_bottle_deformation", "recheck_contour", "check_contents", "check_structure", "empty_sample_first"):
        result["geometry"] = {"status": "deferred"}
    elif case.get("gap_too_large"):
        result["geometry"] = {"status": "observed_gap_mismatch"}
    else:
        result["geometry"] = window(*(case.get(field) for field in
                                      ("width_mm", "gap_mm", "compression_mm", "error_mm")))
    return result


def history(rows):
    summary = {}
    for obj in sorted({r["object"] for r in rows}):
        sample = [r for r in rows if r["object"] == obj]
        passed = [r for r in sample if r["outcome"] == "verified"]
        summary[obj] = dict(records=len(sample),
                            pick_ok=sum(r["pick"]["status"] == "succeeded" for r in sample),
                            verified=len(passed),
                            verified_by_pose=Counter(r["facts"].get("pose") or "unknown" for r in passed))
    return summary


if __name__ == "__main__":
    records = HERE.parents[1] / "records/grasps.jsonl"
    cases = json.loads((HERE / "cases.json").read_text())
    print(json.dumps({"history": history([json.loads(line) for line in records.read_text().splitlines() if line]),
                      "manual_cases": {k: assess(v) for k, v in cases.items()}}, indent=2, ensure_ascii=False))
