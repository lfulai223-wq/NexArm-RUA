"""登记用的采集：空桌面照片、物体照片（1–3 张）、抓取位到桌面的差量、一条示范。

都通过项目二适配器的启动器（backends/p2_launch.py）拍照和动机械臂，所以只在 p2（真机）和 p2fake（假串口假相机）后端上能用。
拍照（empty、photo）的固定流程（本人 2026-12-06 定）：先确认机械臂在这个区域的拍照姿态（起点区是停放位），不在就先过去（会动，先问）；
到位后语音提示摆物体、等几秒让手离开画面，再拍；拍完语音报结果。所以拍照也会开串口读姿态（项目二的 Arm() 一打开就上力矩）。
touch 和 demo 会动，每条会动的命令先问一次。

采集记录落在 runs/capture/<日期>/；确认过的结果写进库：
  libraries/scenes/<场景>/empty_<区域>.png          空桌面（做差的底图）
  libraries/scenes/<场景>/table_touch.jsonl         每个点"抓取位 → 指尖碰桌面"的关节差
  libraries/objects/<物体>/object.yaml、appearance.npz、registration.json、photos/、demo.json
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import config, demo, library, register, strategy
from .backends.p2 import P2Backend
from .contracts import NAME_RE

TELEOP_GRIP_LEAD = 40      # 硬物体录示范：从臂夹爪指令最多比读数多这么多（项目二 gripfollow 12-04 上机用的 GRIPFOLLOW_LEAD）
PHOTO_DELAY_S = 5.0        # 语音提示之后等这么久再拍，让手离开画面（初值，没有实测依据）
TOUCH_POINTS = 5           # 本人 12-06 定：补 5 个点的差量


def session() -> Path:
    d = config.runs_dir() / "capture" / f"{datetime.now():%Y%m%d}"
    (d / "img").mkdir(parents=True, exist_ok=True)
    return d


def backend(scene: dict) -> P2Backend:
    name = config.backend_name()
    if name not in ("p2", "p2fake"):
        raise SystemExit("采集要用真相机 / 真机械臂（RT_BACKEND=p2）或假模式（RT_BACKEND=p2fake）；mock 后端没有相机")
    if name == "p2" and not config.hardware_allowed():
        raise SystemExit("真机后端需要本人在自己的终端里设 RT_ALLOW_HARDWARE=1")
    be = P2Backend(session(), scene, fake=name == "p2fake")
    # 采集目录是一天一个、所有物体共用：上一个物体定位时写进 adapter.json 的 grip_max（窄物体放宽夹爪上限）不带到这一条采集命令。
    # 这条命令要用的话，由它自己定位时重新写（observe），或者显式带开关（record_demo）。2026-12-13 审查发现：n01 示范之后，
    # 不认物体的 state / recover / open 和别的物体的示范都带着 --grip-max=2573
    p = be.out / "adapter.json"
    if p.exists():
        ad = json.loads(p.read_text())
        if ad.pop("grip_max", None) is not None:
            p.write_text(json.dumps(ad))
    return be


def _log(kind: str, **kw) -> None:
    with (session() / "capture.jsonl").open("a") as f:
        f.write(json.dumps(dict(t=datetime.now().isoformat(timespec="seconds"), kind=kind, **kw), ensure_ascii=False) + "\n")


def _snap(be: P2Backend, tag: str) -> tuple[dict, Path]:
    path = session() / "img" / f"{datetime.now():%H%M%S}_{tag}.png"
    r = be._cmd("rtsnap", "front", path)
    return r, path


def _roi(scene: dict, region: str, affine) -> np.ndarray | None:
    """区域范围（基准画面的像素）换到当前相机画面里。没有相机对齐就不限范围。"""
    if affine is None:
        return None
    inv = cv2.invertAffineTransform(np.asarray(affine, float))
    pts = np.array(register.padded_box(scene["regions"][region]["bounds_px"]), float)
    return pts @ inv[:, :2].T + inv[:, 2]


def _camera_problem(r: dict) -> str | None:
    if not r.get("ok"):
        return str(r.get("error", "拍照失败"))
    if (r.get("camera_check") or {}).get("status") == "moved":
        return f"支架相机相对项目二的基准照片挪了 {r['camera_check'].get('shift_px')} px（手教表会失效）：先把相机调回原位"
    return None


def _say(be: P2Backend, text: str) -> None:
    """语音提示（项目二的 voice.say：朗读完才返回，同时弹桌面通知）。说不出来不算错。"""
    be._cmd("rtsay", text)


def _region_name(scene: dict, region: str) -> str:
    return str(scene["regions"][region].get("summary") or region).split("（")[0]


def ensure_view(be: P2Backend, scene: dict, region: str, confirm, seen: dict | None = None) -> dict | None:
    """拍某个区域之前：机械臂要在这个区域的拍照姿态。已经在就不动；不在就问一次再过去。返回 None 表示到位，否则是要报给人的结果。

    confirm 是 None 表示这次调用不许动（真机上没带 --allow-motion）。seen：给了就把到位时的关节读数放进 seen["joints"]（不为它多读一次）。
    """
    want = scene["regions"][region]["view_pose"]
    st = be.arm_state()
    if not st.get("ok"):
        return _stop("state", st.get("detail") or {})
    if st["pose"] == want:
        if seen is not None:
            seen["joints"] = (st.get("detail") or {}).get("joints")
        return None
    route = "park → start" if want == "start" else "park"
    if confirm is None:
        return dict(ok=False, stopped_at="view", error=f"机械臂现在在 {st['pose']}，拍{_region_name(scene, region)}要先去 {want}：加 --allow-motion 让它过去（会先问一次）")
    if not confirm(f"机械臂现在在 {st['pose']}，拍{_region_name(scene, region)}要先去 {want}（项目二命令 {route}）。可以动吗？"):
        return dict(ok=False, stopped_at="view", error=f"机械臂不在 {want}，没有同意移动，没有拍")
    out = be.view(region)
    if out.status.value != "succeeded":
        return dict(ok=False, stopped_at="view", status=out.status.value, error=out.reason, detail=out.detail,
                    next="机械臂停在当前位置、保持力矩。先看一眼机械臂，再 rt capture state")
    if seen is not None:
        seen["joints"] = out.detail.get("joints")          # 项目二 park / start 走完报的读数
    return None


def _wait(be: P2Backend, delay: float) -> None:
    if not be.fake and delay > 0:
        time.sleep(delay)


# ---- 空桌面 ----
def capture_empty(scene: dict, region: str, replace: bool = False, confirm=None, delay: float = PHOTO_DELAY_S) -> dict:
    dest = config.lib_dir() / "scenes" / scene["id"] / f"empty_{region}.png"
    if dest.exists() and not replace:
        return dict(ok=False, error=f"已经有 {dest.name}（{datetime.fromtimestamp(dest.stat().st_mtime):%m-%d %H:%M} 拍的）；要重拍加 --replace，旧的会留一份")
    be = backend(scene)
    seen: dict = {}
    bad = ensure_view(be, scene, region, confirm, seen)          # 到位时的关节读数写进照片的记录（不为它多读一次串口）
    if bad:
        return bad
    where = _region_name(scene, region)
    _say(be, f"拍空的{where}。请把{where}清空，手拿开，{delay:.0f} 秒后拍照")
    _wait(be, delay)
    r, path = _snap(be, f"empty_{region}")
    bad = _camera_problem(r)
    _log("empty", region=region, result=r, installed=bad is None)
    if bad:
        _say(be, "没拍成，请回电脑看原因")
        return dict(ok=False, error=bad, photo=str(path) if r.get("ok") else None)
    if dest.exists():
        shutil.move(dest, dest.with_name(f"empty_{region}.{datetime.fromtimestamp(dest.stat().st_mtime):%Y%m%d_%H%M%S}.png"))
    shutil.copy2(path, dest)
    meta = library.record_empty_photo(scene, region, seen.get("joints"), source_photo=str(path))
    _say(be, f"空的{where}拍好了")
    return dict(ok=True, region=region, installed=str(dest), record=dest.with_suffix(".json").name, view_pose=meta["view_pose"], arm_joints=meta["arm_joints"],
                photo=str(path), camera_check=r.get("camera_check"), align_source=r.get("align_source"),
                brightness=r.get("brightness"), check="打开这张图看一眼：这个区域里应该什么都没有，机械臂不挡着它")


# ---- 物体照片 ----
def _objdir(oid: str) -> Path:
    if not NAME_RE.match(oid):
        raise SystemExit(f"物体名只能是小写字母开头、小写字母数字下划线：{oid!r}")
    return config.lib_dir() / "objects" / oid


def _reg(oid: str) -> dict:
    p = _objdir(oid) / "registration.json"
    return json.loads(p.read_text()) if p.exists() else {"photos": []}


def _fp_public(c: dict) -> dict:
    return dict(center=[round(v, 1) for v in c["center"]], angle=round(c["angle"], 1), length=round(c["length"], 1),
                width=round(c["width"], 1), area=round(c["area"]))


def capture_photo(scene: dict, oid: str, region: str, pick: int | None = None, names: list[str] | None = None,
                  confirm=None, shots: int = 1, delay: float = PHOTO_DELAY_S, auto: bool = False) -> dict:
    """拍物体照片登记外观。流程：机械臂到拍照姿态 → 语音提示摆物体 → 等几秒 → 拍 → 和空桌面做差 → 语音报结果；shots 张连着拍。

    范围里只有一块变化就直接收下；有几块就停下，画出编号，让人回电脑用 --pick 选（不重拍、不动机械臂）。
    """
    odir = _objdir(oid)
    if (odir / "object.yaml").exists() and not (odir / "registration.json").exists():
        return dict(ok=False, error=f"{oid} 已经在库里，但不是用照片登记的（例如项目二的药盒），不在这里改")
    pend_p = session() / f"pending_{oid}.json"
    if pick is not None:
        if not pend_p.exists():
            return dict(ok=False, error="没有等着选的照片：先不带 --pick 拍一张")
        pend = json.loads(pend_p.read_text())
        return _process_photo(scene, oid, pend["region"], Path(pend["photo"]), pend["affine"], pick, names)
    bad = library.empty_photo_problem(scene, region)
    if bad:
        return dict(ok=False, error=bad)
    be = backend(scene)
    bad = ensure_view(be, scene, region, confirm)
    if bad:
        return bad
    name = (names or (library.obj(oid).get("names") if (odir / "object.yaml").exists() else None) or [oid])[0]
    where, got, taken = _region_name(scene, region), None, []
    for _ in range(max(1, shots)):
        n = len(_reg(oid)["photos"]) + 1
        _say(be, f"第 {n} 张。请把{name}放到{where}，" + ("换个位置和朝向，" if n > 1 else "") + f"手拿开，{delay:.0f} 秒后拍照")
        _wait(be, delay)
        r, path = _snap(be, oid)
        bad = _camera_problem(r)
        _log("photo", object=oid, region=region, result=r)
        if bad:
            _say(be, "没拍成，请回电脑看原因")
            got = dict(ok=False, error=bad)
            break
        got = _process_photo(scene, oid, region, path, r.get("affine"), None, names)
        taken.append({k: got.get(k) for k in ("ok", "accepted", "photos", "footprint", "found_back", "overlay", "error") if k in got})
        if got.get("accepted"):
            _say(be, f"第 {n} 张拍好了")
        else:
            if auto:                     # 一气呵成的流程里不让人回电脑：这张不算，由调用方提示重摆
                pend_p.unlink(missing_ok=True)
            else:
                _say(be, "画面里不止一块变化，请回电脑上选" if got.get("need_pick") else f"没有找到{name}，请回电脑看一下")
            break
    return got if shots <= 1 else dict(got, shots=taken)


def _process_photo(scene: dict, oid: str, region: str, path: Path, affine, pick: int | None, names: list[str] | None) -> dict:
    """一张已经拍好的照片：和空桌面做差、（必要时按编号）选出物体那一块、收进库、重建外观、自查。"""
    odir = _objdir(oid)
    pend_p = session() / f"pending_{oid}.json"
    bad = library.empty_photo_problem(scene, region)
    if bad:
        return dict(ok=False, error=bad)
    empty_p = config.lib_dir() / "scenes" / scene["id"] / f"empty_{region}.png"
    img, empty = cv2.imread(str(path)), cv2.imread(str(empty_p))
    roi = _roi(scene, region, affine)
    cands = register.candidates(img, empty, roi)
    over = img.copy()
    if roi is not None:
        cv2.polylines(over, [roi.astype(np.int32)], True, (255, 0, 255), 1)
    for i, c in enumerate(cands, 1):
        cv2.drawContours(over, [c["contour"]], -1, (0, 255, 0), 2)
        cv2.putText(over, str(i), (int(c["center"][0]) - 6, int(c["center"][1]) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    over_p = path.with_name(path.stem + "_blobs.png")
    cv2.imwrite(str(over_p), over)
    listing = [dict(n=i, **_fp_public(c)) for i, c in enumerate(cands, 1)]
    if not cands:
        return dict(ok=False, error="和空桌面比没有找到变化：物体在不在这个区域里、灯光变没变、空桌面是不是该重拍", photo=str(path), overlay=str(over_p))
    if pick is None and len(cands) > 1:
        pend_p.write_text(json.dumps(dict(photo=str(path), affine=affine, region=region)))
        return dict(ok=True, accepted=False, need_pick=True, candidates=listing, overlay=str(over_p),
                    next=f"看 overlay 里的编号，然后 rt capture photo --object {oid} --pick N（不会重拍）")
    if pick is not None and not 1 <= pick <= len(cands):
        return dict(ok=False, error=f"--pick 要在 1–{len(cands)} 之间", candidates=listing, overlay=str(over_p))
    c = cands[(pick or 1) - 1]
    pend_p.unlink(missing_ok=True)

    # 收下：照片、这一张的轮廓数据、重建外观
    reg = _reg(oid)
    (odir / "photos").mkdir(parents=True, exist_ok=True)
    n = len(reg["photos"]) + 1
    shutil.copy2(path, odir / "photos" / f"{n:02d}.png")
    reg["scene"] = scene["id"]
    reg["photos"].append(dict(file=f"photos/{n:02d}.png", time=datetime.now().isoformat(timespec="seconds"), region=region, affine=affine,
                              **{k: c[k] for k in ("center", "angle", "length", "width", "area")}, hist=[float(v) for v in c["hist"]]))
    (odir / "registration.json").write_text(json.dumps(reg, ensure_ascii=False))
    fps = [dict(p, hist=np.asarray(p["hist"], np.float32)) for p in reg["photos"]]
    app = register.build_appearance(fps)
    register.save_appearance(odir / "appearance.npz", app)
    if not (odir / "object.yaml").exists():
        (odir / "object.yaml").write_text(yaml.safe_dump(dict(
            schema_version=1, id=oid, names=names or [oid],
            registered=dict(scene=scene["id"], date=f"{datetime.now():%Y-%m-%d}", by="rt capture", demo=None),
            detect={"method": "register_diff"},
            align={"mode": "none"},          # 不读尺对正，直接下降：只适用于夹持方向比药盒宽面窄得多的物体（见 docs/roadmap.md 2026-12-06）
            grip={"mode": "force"},          # 合到顶住为止再多压一点；软的物体要改成 {mode: width, cap: N}
            stats=dict(attempts=0, successes=0, last_failure=None)), allow_unicode=True, sort_keys=False))
    # 自查：用新的外观回头找每一张登记照片，都应该找回同一块
    back = 0
    for ph in reg["photos"]:
        ph_empty = cv2.imread(str(config.lib_dir() / "scenes" / scene["id"] / f"empty_{ph['region']}.png"))     # 每张和它那个区域的空桌面比
        got = register.locate(cv2.imread(str(odir / ph["file"])), ph_empty, app, _roi(scene, ph["region"], ph["affine"]))
        back += bool(got is not None and np.hypot(got["center"][0] - ph["center"][0], got["center"][1] - ph["center"][1]) < 5)
    # 会不会和库里别的照片登记的物体混：它们的外观也认这一块吗
    confusable = []
    for other in sorted(p.parent.name for p in (config.lib_dir() / "objects").glob("*/appearance.npz")):
        if other != oid and register.match(c, dict(np.load(config.lib_dir() / "objects" / other / "appearance.npz")))["match"]:
            confusable.append(other)
    _log("photo_accepted", object=oid, n=n, footprint=_fp_public(c), found_back=back, confusable=confusable)
    return dict(ok=True, accepted=True, object=oid, photos=n, footprint=_fp_public(c), overlay=str(over_p),
                size_range_px=dict(length=[round(v, 1) for v in app["length"]], width=[round(v, 1) for v in app["width"]]),
                found_back=f"{back}/{n}", confusable_with=confusable,
                next="换个位置和朝向再拍一张（一共 1–3 张）" if n < 3 else "照片够了")


# ---- 一气呵成的登记：每个区域先拍空的，再拍几张物体 ----
REGISTER_RETRIES = 2       # 一张没认出来（没找到，或不止一块变化）时，语音提示重摆，最多再试这么多次


def register_object(scene: dict, oid: str, names: list[str] | None, confirm, shots: dict | None = None,
                    delay: float = PHOTO_DELAY_S, keep_empty: bool = False) -> dict:
    """本人 2026-12-06 定的自动流程：起点区几张、放置垫几张，全程语音提示，人不用回电脑。

    每个区域：机械臂去拍照姿态 → 语音让人清空 → 拍空的 → 每张语音让人摆物体 → 拍 → 报结果；没认出来就提示重摆。
    会动机械臂（去各区域的拍照姿态）。只在开头问一次，中间不再问；每次动之前项目二自己会语音播报。
    """
    shots = {r: n for r, n in (shots or {"start": 3, "pad": 3}).items() if n > 0}
    odir = _objdir(oid)
    if (odir / "object.yaml").exists() and not (odir / "registration.json").exists():
        return dict(ok=False, error=f"{oid} 已经在库里，但不是用照片登记的，不在这里改")
    if not shots:
        return dict(ok=False, error="两个区域的张数都是 0")
    plan = "，".join(f"{_region_name(scene, r)} {n} 张" for r, n in shots.items())
    if confirm is None:
        return dict(ok=False, error="这套流程会动机械臂：真机上要带 --allow-motion")
    poses = "、".join(dict.fromkeys({"park": "停放位", "start": "起始姿势"}.get(scene["regions"][r]["view_pose"], scene["regions"][r]["view_pose"]) for r in shots))
    if not confirm(f"登记 {oid}：{plan}。机械臂会自己去{poses}，中间不再问，全程语音提示。开始吗？"):
        return dict(ok=False, error="没有开始，机械臂没动")
    be, yes = backend(scene), (lambda _q: True)
    name = (names or (library.obj(oid).get("names") if (odir / "object.yaml").exists() else None) or [oid])[0]
    report = {}
    for region, want in shots.items():
        where = _region_name(scene, region)
        have_empty = library.empty_photo_problem(scene, region) is None          # 有、而且和记录对得上才算"已经有"
        if not (keep_empty and have_empty):
            r = capture_empty(scene, region, replace=True, confirm=yes, delay=delay)
            if not r.get("ok"):
                _say(be, f"{where}的空桌面没拍成，流程停下，请回电脑看")
                return dict(ok=False, stopped_at=f"empty_{region}", error=r.get("error"), detail=r, done=report)
        got_n, tries, last = 0, 0, None
        while got_n < want and tries < want + REGISTER_RETRIES:
            tries += 1
            last = capture_photo(scene, oid, region, names=names, confirm=yes, shots=1, delay=delay, auto=True)
            if last.get("stopped_at") or (not last.get("ok") and "相机" in str(last.get("error", ""))):
                _say(be, "流程停下，请回电脑看")
                return dict(ok=False, stopped_at=f"photo_{region}", error=last.get("error"), detail=last, done=report)
            if last.get("accepted"):
                got_n += 1
            else:
                _say(be, f"这张没认出{name}，请重新摆一下，旁边别放别的东西")
        report[region] = dict(wanted=want, accepted=got_n, tries=tries, last_error=None if got_n == want else (last or {}).get("error") or "不止一块变化")
    n = len(_reg(oid)["photos"])
    ok = all(v["accepted"] == v["wanted"] for v in report.values())
    _say(be, f"{name}登记完成，一共 {n} 张" if ok else f"{name}登记结束，有几张没拍成，请回电脑看")
    _log("register", object=oid, report=report, photos=n)
    return dict(ok=ok, object=oid, photos=n, regions=report, arm_left_at=scene["regions"][list(shots)[-1]]["view_pose"],
                check=f".venv/bin/python scripts/eval_registered_object.py {oid}")


# ---- 抓取位到桌面的差量 ----
def _stop(step: str, r: dict, **kw) -> dict:
    err = r.get("error") or r.get("reason") or "这一步没成"
    if "could not open port" in str(err):      # 串口都没打开：机械臂没连上、没动，不是"停在这一步、保持力矩"（真机 12-07 23:5x）
        nxt = "串口没打开，机械臂没连上、也没动。检查从臂的电源和 USB 线（串口按 USB 物理口区分，要插回原来那个口），再 rt capture state"
    elif "夹爪没张开" in str(err):
        # 项目二的 recover 只在起点区那边（用手腕相机看过夹指之间是空的）才自己张开，停放位上照样拒绝
        nxt = "夹爪没张开。先看一眼夹指之间有没有东西；没有就 rt capture open --allow-motion 原地张开（只动夹爪），再重来"
    else:
        nxt = "机械臂停在这一步的位置、保持力矩。先看一眼机械臂，再 rt capture state；没问题再 rt capture recover --allow-motion"
    return dict(ok=False, stopped_at=step, error=err, detail=r, next=nxt, **kw)


def open_gripper(scene: dict, confirm) -> dict:
    """原地张开夹爪：项目二命令 grip open（前五个关节保持在当前读数，只动夹爪）。

    给 recover 管不到的情况用：项目二的 recover 只在起点区那边用手腕相机确认"夹指之间是空的"才自己张开，在停放位上夹爪没张开就拒绝，
    start 也拒绝（2026-12-13 20:0x：录眼药水瓶示范中途停下，夹爪停在 1964、机械臂在停放位，两条都拒绝）。
    夹指之间有没有东西由本人看一眼确认，所以先问。已经张开就不动。
    """
    be = backend(scene)
    st = be.arm_state()
    if not st.get("ok"):
        return _stop("state", st.get("detail") or {})
    joints = (st.get("detail") or {}).get("joints")
    if st.get("gripper") == "open":
        return dict(ok=True, moved=False, joints=joints, note="夹爪已经张开，没动")
    if not confirm(f"原地张开夹爪（项目二命令 grip open：只动夹爪，前五个关节不动；现在读数 {joints}）。"
                   "先看一眼：夹指之间没有东西、张开不会掉下什么。可以动吗？"):
        return dict(ok=False, error="没有同意，机械臂没动", joints=joints)
    r = be._cmd("grip", "open")
    if not r.get("ok"):
        return _stop("grip_open", r)
    after = be.arm_state()
    if not after.get("ok") or after.get("gripper") != "open":
        return _stop("check", dict(after.get("detail") or {}, error="张开以后读数还不像张开的"))
    return dict(ok=True, moved=True, gripper=r.get("gripper"), before=joints, joints=(after.get("detail") or {}).get("joints"), pose=after.get("pose"))


def touch_point(scene: dict, confirm, keys: str | None = None, flags: tuple = ()) -> dict:
    """量一个点：药盒摆在起点区 → 拍照定位 → 人把药盒拿走 → 机械臂走到那个抓取位 → 操作者往下点到指尖碰桌面 → 记下 → 回停放位。

    confirm(问题) → bool，每条会动的命令之前问一次；keys 只在测试里给（代替键盘）。
    """
    be = backend(scene)
    dest = config.lib_dir() / "scenes" / scene["id"] / "table_touch.jsonl"
    done = [json.loads(line) for line in dest.read_text().splitlines()] if dest.exists() else []

    def moving(word: str, why: str) -> dict | None:
        if not confirm(f"{why}（项目二命令 {word}）。可以动吗？"):
            return None
        return be._cmd(word)

    st = be.arm_state()
    if not st.get("ok"):
        return _stop("state", st.get("detail") or {})
    if st["pose"] != "park":
        r = moving("park", f"机械臂现在在 {st['pose']}，要先去停放位，让出起点区")
        if r is None:
            return dict(ok=False, stopped_at="park", error="没有同意，机械臂没动")
        if not r.get("ok"):
            return _stop("park", r)
    r = be._cmd("look")
    if not r.get("ok") or not r.get("found"):
        return _stop("look", r, hint="药盒要摆在起点区里（量哪个点就摆哪）")
    if not r.get("reachable", True):
        return _stop("look", r, hint="这个位置不在手教覆盖的范围里，换个位置")
    center = r.get("center_ref")
    if not confirm(f"找到药盒，位置 {center}。现在把药盒拿走（桌面空着量），拿走了吗？"):
        return dict(ok=False, stopped_at="remove_box", error="没有继续，机械臂没动")
    for word, why in (("hover", "移到刚才那个位置的上方"), ("descend", "慢速下降到抓取位")):
        r = moving(word, why)
        if r is None:
            return dict(ok=False, stopped_at=word, error="没有同意；机械臂停在上一步的位置", next="rt capture recover --allow-motion")
        if not r.get("ok"):
            return _stop(word, r)
    rec_p = session() / f"touch_{datetime.now():%H%M%S}.json"
    r = be._cmd("rttouch", rec_p, flags=flags, stdin=keys, interactive=keys is None, timeout=900)
    if not r.get("ok"):
        return _stop("rttouch", r)
    out = dict(ok=True, saved=bool(r.get("saved")), k=r.get("k"), delta_read=r.get("delta_read"), backed_off=r.get("backed_off"))
    if r.get("saved"):
        rec = json.loads(rec_p.read_text())
        rec["point"] = len(done) + 1
        with dest.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done.append(rec)
        out.update(point=rec["point"], center_ref=rec["target"]["center_ref"])
    _log("touch", result=r, points=len(done))
    back = moving("recover", "量完了，抬高回停放位")
    out["recovered"] = bool(back and back.get("ok"))
    if back is not None and not back.get("ok"):
        out.update(ok=False, stopped_at="recover", error=back.get("error"), detail=back)
    out["summary"] = touch_summary(done)
    return out


AUTO_TOUCH = dict(step=0.03, max_k=0.6, push_stop=12)      # 每步约 1.5 mm（肩约 3 计数）；落后多出 12 计数算碰到。12 没有实测依据，量完看记录再定
AUTO_TOUCH_ANGLE = 89.0         # 量桌面时手腕的朝向：和杯子两次真机抓取用的（89.3°）一样


def touch_spots(scene: dict) -> list[list[float]]:
    """量桌面的 5 个点：起点区范围的中心，加上四个角往里收四分之一。位置来自场景库。"""
    b = scene["regions"]["start"]["bounds_px"]
    (x0, x1), (y0, y1) = b["x"], b["y"]
    cx, cy, dx, dy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 4, (y1 - y0) / 4
    return [[cx, cy], [cx - dx, cy - dy], [cx + dx, cy - dy], [cx + dx, cy + dy], [cx - dx, cy + dy]]


def touch_auto(scene: dict, point: int, confirm, flags: tuple = ()) -> dict:
    """自动量一个点：桌面空着，机械臂到这个点的抓取位，自己一小步一小步往下探到指尖碰到桌面（rtguard），记下，回停放位。
    每个点一次调用；同一个点重量会追加一条记录（汇总时取每个点最新的一条）。"""
    be = backend(scene)
    spots = touch_spots(scene)
    if not 1 <= point <= len(spots):
        return dict(ok=False, error=f"--point 要在 1–{len(spots)} 之间")
    dest = config.lib_dir() / "scenes" / scene["id"] / "table_touch.jsonl"
    x, y = spots[point - 1]
    base = ("--grasp-k", 0, "--touch-step", AUTO_TOUCH["step"], "--touch-max", AUTO_TOUCH["max_k"], "--touch-push-stop", AUTO_TOUCH["push_stop"], *flags)
    st = be.arm_state()
    if not st.get("ok"):
        return _stop("state", st.get("detail") or {})
    if not confirm(f"量第 {point} 个点 {[round(x, 1), round(y, 1)]}：桌面要空着。机械臂会移到这个点上方、下降、往下探到碰到桌面，再回停放位。可以动吗？"):
        return dict(ok=False, stopped_at="confirm", error="没有同意，机械臂没动")
    r = be._cmd("rtaim", x, y, AUTO_TOUCH_ANGLE, flags=base)
    if not r.get("ok"):
        return _stop("rtaim", r)
    for word in ("hover", "descend"):
        r = be._cmd(word, flags=base)
        if not r.get("ok"):
            return _stop(word, r)
    rec_p = session() / f"touch_auto_{datetime.now():%H%M%S}.json"
    r = be._cmd("rtguard", rec_p, flags=base, timeout=300)
    if not r.get("ok"):
        return _stop("rtguard", r)
    rec = dict(json.loads(rec_p.read_text()), point=point)
    out = dict(ok=True, point=point, center_ref=[x, y], contact=r["contact"], k=r.get("k"), k_trigger=r.get("k_trigger"), push=r.get("push"),
               pushes=[s.get("push") for s in rec["steps"]], record=str(rec_p))
    if r["contact"]:
        with dest.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    _log("touch_auto", result=r, point=point)
    back = be._cmd("recover", flags=base)
    out["recovered"] = bool(back.get("ok"))
    if not back.get("ok"):
        out.update(ok=False, stopped_at="recover", error=back.get("error"), detail=back)
    done = [json.loads(line) for line in dest.read_text().splitlines()] if dest.exists() else []
    out["summary"] = touch_summary(done)
    return out


def touch_summary(points: list[dict]) -> dict:
    """几个点量下来：下探量（k 个 UP）一致不一致。一致说明桌面和手教的抓取层平行，全场可以用一个差量。"""
    if not points:
        return dict(points=0, wanted=TOUCH_POINTS)
    points = list({p.get("point", i): p for i, p in enumerate(points)}.values())       # 同一个点量了几次：取最新的
    k = np.array([p["k"] for p in points], float)
    return dict(points=len(points), wanted=TOUCH_POINTS, k_each=[round(float(v), 3) for v in k], k_mean=round(float(k.mean()), 3),
                k_spread=round(float(k.max() - k.min()), 3),
                centers=[[round(v, 1) for v in p["target"]["center_ref"]] for p in points],
                note="k 的单位是项目二的 UP（它的注释：1 个 UP 约 5 cm，没有在这个项目里量过）")


# ---- 一条示范 ----
def record_demo(scene: dict, oid: str, confirm, flags: tuple = (), trial: bool = False) -> dict:
    """录一条遥操作示范，读出：在哪合的爪、夹住时夹爪读数、在哪松的手。物体已经用照片登记过的话，开始前先拍照记下它在哪。

    用的是项目二的 teleop：从臂在起始姿势、夹爪张开；主臂摆到同样姿态后开始跟随；夹起、放下、松开夹爪停 1 秒，从臂自己回起始姿势。
    """
    be = backend(scene)
    od = library.obj(oid)
    odir = _objdir(oid)
    mode = (od.get("grip") or {}).get("mode", "p2_default")
    extra = ("--grip-cap", "none", "--grip-lead", TELEOP_GRIP_LEAD) if mode == "force" or (od.get("grip") or {}).get("source") == "demo" else \
        ("--grip-cap", od["grip"]["cap"]) if mode == "width" else ()
    if od.get("grip_max") is not None:
        # 窄物体放宽夹爪上限（物体库顶层 grip_max，本人 2026-12-13 定）：遥操作按项目二的 LIMITS 截主臂给的夹爪目标，不放宽就合不到物体上
        try:
            P2Backend.grip_max_ok(od, be.grip_ceiling)
        except ValueError as e:
            return dict(ok=False, stopped_at="config", error=f"物体库 {oid}：{e}")
        extra = (*extra, f"--grip-max={od['grip_max']}")
    gm = (f"--grip-max={od['grip_max']}",) if od.get("grip_max") is not None else ()     # 去停放位、起始姿势也带：夹爪那一轴按同一个上限

    st = be.arm_state()
    if not st.get("ok"):
        return _stop("state", st.get("detail") or {})
    if st.get("gripper") == "closed":
        # 示范要从夹爪张开开始。没张开就带着它去停放位（项目二的 park 不看夹爪、夹爪保持原样）是白走一趟，还可能带着东西走：动之前就停
        #（2026-12-13 20:02：上一条示范中途停下，夹爪停在 1965，带着走到停放位以后 start 才拒绝）
        return _stop("state", dict(st.get("detail") or {}, error="夹爪没张开：先人工确认夹指之间没有东西"))
    located = None
    if (odir / "appearance.npz").exists():
        if st["pose"] != "park":
            if not confirm(f"机械臂现在在 {st['pose']}，先去停放位给物体拍照（项目二命令 park）。可以动吗？"):
                return dict(ok=False, stopped_at="park", error="没有同意，机械臂没动")
            r = be._cmd("park", flags=gm)
            if not r.get("ok"):
                return _stop("park", r)
            st = dict(st, pose="park")
        obs = be.observe("start", [oid])
        if obs.ok and obs.detections:
            located = obs.detections[0].pose_px
    if st["pose"] != "start":
        if not confirm("去起始姿势（项目二命令 start），示范从这里开始。可以动吗？"):
            return dict(ok=False, stopped_at="start", error="没有同意")
        r = be._cmd("start", flags=gm)
        if not r.get("ok"):
            return _stop("start", r)
    if not confirm("开始录：把主臂摆成和从臂一样的姿态就会开始跟随；夹起、放到垫子上、松开夹爪停 1 秒就结束。" +
                   (f"夹爪限力：指令最多比读数多 {TELEOP_GRIP_LEAD}。" if mode == "force" else "") + "准备好了吗？"):
        return dict(ok=False, stopped_at="teleop", error="没有开始")
    log_p = session() / f"demo_{oid}_{datetime.now():%H%M%S}.joints.txt"
    r = be._cmd("teleop", flags=(*flags, *extra), interactive=True, env={"AGENT_JOINT_LOG": str(log_p)}, timeout=240)
    _log("demo", object=oid, result=r, joint_log=str(log_p), located=located)
    if not r.get("ok") or r.get("ended") not in ("released", "home"):
        return _stop("teleop", r, joint_log=str(log_p))
    s = demo.summarise(log_p)
    if not s["ok"]:
        return dict(ok=False, stopped_at="summarise", error=s["error"], joint_log=str(log_p))
    rec = dict(s, object=oid, scene=scene["id"], recorded=datetime.now().isoformat(timespec="seconds"), ended=r["ended"],
               seconds=r.get("seconds"), located_px=located, grip_limit=dict(mode=mode, lead=TELEOP_GRIP_LEAD if mode == "force" else None),
               joint_log=log_p.name)
    if located is not None and not trial:
        # teleop 结束回 start。不要为了可选的落点记录自动移动，也不能混用其他姿态的空垫照片。
        if scene["regions"]["pad"]["view_pose"] != "start":
            rec["pad_skipped"] = "view_pose_mismatch"
        else:
            obs = be.observe("pad", [oid])
            if obs.ok and obs.detections:
                rec["placed_px"] = obs.detections[0].pose_px
    if trial:           # 试录（例如空着夹爪走一遍）：不进库，只留在采集目录里
        return dict(ok=True, trial=True, object=oid, ended=r["ended"], seconds=r.get("seconds"), hold_reading=s["hold_reading"],
                    hold_command=s["hold_command"], gripper_open=s["gripper_open"], max_lag=r.get("max_lag"), joint_log=str(log_p),
                    note="试录，没有写进库")
    ddir = odir / "demos"                 # 每条都留着（量重复性用）；demo.json 是最新的一条
    ddir.mkdir(exist_ok=True)
    n = len(list(ddir.glob("*.json"))) + 1
    rec["n"] = n
    shutil.copy2(log_p, ddir / f"{n:02d}.joints.txt")
    (ddir / f"{n:02d}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    shutil.copy2(log_p, odir / "demo.joints.txt")
    (odir / "demo.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    return dict(ok=True, object=oid, ended=r["ended"], seconds=r.get("seconds"), hold_reading=s["hold_reading"], gripper_open=s["gripper_open"],
                grasp_joints=s["grasp_joints"], release_joints=s["release_joints"], located_px=located, saved=str(odir / "demo.json"),
                pad_skipped=rec.get("pad_skipped"),
                note="已保存示范。需要执行 fit 才会更新抓取参数。")


# ---- 把示范换成抓放参数 ----
PLACE_CLEARANCE_K = 0.1    # 松手高度 = 抓取高度差量 + 这么多（约 5 mm，和项目二放药盒时留的余量同量级）


def fit_demo(scene: dict, oid: str) -> dict:
    """示范 → 物体库里的抓放参数。不碰硬件：只把示范的关节和项目二的手教表对照（启动器的 rtdemofit）。

    抓取高度：示范合爪处比药盒那一层高几个 UP。松手高度：不直接用示范松手处的高度（人手往往是从半空松的，姿态也和模型不一样，
    算出来的余量大），而是"抓取高度差量 + 一点余量"：同一个物体、夹在同一个高度，放回同样高的面上应该在同样的高度松手。示范松手处的数照记，供对照。
    """
    odir = _objdir(oid)
    if not (odir / "demo.json").exists():
        return dict(ok=False, error=f"{oid} 还没有示范")
    d = json.loads((odir / "demo.json").read_text())
    name = config.backend_name()
    be = P2Backend(session(), scene, fake=name != "p2")          # 只算数：mock / p2fake 下走假模式，真机下也不开串口
    r = be._cmd("rtdemofit", odir / "demo.json")
    if not r.get("ok") or r.get("grasp_k") is None:
        return dict(ok=False, error=r.get("error") or "示范里没有记下物体的位置，对照不了", detail=r)
    grasp_k = round(float(r["grasp_k"]), 2)
    place_k = round(grasp_k + PLACE_CLEARANCE_K, 2)
    p = odir / "object.yaml"
    od = yaml.safe_load(p.read_text())
    od["grasp"] = dict(k_up=grasp_k, hold_reading=d["hold_reading"], source="demo", residual_counts=r["grasp_residual"])
    # 合爪方式问规则库（libraries/strategies/rules.yaml）：有示范时，软的 → 限力合爪，其余 → 合到示范时的指令
    close = strategy.resolve(dict(native=False, has_demo=True, rigidity=strategy.rigidity(od.get("material"))))
    if close["method"].get("close") in ("limited", "full"):
        od["grip"] = dict(mode=close["method"]["close"], source="demo", demo_command=d.get("hold_command"), rule=close["by"]["close"])
    elif d.get("hold_command") is not None and (od.get("grip") or {}).get("mode") in (None, "force", "width"):
        # 合爪合到示范时的指令为止。"顶住就停"的规则在真机上对杯子不成立（2026-12-06：停在 1658，比示范的 1818 松，被判成空夹）
        od["grip"] = dict(mode="width", cap=int(d["hold_command"]), judge="lead", source="demo")
    od["place"] = dict(k_up=place_k, rule="grasp_k + 余量", demo_release_k=r.get("place_k"), demo_release_residual=r.get("place_residual"))
    od.setdefault("registered", {})["demo"] = d.get("recorded")
    p.write_text(yaml.safe_dump(od, allow_unicode=True, sort_keys=False))
    _log("fit", object=oid, fit=r, grasp_k=grasp_k, place_k=place_k)
    return dict(ok=True, object=oid, grasp_k=grasp_k, hover_k=r.get("hover_k"), place_k=place_k, hold_reading=d["hold_reading"],
                grasp_residual=r["grasp_residual"], demo_release_k=r.get("place_k"), demo_release_residual=r.get("place_residual"),
                note="单位是项目二的 UP（它的注释：1 个 UP 约 5 cm）。改了物体库，用到它的配方要重新空跑和批准")


# ---- 手腕参考画面（按手腕相机对正用的"对正时应该是什么样"）----
WRISTREF_SHOTS = 3          # 本人摆瓶子拍几张：每张之间原地转一下瓶子（标签朝向不同），运行时取最像的那张。Claude 定的
WRISTREF_DRIFT_PX = 6.0     # 标定里任何一下，瓶子在画面里离"按读数换算的实际位置应该在的地方"超过这么多像素：标定作废（原因先看机械臂读数）。Claude 定的
WRISTREF_ARM_OFF = 6.0      # 读数和指令的差里平移解释不了的部分（例如肩关节单独往下沉）超过这么多计数：画面对不上先算机械臂的，不说瓶子被碰。Claude 定的
WRISTREF_COND_MAX = 8.0     # 标定出的雅可比两个方向差得太多（条件数）就不用：说明有一个方向画面几乎不动。Claude 定的。
                            # 原来是 4；12-08 真机三次 4.5–6.0（按读数拟合）：夹取高度上伸缩方向在手腕画面里每基准像素只动 1–2 px、左右 4–8 px，
                            # 是相机顺着伸缩方向看决定的，不是噪声。12-09 放宽到 8（本人同意"两件都做"时一起改的）
WRISTREF_PX_MIN = 1.0       # 挪 1 个基准像素，画面里至少要动这么多像素，否则看不出挪没挪。Claude 定的


def wrist_reference(scene: dict, oid: str, pose: str, confirm, shots: int = WRISTREF_SHOTS) -> dict:
    """拍手腕参考画面（本人 2026-12-08 定："参考画面我手摆瓶子拍"）。机械臂到示范时物体的位置、降到示范的夹取高度、夹爪张开：

    1. 拍一张两指之间空着的；
    2. 每一张：本人把瓶子立着摆进两指中间、手拿开 → 合爪（读数顶住了才算瓶子在两指之间）→ 张开 → 回到准确的抓取位 → 拍。
       合爪会把瓶子推到两指正中，所以参考画面里的位置就是"一合就夹得住"的位置。两张之间本人原地转一下瓶子；
    3. 标定：前后左右各挪 probe_ref_px 个基准像素再回来，量"挪 1 个基准像素，画面里瓶子动多少像素"。回到原处瓶子要还在原处；
    4. 抬回高处、回停放位，写进 libraries/objects/<物体>/wrist_ref/<姿态>/（旧的留一份）。

    命令和抓的时候一样带物体库的开关（示范高度、抬高悬停、合爪上限、手腕固定朝向）。每段会动的之前问一次；本人摆瓶子靠这个问答等着。
    """
    import cv2

    from . import wristref
    from .backends import p2 as p2mod

    od = library.obj(oid)
    var = (od.get("poses") or {}).get(pose)
    if var is None:
        return dict(ok=False, error=f"物体库 {oid} 没有摆法 {pose}")
    fields = P2Backend._variant_fields(od, var, pose)
    cfg = dict(fields.get("align_cfg") or {}, probe_ref_px=((od.get("align") or {}) | (var.get("align") or {})).get("probe_ref_px"))
    if fields["align"] != "wrist_ref":
        return dict(ok=False, error=f"物体库 {oid} 的 {pose} 不是按手腕参考画面对正（align.mode 不是 wrist_ref）")
    missing = [k for k in (*p2mod.WRIST_ALIGN_KEYS, "probe_ref_px") if cfg.get(k) is None]
    if missing or fields.get("grasp_k") is None:
        return dict(ok=False, error=f"物体库 {oid} 的 {pose} 少了 {missing or ['grasp.k_up']}，不替它补数")
    try:
        P2Backend.hover_extra_ok(fields)              # 和 pick 定位时同一个检查：写错的数不写进 adapter.json、不带给启动器
    except ValueError as e:
        return dict(ok=False, error=f"物体库 {oid} 的 {pose}：{e}")
    odir = _objdir(oid)
    loc = json.loads((odir / "demo.json").read_text()).get("located_px") if (odir / "demo.json").exists() else None
    if not loc:
        return dict(ok=False, error=f"{oid} 没有示范，或者示范没有记下物体在哪：参考画面在示范的位置拍")
    probe = float(cfg["probe_ref_px"])
    if not 0 < 2 * probe <= min(float(cfg["step_max_ref_px"]), _shift_step_hard()):
        return dict(ok=False, error=f"probe_ref_px {probe:g} 的两倍要在每次挪动的上限以内")

    name = config.backend_name()
    backend(scene)                                       # 只做后端和硬件开关的检查
    work = session() / f"wristref_{oid}_{pose}_{datetime.now():%H%M%S}"
    be = P2Backend(work, scene, fake=name == "p2fake")  # 单独一个目录：开关写在它自己的 adapter.json 里，不影响同一天别的采集命令
    be.out.mkdir(parents=True, exist_ok=True)
    (be.out / "adapter.json").write_text(json.dumps({"look_seq": 0, **fields}))
    imgs = work / "img"
    imgs.mkdir(parents=True, exist_ok=True)
    log: dict = dict(object=oid, pose=pose, work=str(work), shots=[], probes=[])

    def snap(tag: str):
        path = imgs / f"{tag}.png"
        r = be._cmd("rtsnap", "wrist", path)
        return r, (cv2.imread(str(path)) if r.get("ok") else None), path

    def say(text: str) -> None:
        _say(be, text)

    def leave(out: dict) -> dict:
        """在夹取高度出了问题：夹爪张着的话，问一次再竖直抬回高处、回停放位。"""
        _log("wristref", **log, result={k: v for k, v in out.items() if k != "detail"})
        if not confirm("竖直抬回高处，再回停放位（项目二命令 hover → park；夹爪张着）。可以动吗？"):
            return dict(out, next="机械臂停在夹取高度、保持力矩。rt capture recover --allow-motion")
        for word in ("hover", "park"):
            r = be._cmd(word)
            if not r.get("ok"):
                return dict(out, lifted=False, lift_error=_stop(word, r))
        return dict(out, lifted=True)

    st = be.arm_state()
    if not st.get("ok"):
        return _stop("state", st.get("detail") or {})
    if st["pose"] != "park" or st["gripper"] != "open":
        return dict(ok=False, stopped_at="state", error=f"机械臂要在停放位、夹爪张开（现在 {st['pose']}、夹爪 {st['gripper']}）：先 rt capture recover --allow-motion")
    x, y, yaw = float(loc["x"]), float(loc["y"]), float(loc.get("yaw", 0.0))
    if not confirm(f"拍 {oid} {pose} 的手腕参考画面：起点区先清空。机械臂到示范时物体的位置 ({x:.1f}, {y:.1f}) 上方高处，"
                   f"再下到示范的夹取高度（比药盒那一层高 {fields['grasp_k']} 个 UP），夹爪张开，手腕固定在 底座 {fields['wrist_rel']:+d}。可以动吗？"):
        return dict(ok=False, stopped_at="confirm", error="没有同意，机械臂没动")
    r = be._cmd("rtaim", x, y, yaw)
    if not r.get("ok"):
        return _stop("rtaim", r)
    for word in ("hover", "descend"):
        r = be._cmd(word)
        if not r.get("ok"):
            return _stop(word, r)
    log["joints"] = r.get("joints")
    r, empty, empty_p = snap("empty")
    if empty is None:
        return leave(dict(ok=False, stopped_at="snap_empty", error=r.get("error") or "手腕相机没拍到"))

    good = []
    for i in range(1, shots + 1):
        say("请把瓶子立着摆到两指中间，摆成示教时夹的位置，摆好手拿开，回电脑确认" if i == 1 else
            f"第 {i} 张。请把瓶子原地转大约三分之一圈，再摆回两指中间，手拿开，回电脑确认")
        if not confirm(f"第 {i}/{shots} 张：瓶子立着摆在两指中间" + ("（原地转了大约三分之一圈）" if i > 1 else "") +
                       "，手离开夹爪了吗？确认后合爪再张开（夹爪自己把瓶子推正），回到抓取位再拍"):
            break
        g = be._cmd("grip", "close")
        if not g.get("ok") or g.get("gripper") is None or g.get("command") is None:
            return dict(_stop("grip_close", g), **log)              # 合没合上不知道：不抬，等人看
        lead = int(g["command"]) - int(g["gripper"])
        held = lead > p2mod.HOLD_LEAD_MIN
        snap(f"held_{i}")
        o = be._cmd("grip", "open")
        if not o.get("ok"):
            return dict(_stop("grip_open", o), **log)
        z = be._cmd("rtshift", 0, 0)            # 合爪、张开时项目二每开一次串口目标就设成当前读数，肩会沉几个计数：回到准确的抓取位再拍
        if not z.get("ok"):
            return leave(dict(ok=False, stopped_at="rtshift", error=z.get("error"), detail=z))
        r, ref, ref_p = snap(f"ref_{i}")
        t = wristref.make_template(empty, ref) if ref is not None else dict(ok=False, reason="no_photo")
        row = dict(n=i, held=held, gripper=g["gripper"], command=g["command"], lead=lead, photo=str(ref_p),
                   template={k: v for k, v in t.items() if k != "mask"},
                   arm=dict(offset=z.get("offset"), target=z.get("target"), joints=z.get("joints")))
        log["shots"].append(row)
        if held and t.get("ok"):
            good.append((i, ref, ref_p, t))
            say("这张可以")
        else:
            say("这张不行，" + ("合爪没顶住，瓶子不在两指之间" if not held else "画面里看不出摆了瓶子"))
    if not good:
        return leave(dict(ok=False, stopped_at="shots", error="没有一张能用：合爪要顶住（指令比读数多 20 以上），画面里要看得出瓶子", shots=log["shots"]))

    # 标定：用最后一张（瓶子现在就在那个位置）。前后左右各挪 probe 再回来
    n_last, ref_img, _, t_last = good[-1]
    say("标定，机械臂会前后左右小幅挪动，瓶子别碰")
    if not confirm(f"标定：在夹取高度沿 x、y 各挪 ±{probe:g} 个基准像素（约 {probe * 1.5:.0f} mm）再回来，一共 6 下，瓶子别碰。可以动吗？"):
        return leave(dict(ok=False, stopped_at="probe_confirm", error="没有标定，参考没有存"))
    # 标定的起点重拍一张（机械臂没动过，还在最后一张参考的位置）：画面的偏移量都相对这一张算。
    # 12-08 23:19：语音提示"把瓶子转三分之一圈"之后本人按了回车（= 不拍），瓶子已经转过，标定却还拿第 1 张参考比，平白多出 7–12 px。
    # 参考画面照样存拍的那张（合爪推正后的样子）；这里只记一下瓶子在拍完参考之后动了多少
    r, start_img, start_p = snap("probe_0")
    if start_img is None:
        return leave(dict(ok=False, stopped_at="probe", error=r.get("error") or "手腕相机没拍到"))
    m0 = wristref.match(start_img, ref_img, t_last["bbox"], t_last["mask"])
    log["since_ref"] = dict(e=m0.get("e"), score=m0.get("score"), photo=str(start_p), last_shot=log["shots"][-1]["n"], ref_shot=n_last)
    if not m0.get("ok") or m0["score"] < float(cfg["min_score"]):
        # 最后一张没拍成（合爪没顶住、画面里看不出瓶子）时本人可能重新摆过瓶子：参考那张的模板框不一定还框着瓶子，标定会量成桌面
        return leave(dict(ok=False, stopped_at="probe_start", shots=log["shots"], since_ref=log["since_ref"],
                          error=f"标定起点那张和第 {n_last} 张参考对不上（分数 {m0.get('score')}，下限 {cfg['min_score']}）："
                                "拍完参考之后瓶子被挪过或者不在两指之间了。参考没有存，请重拍"))
    flags = ("--shift-step-max", 2 * probe, "--shift-total-max", probe)
    for k, (dx, dy) in enumerate(((probe, 0), (-2 * probe, 0), (probe, 0), (0, probe), (0, -2 * probe), (0, probe)), 1):
        s_ = be._cmd("rtshift", dx, dy, flags=flags)
        if not s_.get("ok"):
            return leave(dict(ok=False, stopped_at="probe", error=s_.get("error"), detail=s_))
        r, img, pth = snap(f"probe_{k}")
        m = wristref.match(img, start_img, t_last["bbox"], t_last["mask"]) if img is not None else dict(ok=False)
        log["probes"].append(dict(k=k, offset=s_.get("offset"), target=s_.get("target"), joints=s_.get("joints"), err=s_.get("err"),
                                  e=m.get("e"), score=m.get("score"), photo=str(pth)))
        if not m.get("ok"):
            return leave(dict(ok=False, stopped_at="probe", error="标定时手腕照片没拍到", probes=log["probes"]))
    scores = [p_["score"] for p_ in log["probes"]]
    # 按读数算机械臂实际挪了多少（小幅平移时舵机常常走不到指令，见 wristref.actual_offsets），雅可比拟合在实际偏移量上
    # 起点那一行的读数取最后一次真正去过的位置（最后一张的 rtshift 0 0，不管那张能不能用）：起点照片就是在那儿拍的
    arm0 = log["shots"][-1]["arm"]
    pts = [dict(arm0, e=[0.0, 0.0]), *log["probes"]]
    act = wristref.actual_offsets([p_["offset"] for p_ in pts], [p_["target"] for p_ in pts], [p_["joints"] for p_ in pts])
    fit = wristref.fit_jacobian([(o_, p_["e"]) for o_, p_ in zip(act["actual"], pts)])
    fit_cmd = wristref.fit_jacobian([(p_["offset"], p_["e"]) for p_ in pts])          # 只留作对照：按指令算的
    drift = max(fit["res_px"])
    k_off, j_off, v_off = wristref.worst_joint(enumerate(act["off_plane"]))
    k_err, j_err, v_err = wristref.worst_joint(enumerate(act["err"]))
    arm = dict(actual_ref=act["actual"], err=act["err"], off_plane=act["off_plane"], counts_per_ref=act["M"],
               worst_off_plane=dict(k=k_off, joint=wristref.JOINT_NAMES[j_off], counts=v_off),
               worst_err=dict(k=k_err, joint=wristref.JOINT_NAMES[j_err], counts=v_err))

    def at(k: int) -> str:
        return "拍参考那一下" if k == 0 else f"第 {k} 下"

    why = None
    if min(scores) < float(cfg["min_score"]):
        why = f"标定时有一张匹配分数 {min(scores):.2f}，低于 {cfg['min_score']}"
    elif drift > WRISTREF_DRIFT_PX:
        # 先看机械臂：读数有没有走到指令。平移解释不了的偏差（例如肩关节单独往下沉、高度变了）大，画面对不上就不能算到瓶子头上
        k_, p_ = k_off, pts[k_off]
        if abs(v_off) > WRISTREF_ARM_OFF:
            jj = j_off
            why = (f"机械臂没走到指令的位置：{at(k_)}{wristref.JOINT_NAMES[jj]}读数 {p_['joints'][jj]}、指令 {p_['target'][jj]}"
                   f"（{'低' if p_['joints'][jj] < p_['target'][jj] else '高'} {abs(p_['joints'][jj] - p_['target'][jj])} 计数）；"
                   f"读数和指令的差里不是平移、换算不进标定的部分有 {abs(v_off):.0f} 计数（像肩关节单独往下沉，是高度变了）。"
                   f"画面因此和预期差 {drift:.1f} px（上限 {WRISTREF_DRIFT_PX:g}），这种情况下分不出瓶子有没有被碰。标定作废")
        else:
            why = (f"机械臂按读数换算走到了（偏出平移的部分最多 {abs(v_off):.0f} 计数），瓶子在画面里却和预期差 {drift:.1f} px"
                   f"（{at(int(np.argmax(fit['res_px'])))}，上限 {WRISTREF_DRIFT_PX:g}）：瓶子被碰动了，或者画面里认错了位置。标定作废")
    elif fit["cond"] > WRISTREF_COND_MAX or min(fit["px_per_ref"]) < WRISTREF_PX_MIN:
        why = f"标定结果不可用：条件数 {fit['cond']}、每基准像素 {fit['px_per_ref']} 画面像素"
    out = leave(dict(ok=why is None, error=why, shots=log["shots"], jacobian=fit, jacobian_commanded=fit_cmd, arm=arm,
                     residual_max_px=round(drift, 2), probe_scores=scores, since_ref=log["since_ref"]))
    if out.get("lifted"):
        # 本人 2026-12-09 02:5x 要的：瓶子还在本人摆的地方（刚好在两指中间），机械臂回到停放位、本人拿走之前，用支架相机定位一次。
        # 拍参考时机械臂瞄的点（x, y）相对这个瓶子轮廓在哪，就是该瞄的点的真值。只读：不动机械臂
        out["stand"] = _stand_truth(be, oid, pose, [x, y], since_ref=log["since_ref"], calibrated=why is None)
        _log("wristref_stand", object=oid, pose=pose, work=str(work), stand=out["stand"])
    if why is not None:
        say("标定不对，参考没有存，请回电脑看原因")
        return out

    dest = wristref.ref_dir(config.lib_dir(), oid, pose)
    if dest.exists():
        shutil.move(dest, dest.with_name(f"{pose}.{datetime.fromtimestamp((dest / 'ref.json').stat().st_mtime if (dest / 'ref.json').exists() else time.time()):%Y%m%d_%H%M%S}"))
    dest.mkdir(parents=True)
    shutil.copy2(empty_p, dest / "empty.png")
    shots_meta = []
    for n, _, pth, t in good:
        shutil.copy2(pth, dest / f"ref_{n}.png")
        cv2.imwrite(str(dest / f"mask_{n}.png"), t["mask"])
        row = next(r_ for r_ in log["shots"] if r_["n"] == n)
        shots_meta.append(dict(n=n, image=f"ref_{n}.png", mask=f"mask_{n}.png", bbox=t["bbox"], area_frac=t["area_frac"], center=t["center"],
                               hold=dict(gripper=row["gripper"], command=row["command"], lead=row["lead"]),
                               # 照片不进 git：记下哈希，换了能查出来（和空桌面照片的记录一个道理）
                               sha256=library._sha256(dest / f"ref_{n}.png"), mask_sha256=library._sha256(dest / f"mask_{n}.png")))
    meta = dict(object=oid, pose=pose, scene=scene["id"], captured=datetime.now().isoformat(timespec="seconds"), by="rt capture wristref",
                target_ref=[x, y], wrist_rel=fields["wrist_rel"], grasp_k=fields["grasp_k"], grip_cap=fields.get("grip_cap"),
                joints=log.get("joints"), image_size=[int(empty.shape[1]), int(empty.shape[0])], shots=shots_meta,
                rejected=[r_ for r_ in log["shots"] if r_["n"] not in {g_[0] for g_ in good}],
                jacobian=dict(fit, fit_on="actual", probe_ref_px=probe, from_shot=n_last, probes=log["probes"], residual_max_px=round(drift, 2),
                              arm=arm, commanded_fit=fit_cmd, relative_to="probe_0", since_ref=log["since_ref"]),
                stand=out.get("stand"),
                work=str(work), note="本人手摆瓶子、合爪再张开后拍的；e = 画面里瓶子相对参考的位置（像素），J：挪 1 个基准像素 e 变多少")
    (dest / "ref.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    say("参考画面存好了，请把瓶子拿走")
    return dict(out, saved=str(dest), shots_used=[g_[0] for g_ in good],
                check="打开 ref_*.png 和 probe_*.png 看一眼：瓶子在两指之间、画面里能看清；J 的两列大小应该差不多")


def _stand_truth(be, oid: str, pose: str, target: list[float], since_ref: dict | None = None, calibrated: bool = True) -> dict:
    """拍完参考、回到停放位以后，瓶子还没拿走：支架相机定位一次，算出拍参考时瞄的点相对瓶子轮廓在哪（wristref.aim_fraction）。
    定位不到、认成别的摆法、没有瓶底点时只记下原因，不影响参考存不存。
    量的是瓶子现在的位置。拍完参考以后瓶子可能动过的两种情况（标定没过；拍完参考到标定起点之间手腕画面里瓶子差了超过 WRISTREF_DRIFT_PX）
    照样算、数照样留，但 ok = False 并写明原因，不当真值。不拿 J 去修正：那点差也可能是瓶子原地转了、标签换了一面，支架相机看到的轮廓没变。"""
    from . import wristref

    e = (since_ref or {}).get("e")
    seen = dict(since_ref_e=e, calibrated=bool(calibrated))
    r = be.locate_registered(oid, "start")
    keep = {k: r.get(k) for k in ("center_ref", "base_ref", "angle_deg", "pose", "length", "width", "image", "camera_check") if r.get(k) is not None}
    keep.update(seen)
    if not r.get("ok") or not r.get("found"):
        return dict(ok=False, why=r.get("error") or r.get("reason") or "没找到", **keep)
    if r.get("pose") != pose:
        return dict(ok=False, why=f"支架相机认成了 {r.get('pose')}，不是 {pose}", **keep)
    if not r.get("base_ref"):
        return dict(ok=False, why="算不出瓶底点", **keep)
    t = [round(float(v), 1) for v in target]
    try:
        fr = wristref.aim_fraction(t, r["center_ref"], r["base_ref"])
    except ValueError as e:
        return dict(ok=False, why=str(e), **keep)
    doubt = []
    if not calibrated:
        doubt.append("标定没过，量的时候瓶子可能已经被碰过")
    if e is not None and float(np.hypot(*e)) > WRISTREF_DRIFT_PX:
        doubt.append(f"拍完参考到标定起点之间，手腕画面里瓶子差了 {float(np.hypot(*e)):.1f} px（上限 {WRISTREF_DRIFT_PX:g}）：瓶子可能被挪过或转过")
    return dict(ok=not doubt, target_ref=t, **fr, **keep, **({"why": "；".join(doubt)} if doubt else {}),
                note="k：拍参考时瞄的点在\"轮廓中心 → 瓶底点\"上的位置（0 = 中心，1 = 瓶底点）；side：偏出这条线多少基准像素")


def _shift_step_hard() -> float:
    from .backends import p2_launch

    return float(p2_launch.SHIFT_STEP_HARD)


# ---- 现在库里有什么 ----
def set_material(oid: str, material: str) -> str:
    """把材质写进物体库（在 names 那一行后面插一行，不重排文件，手写的注释留着）。只改库文件。"""
    if material not in library.MATERIALS:
        raise SystemExit(f"材质只能是 {sorted(library.MATERIALS)}")
    p = _objdir(oid) / "object.yaml"
    lines = [ln for ln in p.read_text().splitlines() if not ln.startswith(("material:", "material_source:"))]
    at = next(i for i, ln in enumerate(lines) if ln.startswith("names:"))
    while at + 1 < len(lines) and lines[at + 1].startswith(("- ", "  ")):          # names 写成多行列表时跳过列表项
        at += 1
    lines.insert(at + 1, f"material: {material}        # {library.MATERIALS[material]}")
    lines.insert(at + 2, "material_source: user        # 谁说的：user 本人填的 / llm 大模型从名字猜的 / measured 量出来的")
    p.write_text("\n".join(lines) + "\n")
    return material


def label_poses(oid: str, labels: dict[int, str]) -> dict:
    """给登记照片标摆放姿态（编号 → 名字，名字随便起，要和 object.yaml 里 poses 的键一致），重建外观。只改库文件，不碰硬件。"""
    odir = _objdir(oid)
    reg = _reg(oid)
    bad = [n for n in labels if not 1 <= n <= len(reg["photos"])]
    if bad:
        return dict(ok=False, error=f"没有这几张照片：{bad}（一共 {len(reg['photos'])} 张）")
    for n, pose in labels.items():
        reg["photos"][n - 1]["pose"] = pose
    (odir / "registration.json").write_text(json.dumps(reg, ensure_ascii=False))
    fps = [dict(p, hist=np.asarray(p["hist"], np.float32)) for p in reg["photos"]]
    app = register.build_appearance(fps)
    register.save_appearance(odir / "appearance.npz", app)
    # 自查：每张留出来，按其余照片认它的姿态
    loo = []
    for i, f in enumerate(fps):
        if not f.get("pose"):
            continue
        got = register.pose_of(f, register.build_appearance([g for j, g in enumerate(fps) if j != i]))
        loo.append(dict(photo=i + 1, pose=f["pose"], read_as=got["pose"], rivals=got["pose_rivals"]))
    _log("label", object=oid, labels={str(k): v for k, v in labels.items()})
    return dict(ok=True, object=oid, poses={f"{i + 1:02d}": p.get("pose") for i, p in enumerate(reg["photos"])}, leave_one_out=loo)


def status(scene: dict) -> dict:
    sdir = config.lib_dir() / "scenes" / scene["id"]
    touch = sdir / "table_touch.jsonl"
    objs = {}
    for od in sorted((config.lib_dir() / "objects").glob("*/object.yaml")):
        d = od.parent
        reg = _reg(d.name)
        objs[d.name] = dict(photos=len(reg["photos"]), appearance=(d / "appearance.npz").exists(), demo=(d / "demo.json").exists(),
                            detect=(yaml.safe_load(od.read_text()).get("detect") or {}).get("method"))
    return dict(scene=scene["id"], backend=config.backend_name(),
                empty={r: (sdir / f"empty_{r}.png").exists() for r in scene["regions"]},
                empty_check={r: library.empty_photo_problem(scene, r) or "ok" for r in scene["regions"]},
                table_touch=touch_summary([json.loads(x) for x in touch.read_text().splitlines()] if touch.exists() else []),
                objects=objs, session=str(session()), t=time.strftime("%Y-%m-%d %H:%M"))
