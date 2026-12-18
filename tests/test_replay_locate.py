"""存档定位帧的离线回放（scripts/replay_locate.py）和它要的定位参数接口。全是合成图，放在临时目录里；不碰硬件，也不需要项目二。"""

import hashlib
import importlib.util
import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from nexarm_rt import config, register

_spec = importlib.util.spec_from_file_location("replay_locate", config.REPO / "scripts" / "replay_locate.py")
rl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rl)

ROI = [[60, 40], [580, 40], [580, 320], [60, 320]]
IDENT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


@pytest.fixture(autouse=True)
def _fresh():
    for cache in (rl._EMPTY, rl._APP, rl._GIT):
        cache.clear()


def table(seed=0) -> np.ndarray:
    img = np.full((360, 640, 3), (150, 170, 190), np.uint8)
    cv2.randn(noise := np.zeros_like(img, np.int16), 0, 2)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def put(img, center, size=(60, 30), angle=0.0, color=(40, 60, 200)):
    out = img.copy()
    cv2.fillPoly(out, [cv2.boxPoints((center, size, angle)).astype(np.int32)], color)
    return out


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stamp(path: Path, t: float) -> None:
    os.utime(path, (t, t))


class Archive:
    """一份合成的存档：库（空桌面 + 一件登记过的红盒子）和 runs/ 里若干次 rtlocate。"""

    def __init__(self, root: Path) -> None:
        self.runs, self.lib = root / "runs", root / "lib"
        self.scene = self.lib / "scenes" / "desk_v1"
        self.scene.mkdir(parents=True)
        (self.lib / "objects" / "box").mkdir(parents=True)
        self.t0 = time.time() - 3600                        # 库文件都是一小时前的
        self.empty_img = table()
        self.empty = self.scene / "empty_start.png"
        cv2.imwrite(str(self.empty), self.empty_img)
        fps = [register.candidates(put(self.empty_img, c), self.empty_img)[0] for c in ((200, 150), (320, 200), (420, 250))]
        self.app = self.lib / "objects" / "box" / "appearance.npz"
        register.save_appearance(self.app, register.build_appearance(fps))
        for p in (self.empty, self.app):
            stamp(p, self.t0)

    def call(self, run: str, t: float, center=(300, 180), present=True, new_fields=False, raw=True, name=None, result=None, fake=False) -> dict:
        p2 = self.runs / run / "p2"
        (p2 / "agent_runs" / "img").mkdir(parents=True, exist_ok=True)
        (p2 / "calibration").mkdir(exist_ok=True)
        cache = p2 / "calibration" / "stand_camera.json"
        if not cache.exists():
            cache.write_text(json.dumps(dict(A=IDENT)))
            stamp(cache, self.t0)
        if fake:
            (p2 / "fake_pose.json").write_text("{}")
        frame = put(self.empty_img, center) if present else self.empty_img.copy()
        got = register.locate(frame, cv2.imread(str(self.empty)), dict(np.load(self.app)), np.array(ROI, float), region="start")
        res = dict(ok=True, found=got is not None, align_source="cache", camera_check={"status": "ok"})
        if got is not None:
            res.update(center_ref=[round(got["center"][0], 1), round(got["center"][1], 1)], angle_deg=round(got["angle"], 1), hist_score=got["hist_score"],
                       length=round(got["length"], 1), width=round(got["width"], 1), pose=got.get("pose"), pose_rivals=got.get("pose_rivals", []), split=False)
        if raw:
            path = p2 / "agent_runs" / "img" / (name or f"{datetime.fromtimestamp(t):%Y%m%d_%H%M%S}_locate_raw.jpg")
            cv2.imwrite(str(path), frame)
            res["raw"] = str(path)
        if new_fields:
            res.update(affine=IDENT, inputs=dict(empty_sha256=sha(self.empty), appearance_sha256=sha(self.app), rivals_sha256=[]),
                       locator=dict(version=register.VERSION, params=register.params()))
        row = dict(t=t, words=["rtlocate", str(self.app), str(self.empty), json.dumps(ROI), "start", "[]", "1", "", ""], returncode=0, result=result or res)
        with (p2 / "commands.jsonl").open("a") as f:
            f.write(json.dumps(dict(t=t - 1, words=["rtstate"], result={"ok": True})) + "\n" + json.dumps(row) + "\n")
        return res


@pytest.fixture
def arch(tmp_path):
    return Archive(tmp_path / "arch")


def by_run(frames):
    return {f["run"]: f for f in frames}


# ---- 定位参数 ----
def test_params_are_the_module_constants():
    p = register.params()
    assert set(p) == set(register.PARAM_NAMES)
    assert p["AREA"] == list(register.AREA) == [150, 12000] and p["DIFF_T"] == register.DIFF_T == 28 and p["MIN_HIST"] == 0.5
    assert p["THIN_MIN_HIST"] == register.THIN_MIN_HIST and p["AXIS_TOL_DEG"] == register.AXIS_TOL_DEG and p["ROI_PAD"] == 40
    json.dumps(p)                                           # 能直接写进 JSON


def test_an_override_changes_the_outcome_only_for_the_call_that_passes_it(arch):
    empty = arch.empty_img
    img, app = put(empty, (300, 180)), dict(np.load(arch.app))
    assert register.locate(img, empty, app) is not None
    assert register.locate(img, empty, app, params={"AREA": [5000, 12000]}) is None          # 1800 像素的盒子成了"噪声"
    assert register.AREA == (150, 12000) and register.locate(img, empty, app) is not None    # 出来以后还是原来的常数
    assert register.locate(img, empty, app, params={"MIN_HIST": 1.01}) is None and register.MIN_HIST == 0.5
    assert register.locate(img, empty, app, params={}) is not None
    for bad in ({"NOPE": 1}, {"AREA": 300}, {"DIFF_T": "28"}, {"AREA": [1, 2, 3]}):
        with pytest.raises(ValueError):
            register.locate(img, empty, app, params=bad)
    with pytest.raises(TypeError):                           # 中途出错也换回去
        register.locate(img, empty, None, params={"DIFF_T": 5})
    assert register.DIFF_T == 28


# ---- 清单和可信度 ----
def test_calls_are_paired_with_frames_and_classified_by_what_is_known_about_their_inputs(arch):
    now = time.time()
    arch.call("r_old", now - 100)                                         # 旧结果：没有哈希，输入文件都比它早
    arch.call("r_new", now - 90, new_fields=True)                         # 新结果：哈希都在
    arch.call("r_noraw", now - 80, raw=False)                             # 存原图之前的版本
    arch.call("r_err", now - 70, result=dict(ok=False, error="支架相机打不开"))
    arch.call("r_fake", now - 60, fake=True)
    arch.call("r_early", arch.t0 - 500)                                   # 比库文件还早：外观在那之后改过，空桌面也只有后来的
    fr = by_run(rl.manifest(arch.runs))
    assert "r_fake" not in fr and set(fr) == {"r_old", "r_new", "r_noraw", "r_err", "r_early"}          # 假硬件的运行跳过
    assert "r_fake" in by_run(rl.manifest(arch.runs, include_fake=True))
    old = fr["r_old"]
    assert old["klass"] == "B" and old["object"] == "box" and old["region"] == "start" and old["roi_ref"] == ROI and old["split"] is True
    assert old["id"] == f"r_old#{datetime.fromtimestamp(old['t']):%Y%m%d_%H%M%S}" and Path(old["raw"]).exists()
    assert old["inputs"]["affine"]["how"] == "run_cache" and old["inputs"]["empty"]["how"] == "unchanged" and old["inputs"]["appearance"]["how"] == "unchanged"
    assert fr["r_new"]["klass"] == "A" and fr["r_new"]["inputs"]["affine"]["how"] == "result" and fr["r_new"]["inputs"]["empty"]["how"] == "hash"
    assert fr["r_noraw"]["klass"] == "D" and "没有原图" in fr["r_noraw"]["reasons"][0] and fr["r_noraw"]["id"].startswith("r_noraw#L")
    assert fr["r_err"]["klass"] == "D" and "没有结果" in fr["r_err"]["reasons"][0]
    early = fr["r_early"]
    assert early["klass"] == "C" and early["inputs"]["empty"]["how"] == "current_only" and early["inputs"]["appearance"]["how"] == "changed"
    assert len(early["reasons"]) == 3                                     # 那次运行的标定文件也比它晚：三项都说出来


def test_a_frame_whose_file_was_overwritten_in_the_same_second_is_not_replayable(arch):
    now = time.time()
    arch.call("r", now - 50, center=(200, 150), name="x_locate_raw.jpg")
    arch.call("r", now - 49.5, center=(400, 250), name="x_locate_raw.jpg")
    a, b = rl.manifest(arch.runs)
    assert a["klass"] == "D" and "盖掉" in a["reasons"][0] and b["klass"] == "B" and a["id"] != b["id"]
    assert [t["frame"] for t in rl.todo([a, b], {}, {})] == [b["id"]]                  # 图已经不是它的那一次不让人标


def test_missing_affine_and_missing_files_are_said_per_frame(arch):
    now = time.time()
    arch.call("r_a", now - 50)
    (arch.runs / "r_a/p2/calibration/stand_camera.json").unlink()
    arch.call("r_b", now - 40)
    Path(by_run(rl.manifest(arch.runs))["r_b"]["raw"]).unlink()
    fr = by_run(rl.manifest(arch.runs))
    assert fr["r_a"]["klass"] == "D" and "对齐矩阵" in fr["r_a"]["reasons"][0]
    assert fr["r_b"]["klass"] == "D" and "原图文件没有了" in fr["r_b"]["reasons"][0]
    # 同一份命令记录里有 rtsnap 报过缓存对齐：用它
    with (arch.runs / "r_a/p2/commands.jsonl").open("a") as f:
        f.write(json.dumps(dict(t=now - 55, words=["rtsnap", "front", "x.png"], result=dict(ok=True, align_source="cache", affine=IDENT))) + "\n")
    fr = by_run(rl.manifest(arch.runs))
    assert fr["r_a"]["klass"] == "B" and fr["r_a"]["inputs"]["affine"]["how"] == "rtsnap"


def test_the_empty_photo_in_force_is_recovered_by_capture_time(arch):
    """重拍过空桌面：旧的那张按它自己的拍摄时刻改了名，现在这张的拍摄时刻在记录里。那次调用用的是不晚于它的最新一张。"""
    now = time.time()
    arch.call("r", now - 1000)                                            # 用的是原来那张
    old_shot = arch.t0
    backup = arch.scene / f"empty_start.{datetime.fromtimestamp(old_shot):%Y%m%d_%H%M%S}.png"
    arch.empty.rename(backup)
    cv2.imwrite(str(arch.empty), put(arch.empty_img, (150, 100), color=(90, 90, 90)))     # 新的一张：桌上多了个东西
    recorded = datetime.fromtimestamp(now - 500).isoformat(timespec="seconds")
    (arch.scene / "empty_start.json").write_text(json.dumps(dict(sha256=sha(arch.empty), recorded=recorded)))
    stamp(arch.empty, now - 500)
    arch.call("r2", now - 100)                                            # 这次的"当时结果"是对着新的那张算的（Archive.call 读现在的文件）
    fr = by_run(rl.manifest(arch.runs))
    e = fr["r"]["inputs"]["empty"]
    assert e["how"] == "as_of" and e["path"] == str(backup) and fr["r"]["klass"] == "B"
    assert rl.compare(fr["r"]["logged"], rl.replay(fr["r"]))["verdict"] == "same"
    assert fr["r2"]["inputs"]["empty"]["how"] == "unchanged" and fr["r2"]["inputs"]["empty"]["path"] == str(arch.empty)


def test_an_unrecorded_swap_of_the_empty_photo_is_flagged_not_guessed(arch):
    """记录说某一刻装着的是旧的那张，按文件排的时间线上却是后来重拍的：中间被人手动换回去过，哪一刻换的不知道。那一段不装作知道。"""
    now = time.time()
    t_a, t_b, t_rec = now - 3000, now - 2000, now - 1000
    a = arch.scene / f"empty_start.{datetime.fromtimestamp(t_a):%Y%m%d_%H%M%S}.png"
    b = arch.scene / f"empty_start.{datetime.fromtimestamp(t_b):%Y%m%d_%H%M%S}.png"
    cv2.imwrite(str(a), arch.empty_img)
    cv2.imwrite(str(b), put(arch.empty_img, (150, 100), color=(90, 90, 90)))
    # 现在装着的是 a 那张（原样拷回去的，文件时间还是 t_a），记录是后来补的
    stamp(arch.empty, t_a)
    (arch.scene / "empty_start.json").write_text(json.dumps(dict(sha256=sha(arch.empty), recorded=datetime.fromtimestamp(t_rec).isoformat(), captured=datetime.fromtimestamp(t_a).isoformat())))
    arch.t0 = t_a - 10
    stamp(arch.app, arch.t0)
    arch.call("r_before_b", t_b - 100)
    arch.call("r_window", t_b + 500)                                      # b 之后、记录之前：换回去是在这之前还是之后？
    arch.call("r_after", t_rec + 100)
    for p in (arch.runs).rglob("stand_camera.json"):
        stamp(p, arch.t0)
    fr = by_run(rl.manifest(arch.runs))
    assert fr["r_before_b"]["klass"] == "B" and fr["r_before_b"]["inputs"]["empty"]["how"] in ("unchanged", "as_of")
    assert fr["r_window"]["klass"] == "C" and fr["r_window"]["inputs"]["empty"]["how"] == "uncertain" and "换" in fr["r_window"]["reasons"][0]
    assert fr["r_after"]["klass"] == "B" and fr["r_after"]["inputs"]["empty"]["sha256"] == sha(arch.empty)


def test_an_empty_photo_copied_in_later_makes_earlier_calls_uncertain(arch):
    """库目录是拷出来的：现在这张的文件时间比记录里的拍摄时刻晚得多，它进来之前这个路径上是哪一张没有记录。"""
    now = time.time()
    old = arch.scene / f"empty_start.{datetime.fromtimestamp(now - 9000):%Y%m%d_%H%M%S}.png"
    cv2.imwrite(str(old), put(arch.empty_img, (500, 300), color=(90, 90, 90)))
    (arch.scene / "empty_start.json").write_text(json.dumps(dict(sha256=sha(arch.empty), recorded=datetime.fromtimestamp(now - 2000).isoformat())))
    stamp(arch.empty, now - 1000)                                         # 拍摄 now-2000，拷进来 now-1000
    arch.call("r_before", now - 3000)
    arch.call("r_after", now - 500)
    fr = by_run(rl.manifest(arch.runs))
    assert fr["r_before"]["inputs"]["empty"]["how"] == "uncertain" and fr["r_before"]["klass"] == "C" and "拷进来" in fr["r_before"]["reasons"][0]
    assert fr["r_after"]["inputs"]["empty"]["how"] == "unchanged"


def test_a_logged_hash_that_no_file_matches_is_reported_as_changed(arch):
    now = time.time()
    arch.call("r", now - 100, new_fields=True)
    cv2.imwrite(str(arch.empty), put(arch.empty_img, (150, 100), color=(90, 90, 90)))
    (fr,) = rl.manifest(arch.runs)
    assert fr["klass"] == "C" and fr["inputs"]["empty"]["how"] == "changed" and fr["inputs"]["appearance"]["how"] == "hash"


# ---- 复现、变体 ----
def test_compare_says_how_two_results_differ():
    a = dict(found=True, center_ref=[100.0, 100.0], pose="upright")
    assert rl.compare(a, dict(found=True, center_ref=[101.0, 100.5], pose="upright"))["verdict"] == "same"
    assert rl.compare(a, dict(found=True, center_ref=[110.0, 100.0], pose="upright")) == dict(verdict="center_moved", center_dist=10.0, pose=["upright", "upright"])
    assert rl.compare(a, dict(found=True, center_ref=[100.0, 100.0], pose="lying"))["verdict"] == "pose_differs"
    assert rl.compare(a, dict(found=False))["verdict"] == "lost" and rl.compare(dict(found=False), a)["verdict"] == "gained"
    assert rl.compare(dict(found=False), dict(found=False))["verdict"] == "same"
    assert rl.compare(a, dict(error="读不出来"))["verdict"] == "error"


def test_reproduction_is_reported_and_nothing_is_written_without_out(arch, tmp_path, capsys):
    now = time.time()
    arch.call("r_1", now - 100)
    arch.call("r_2", now - 90, center=(420, 240))
    arch.call("r_3", now - 80, present=False)
    wrong = arch.call("r_4", now - 70, center=(200, 150))                # 当时记的中心和现在算的差得远（比如库变了）
    rows = (arch.runs / "r_4/p2/commands.jsonl").read_text().splitlines()
    last = json.loads(rows[-1])
    last["result"]["center_ref"] = [wrong["center_ref"][0] + 30, wrong["center_ref"][1]]
    (arch.runs / "r_4/p2/commands.jsonl").write_text("\n".join([*rows[:-1], json.dumps(last)]) + "\n")
    before = sorted((str(p), p.stat().st_mtime_ns) for p in tmp_path.rglob("*"))
    out = rl.main(["--runs", str(arch.runs), "--labels", str(tmp_path / "none.jsonl"), "--records", str(tmp_path / "none2.jsonl")])
    assert sorted((str(p), p.stat().st_mtime_ns) for p in tmp_path.rglob("*")) == before          # 不给 --out：什么都没写
    (row,) = out["reproduction"]["overall"]
    assert row["n"] == 4 and row["same"] == 3 and row["center_moved"] == 1
    assert out["counts"] == dict(calls=4, by_class={"B": 4}, not_replayable={})
    assert {r["group"]: r["n"] for r in out["reproduction"]["by_object"]} == {"box": 4}
    assert [r["group"] for r in out["reproduction"]["by_empty"]] == [rl.EMPTY_HOW["unchanged"]]
    text = capsys.readouterr().out
    assert "不是准确率" in text and "3/4" in text and "准确率现在说不了" in text
    dest = tmp_path / "out" / "replay.json"
    rl.main(["--runs", str(arch.runs), "--labels", str(tmp_path / "none.jsonl"), "--records", str(tmp_path / "none2.jsonl"), "--out", str(dest)])
    saved = json.loads(dest.read_text())
    assert len(saved["frames"]) == 4 and "不是准确率" in saved["note"] and saved["locator"]["params"]["AREA"] == [150, 12000]


def test_a_variant_is_compared_with_the_baseline_and_changed_frames_are_listed(arch, tmp_path):
    now = time.time()
    arch.call("r_1", now - 100)
    arch.call("r_2", now - 90, present=False)
    common = ["--runs", str(arch.runs), "--labels", str(tmp_path / "none.jsonl"), "--records", str(tmp_path / "none2.jsonl")]
    out = rl.main([*common, "--param", "AREA=[5000,12000]"])
    assert out["variant"]["params"] == {"AREA": [5000, 12000]}
    (ch,) = out["variant"]["changed"]
    assert ch["frame"].startswith("r_1#") and ch["verdict"] == "lost" and ch["baseline_found"] and not ch["variant_found"]
    assert out["variant"]["vs_baseline"][0]["same"] == 1 and out["reproduction"]["overall"][0]["same"] == 2        # 基线没被变体带歪
    assert register.AREA == (150, 12000)
    # 换外观：一份尺寸对不上的外观，同样只影响变体
    alt = tmp_path / "alt.npz"
    app = dict(np.load(arch.app))
    np.savez(alt, **dict(app, length=np.asarray([1.0, 2.0]), lengths=np.asarray(app["lengths"]) * 0.01))
    out = rl.main([*common, "--appearance", f"box={alt}"])
    assert [c["verdict"] for c in out["variant"]["changed"]] == ["lost"] and out["reproduction"]["overall"][0]["same"] == 2
    for bad in (["--param", "NOPE=1"], ["--param", "ROI_PAD=10"], ["--param", "AREA=x"], ["--appearance", "box=/nonexistent.npz"]):
        with pytest.raises(SystemExit):
            rl.main([*common, *bad])


# ---- 真值和待标清单 ----
def test_labels_score_logged_current_and_variant_and_todo_lists_the_rest(arch, tmp_path, capsys):
    now = time.time()
    arch.call("r_hit", now - 100, center=(300, 180))
    arch.call("r_off", now - 90, center=(420, 240))
    arch.call("r_none", now - 80, present=False)
    arch.call("r_unl", now - 70, center=(250, 200))                       # 没标的
    arch.call("r_unl2", now - 60, present=False)
    fid = {f["run"]: f["id"] for f in rl.manifest(arch.runs)}
    lab = tmp_path / "labels.jsonl"
    who = dict(by="测试", at="2026-12-18")
    lab.write_text("\n".join([
        "# 注释行不读",
        json.dumps(dict(frame=fid["r_hit"], object="box", present=True, center_px=[301, 181], **who)),
        json.dumps(dict(frame=fid["r_off"], object="box", present=True, center_px=[200, 100], **who)),        # 真值在别处：当时找到的是错的
        json.dumps(dict(frame=fid["r_none"], object="box", present=False, center_px=None, **who)),
        json.dumps(dict(frame=fid["r_unl"], object="cup", present=True, center_px="unknown", **who)),         # 物体写错
        json.dumps(dict(frame="r_nope#1", object="box", present=False, center_px=None, **who)),               # 清单里没有
        json.dumps(dict(frame=fid["r_hit"], object="box", present=False, center_px=None, **who)),             # 重复
        json.dumps(dict(frame=fid["r_unl2"], object="box", present=False, center_px=None)),                   # 没写谁标的
        "not json",
    ]) + "\n")
    rec = tmp_path / "grasps.jsonl"
    rec.write_text(json.dumps(dict(run="r_unl", object="box", call="c_0003", outcome="pick_failed", pick=dict(status="failed", reason="empty_grasp"))) + "\n"
                   + json.dumps(dict(run="r_hit", object="box", call="c_0003", outcome="verified", pick=dict(status="succeeded"))) + "\n")
    out = rl.main(["--runs", str(arch.runs), "--labels", str(lab), "--records", str(rec), "--todo", "--param", "AREA=[5000,12000]"])
    assert out["labels"]["n"] == 3 and len(out["labels"]["bad_lines"]) == 5
    s = out["labels"]["scores"]
    assert s["logged"] == s["current"] == dict(n=3, hit=1, wrong_place=1, true_negative=1, decided=3, accuracy=0.667)
    assert s["variant"] == dict(n=3, miss=2, true_negative=1, decided=3, accuracy=0.333)                      # 变体什么都找不到
    frames = {f["run"]: f for f in out["frames"]}
    assert frames["r_off"]["truth"] == dict(logged="wrong_place", current="wrong_place", variant="miss")
    assert "label" not in frames["r_unl"] and frames["r_unl"]["weak_hints"][0]["outcome"] == "pick_failed"    # 弱标注只是提示，没变成真值
    assert "weak_hints" in frames["r_hit"] and frames["r_hit"]["label"]["by"] == "测试"
    todo = out["todo"]
    assert [t["frame"] for t in todo] == [fid["r_unl"], fid["r_unl2"]]                                        # 标过的不在里面；有分歧又连着失败的排前面
    assert todo[0]["priority"] > todo[1]["priority"] and any("变体和基线不一样" in w for w in todo[0]["why"]) and any("pick_failed" in w for w in todo[0]["why"])
    assert todo[1]["why"] == ["当时没找到"]
    text = capsys.readouterr().out
    assert "还没标真值的 2 帧" in text and "写错没用" in text
    # "unknown" 的中心：只算找没找到
    lab.write_text(json.dumps(dict(frame=fid["r_hit"], object="box", present=True, center_px="unknown", **who)) + "\n")
    out = rl.main(["--runs", str(arch.runs), "--labels", str(lab), "--records", str(rec)])
    assert out["labels"]["scores"]["current"] == dict(n=1, found_unverified=1, decided=0, accuracy=None)


def test_the_committed_label_file_holds_no_labels():
    """仓库里的标注文件只有格式说明：真值只能是人看过原图写的。"""
    labels, bad = rl.load_labels(rl.LABELS, [])
    assert rl.LABELS.exists() and labels == {} and bad == []
