"""项目二适配器，假模式：串口和相机都是假的，跑的是项目二真实的命令代码和它存档的照片。

测两件事：命令通路对不对；项目二的目录是不是一个字节都没被写。测不了的：抓取在真机上成不成。
机器上没有项目二或它的解释器时整个文件跳过。
"""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from nexarm_rt import config
from nexarm_rt.backends.p2 import LAUNCHER
from nexarm_rt.runlog import RunLog

M = config.machine()["p2"]
ROOT, PY = Path(M["root"]).expanduser(), Path(M["python"]).expanduser()
FRONT = ROOT / "outputs/agent_teach/img/p01_20261125_234605.jpg"          # 项目二手教点 1 的原始照片，药盒在起点区正中
WRIST = ROOT / "outputs/agent_teach/img/pad05_20261203_015624_wrist.jpg"
pytestmark = pytest.mark.skipif(not (ROOT.exists() and PY.exists() and FRONT.exists() and WRIST.exists()),
                                reason="这台机器上没有项目二、它的解释器或存档照片")


def tree(root: Path) -> dict[str, tuple]:
    """除 .git 外每个文件的（大小、修改时间）；agent/ 下再加内容哈希。"""
    out = {}
    for p in root.rglob("*"):
        rel = p.relative_to(root).as_posix()
        if rel.startswith(".git/") or not p.is_file():
            continue
        st = p.stat()
        h = hashlib.sha256(p.read_bytes()).hexdigest() if rel.startswith("agent/") and st.st_size < 5_000_000 else None
        out[rel] = (st.st_size, st.st_mtime_ns, h)
    return out


def launch(out: Path, *words, fake=True, flipped="null", env=None, flags=()):
    argv = [str(PY), str(LAUNCHER), "--p2-root", str(ROOT), "--out", str(out), "--shoulder-flipped", flipped, *flags]
    argv += ["--fake"] if fake else []
    done = subprocess.run([*argv, "--", *words], capture_output=True, text=True, timeout=120,
                          env={k: v for k, v in {**os.environ, **(env or {})}.items() if k != "RT_ALLOW_HARDWARE"})
    return done.returncode, json.loads(done.stdout.strip().splitlines()[-1])


def test_write_guard_blocks_every_way_of_writing(tmp_path):
    code, res = launch(tmp_path / "out", "rtguardprobe")
    assert res["ok"] and all(res["blocked"].values()) and res["readable"]
    assert not (ROOT / "outputs" / "rt_guard_probe.tmp").exists() and not (ROOT / "rt_guard_probe_dir").exists()


def test_real_mode_refused_without_confirmation_and_switch(tmp_path):
    """这两条拒绝都发生在导入项目二代码之前，所以这个测试本身碰不到硬件。环境变量在 launch() 里被强制去掉。"""
    code, res = launch(tmp_path / "out", "state", fake=False, flipped="null")
    assert code == 3 and "follower_shoulder_flipped" in res["error"]
    code, res = launch(tmp_path / "out", "state", fake=False, flipped="true")
    assert code == 3 and "RT_ALLOW_HARDWARE" in res["error"]
    code, res = launch(ROOT / "outputs" / "x", "state")
    assert code == 3 and "--out" in res["error"]
    code, res = launch(tmp_path / "out", "rtsnap", "front", str(tmp_path / "a.png"), fake=False, flipped="null")
    assert code == 3 and "RT_ALLOW_HARDWARE" in res["error"]         # 只拍照不需要肩关节那一项，但硬件开关照样要


PAD_PHOTO = ROOT / "outputs/agent_teach/img/pad01_20261203_014852.jpg"     # 项目二放置垫手教点 1：药盒在目标位置（12-03，起始姿势拍的）
PAD_EMPTY = ROOT / "agent/calibration/pad_empty.png"                            # 项目二同一时期的空垫照片（同一个姿态）


def _pad_empty(sandbox, photo):
    """沙盒库里放一张放置垫的空桌面照片并记下来（库拷贝不带照片）。"""
    import cv2

    from nexarm_rt import library, register

    cv2.imwrite(str(sandbox / "lib/scenes/desk_v1/empty_pad.png"), register.small(cv2.imread(str(photo))))
    library.record_empty_photo(library.scene("desk_v1"), "pad", None, by="test")


@pytest.mark.skipif(not (PAD_PHOTO.exists() and PAD_EMPTY.exists()), reason="没有项目二放置垫的存档照片")
def test_medbox_on_the_pad_is_checked_at_park_with_the_scene_library_photo(sandbox, monkeypatch, tmp_path):
    """2026-12-12 起放置垫在 park 拍：项目二的 look --pad 只认起始姿势、用它自己的空垫照片，药盒改走 rtlookpad——
    同一套找药盒的代码，空垫照片用场景库的那张，只拍照、不开串口。空垫照片和记录对不上就停下（不发命令）；场景库要是还在起始姿势拍，照旧走 look --pad。"""
    from nexarm_rt import library
    from nexarm_rt.backends.p2 import P2Backend

    def sent(be):
        f = be.out / "commands.jsonl"
        return [json.loads(line)["words"] for line in f.read_text().splitlines()] if f.exists() else []

    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(PAD_PHOTO))
    sc = library.scene("desk_v1")
    assert sc["regions"]["pad"]["view_pose"] == "park" and sc["slots"]["pad_1"]["p2"]["carry"] == ["--to", "pad"]
    be = P2Backend(tmp_path / "a", sc, fake=True)
    ob = be.observe("pad", ["medbox_a"])
    assert not ob.ok and ob.error == "empty_photo_stale" and sent(be) == []          # 沙盒里还没有空垫照片：不发命令
    _pad_empty(sandbox, PAD_EMPTY)
    ob = be.observe("pad", ["medbox_a"])
    det = ob.detections[0]
    assert ob.ok and abs(det.pose_px["x"] - 401.7) < 3 and abs(det.pose_px["y"] - 99.7) < 3, ob   # 手教记录里药盒中心 (401.7, 99.7)
    assert [w[0] for w in sent(be)] == ["rtlookpad"] and sent(be)[0][1] == str(sandbox / "lib/scenes/desk_v1/empty_pad.png")
    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(PAD_EMPTY))                          # 垫子空着：没找到
    ob = be.observe("pad", ["medbox_a"])
    assert ob.ok and not ob.detections
    old = {**sc, "regions": {**sc["regions"], "pad": {**sc["regions"]["pad"], "view_pose": "start"}}}
    be2 = P2Backend(tmp_path / "b", old, fake=True)
    be2.observe("pad", ["medbox_a"])
    assert sent(be2)[0][:2] == ["look", "--pad"]                                     # 还在起始姿势拍：项目二原来的命令
    # 只拍照：真机模式下不要肩关节那一项确认（和 rtsnap 一样），硬件开关照样要
    code, res = launch(tmp_path / "out", "rtlookpad", str(PAD_EMPTY), fake=False, flipped="null")
    assert code == 3 and "RT_ALLOW_HARDWARE" in res["error"]


def test_recipe_through_p2_commands_leaves_p2_untouched(rt, monkeypatch, sandbox):
    monkeypatch.setenv("RT_BACKEND", "p2fake")
    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(FRONT))
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(WRIST))
    _pad_empty(sandbox, FRONT)                      # 空垫照片就是假相机那一张：验证时垫子上"没有变化"
    before = tree(ROOT)
    rt("run", "start", "--recipe", "medbox_to_pad", "--instruction", "把药盒放到垫子上")
    outs = [rt("run", "next") for _ in range(6)]
    after = tree(ROOT)

    # 命令通路：五步都成，发给项目二的命令顺序和它自己的规程一致
    assert [o["result"]["status"] for o in outs[:5]] == ["succeeded"] * 5
    run_dir = RunLog.current().dir
    words = [json.loads(line)["words"] for line in (run_dir / "p2" / "commands.jsonl").read_text().splitlines()]
    sent = [" ".join(w).replace(" --quiet", "") for w in words if w[0] != "rtstate"]
    assert sent[:2] == ["look", "hover"] and sent[2] == "wrist" and sent[3].startswith("align --strict ")   # 假臂一开始就停在 park：不再发 park
    # 放完停在 park，垫子也在 park 拍（2026-12-12 起）：不去起始姿势；药盒在垫子上用 rtlookpad 找，空垫照片是场景库的
    assert sent[-3:-1] == ["pick", "carry --to pad"] and sent[-1] == f"rtlookpad {sandbox / 'lib/scenes/desk_v1/empty_pad.png'}", sent
    # 验证器自己拍了一张（假相机还是那张起点区的照片，垫子上当然没有药盒）：判失败，按配方重来
    assert outs[5]["verify"]["verdict"] == "fail" and outs[5]["verify"]["reason"] == "object_missing"
    assert outs[5]["event"] == "restart" and outs[5]["attempt"] == 2
    # 输出都落在本次运行的目录里
    assert (run_dir / "p2" / "agent_runs" / "log.jsonl").exists() and list((run_dir / "p2" / "agent_runs" / "img").glob("*.jpg"))

    # 项目二的目录：代码、标定、文档一个字节不变，也没有多出文件
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    assert [k for k in changed if not k.startswith("outputs/")] == []
    # outputs/ 下如果有变化，只可能是本人同时在跑项目二自己的实验；确认不是我们写的
    for k in changed:
        p = ROOT / k
        if p.exists() and p.suffix in (".jsonl", ".json"):
            assert str(run_dir) not in p.read_text(errors="ignore"), k
    assert not any("rt_" in Path(k).name for k in changed)


# ---- 新物体的通路：登记的外观找物体、不对正直接下降、按力道合爪 ----
TEACH = [ROOT / "outputs/agent_teach/img" / n for n in (
    "p01_20261125_234605.jpg", "p02_20261125_235002.jpg")]


@pytest.fixture
def testbox(sandbox, monkeypatch):
    """把药盒当成一个"新物体"登记进沙盒里的库：3 张存档照片学外观，空桌面取 20 张照片的中位数。"""
    import cv2
    import yaml

    from nexarm_rt import library, register

    pts = [json.loads(line) for line in (ROOT / "agent/calibration/teach_points.jsonl").read_text().splitlines()]
    pts = [p for p in pts if p["time"].startswith(("20261125", "20261126")) and p["point"] != 17]
    imgs = [register.small(cv2.imread(str(ROOT / "outputs/agent_teach" / p["image"]))) for p in pts]
    empty = register.background(imgs)
    lib = sandbox / "lib"
    for region in ("start", "pad"):
        cv2.imwrite(str(lib / "scenes/desk_v1" / f"empty_{region}.png"), empty)
        library.record_empty_photo(library.scene("desk_v1"), region, None, by="test")
    fps = [min(register.candidates(imgs[k], empty), key=lambda c: abs(c["center"][0] - pts[k]["box"]["center_ref"][0])) for k in (0, 2, 13)]
    (lib / "objects/testbox").mkdir()
    register.save_appearance(lib / "objects/testbox/appearance.npz", register.build_appearance(fps))
    (lib / "objects/testbox/object.yaml").write_text(yaml.safe_dump(dict(
        schema_version=1, id="testbox", names=["测试盒"], detect={"method": "register_diff"},
        align={"mode": "none"}, grip={"mode": "force"})))
    r = yaml.safe_load((lib / "recipes/medbox_to_pad.yaml").read_text())
    r["id"] = "testbox_to_pad"
    r["steps"][1]["object"] = r["goal"]["object"] = "testbox"
    (lib / "recipes/testbox_to_pad.yaml").write_text(yaml.safe_dump(r, allow_unicode=True))
    monkeypatch.setenv("RT_BACKEND", "p2fake")
    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(ROOT / "outputs/agent_teach" / pts[4]["image"]))     # 手教点 5，没参加登记
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(WRIST))
    return pts[4]


def _vertical_along(sandbox, seen):
    """平放的药盒硬说是"立着"时，它在画面里的"竖直方向"只能是它自己的长轴：把沙盒场景库里竖直线的消失点（2026-12-12 加）放在这条轴上。
    不然按真相机拟合的那一点，它在这个位置会被认成躺着。用它的测试测的是立着的抓法，不是认姿态（认姿态见 test_axis_rule_*）。"""
    import yaml

    u = np.array([np.cos(np.radians(seen["angle"])), np.sin(np.radians(seen["angle"]))])
    u = u if u[1] > 0 else -u
    sc = sandbox / "lib/scenes/desk_v1/scene.yaml"
    s = yaml.safe_load(sc.read_text())
    s.setdefault("cameras", {}).setdefault("stand", {})["vertical_vp_px"] = (np.asarray(seen["center"], float) + 400 * u).round(1).tolist()
    sc.write_text(yaml.safe_dump(s, allow_unicode=True, sort_keys=False))


def p2_words(run_dir):
    rows = [json.loads(line) for line in (run_dir / "p2" / "commands.jsonl").read_text().splitlines()]
    return rows, [r["words"][0] for r in rows if r["words"][0] != "rtstate"]


def test_new_object_located_by_registered_appearance_and_gripped_by_force(rt, monkeypatch, testbox):
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1800")          # 假夹爪合到 1800 被"物体"顶住
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(5)]
    assert [o["result"]["status"] for o in outs] == ["succeeded"] * 5, outs
    run_dir = RunLog.current().dir
    rows, sent = p2_words(run_dir)
    assert sent == ["rtlocate", "hover", "pick", "carry"]                         # 没有 wrist / align：直接下降（已经在 park，不再发 park）
    from nexarm_rt import library

    words = next(r["words"] for r in rows if r["words"][0] == "rtlocate")
    # 场景库里支架相机竖直线的消失点交给启动器，认"立着"按位置算（2026-12-12）；启动器真的用它跑完了这一条
    assert words[6] == "1" and json.loads(words[7]) == library.scene("desk_v1")["cameras"]["stand"]["vertical_vp_px"], words
    loc = next(r["result"] for r in rows if r["words"][0] == "rtlocate")
    ref = testbox["box"]["center_ref"]
    assert loc["found"] and loc["reachable"] and abs(loc["center_ref"][0] - ref[0]) < 25 and abs(loc["center_ref"][1] - ref[1]) < 25
    pick = next(r["result"] for r in rows if r["words"][0] == "pick")
    assert pick["holding"] is True and pick["gripper"] == 1800 and 0 < pick["command"] - 1800 <= 40   # 顶住后只多压一点
    evs = RunLog.current().read_events()
    env = next(e["payload"] for e in evs if e["kind"] == "skill_result" and e["payload"]["skill"] == "pick")
    assert env["claims"]["object_in_gripper"] is True and env["detail"]["judged"] is True


def test_new_object_empty_grasp_is_detected_in_force_mode(rt, monkeypatch, testbox):
    """假夹爪一路合到底（两指之间没有东西）：按力道夹的模式下读数能分出夹空，配方重来。"""
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(3)]
    assert outs[2]["result"]["status"] == "failed" and outs[2]["result"]["reason"] == "empty_grasp"
    assert outs[2]["event"] == "restart"


@pytest.mark.parametrize("stop, held", [(1500, True), (2050, True), (2090, False)])
def test_force_grip_zones(rt, monkeypatch, testbox, stop, held):
    """按力道合爪时项目二现有的判断：读数停在 2080 以下算夹住（1500 是顶住后停；2050 没到"顶住"的门槛但也算），
    2080 以上算夹空。2080–2096 这一小段（夹的是很薄的边）读数分不出来，现在一律当夹空。"""
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", str(stop))
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(3)][2]["result"]
    assert (out["status"] == "succeeded") is held and (out["reason"] == "empty_grasp") is (not held)


@pytest.mark.parametrize("stop, held", [(1800, True), (None, False)])
def test_grip_closes_to_the_demo_command_and_judges_by_lead(rt, monkeypatch, testbox, sandbox, stop, held):
    """合爪上限来自示范（grip.judge = lead）：项目二合到这个指令就停、自己不判断；适配器看读数落后指令多少。
    真机 2026-12-06：杯子按"顶住就停"只合到 1658（示范是 1818），被判成空夹后松开，所以改成合到示范的指令。"""
    import yaml

    p = next(sandbox.rglob("objects/testbox/object.yaml"))
    od = yaml.safe_load(p.read_text())
    od["grip"] = dict(mode="width", cap=1840, judge="lead", source="demo")
    p.write_text(yaml.safe_dump(od, allow_unicode=True, sort_keys=False))
    if stop:
        monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", str(stop))
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(3)][2]
    rows, sent = p2_words(RunLog.current().dir)
    pick = next(r for r in rows if r["words"][0] == "pick")
    assert pick["result"]["command"] == 1840 and pick["result"]["holding"] is None
    if held:
        assert out["result"]["status"] == "succeeded" and pick["result"]["gripper"] == 1800
        evs = RunLog.current().read_events()
        env = next(e["payload"] for e in evs if e["kind"] == "skill_result" and e["payload"]["skill"] == "pick")
        assert env["claims"]["object_in_gripper"] is True and env["detail"]["judged"] is True
    else:
        assert out["result"]["reason"] == "empty_grasp" and sent[-3:] == ["pick", "grip", "park"]      # 先张开再让出画面


def _relabel_testbox(sandbox, poses, variants):
    """把沙盒里测试盒的外观记录标上姿态（3 张登记照片各一个名字），并在物体库里给其中一些姿态写抓法。"""
    import numpy as np
    import yaml

    od = next(sandbox.rglob("objects/testbox/object.yaml"))
    app = dict(np.load(od.with_name("appearance.npz")))
    app["poses"], app["elong"] = np.array(poses), app.get("elong", np.zeros(len(poses)))
    np.savez(od.with_name("appearance.npz"), **app)
    y = yaml.safe_load(od.read_text())
    y["poses"] = variants
    od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))


def test_pose_read_from_registered_photos_selects_that_poses_grasp(rt, monkeypatch, testbox, sandbox):
    """登记照片标了姿态：定位时报出最像哪个姿态，适配器用物体库里那个姿态的抓法（这里是抓取高度）。"""
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1800")
    _relabel_testbox(sandbox, ["flat", "flat", "flat"], {"flat": {"grasp": {"k_up": 0.2}, "place": {"k_up": 0.3}}})
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(3)]
    assert outs[2]["result"]["status"] == "succeeded", outs
    run_dir = RunLog.current().dir
    rows, _ = p2_words(run_dir)
    assert next(r["result"] for r in rows if r["words"][0] == "rtlocate")["pose"] == "flat"
    ad = json.loads((run_dir / "p2" / "adapter.json").read_text())
    assert ad["pose"] == "flat" and ad["grasp_k"] == 0.2 and ad["place_k"] == 0.3 and ad["pose_supported"] is True


def test_pose_without_a_grasp_is_refused_before_moving(rt, monkeypatch, testbox, sandbox):
    """认出的姿态在物体库里没有抓法：pick 拒绝，一条运动命令都不发（不拿别的姿态的抓法去试）。"""
    _relabel_testbox(sandbox, ["tipped", "tipped", "tipped"], {"flat": {"grasp": {"k_up": 0.2}}})
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(3)]
    assert outs[2]["result"]["status"] == "refused" and outs[2]["result"]["reason"] == "pose_unsupported", outs[2]
    assert p2_words(RunLog.current().dir)[1] == ["rtlocate"]


def test_pose_of_reports_rivals_it_cannot_tell_apart():
    from nexarm_rt import register

    app = dict(poses=["upright", "lying", "inverted", ""], elong=[0.34, 0.10, 0.11, 0.2])
    assert register.pose_of(dict(length=40, width=29), app) == dict(pose="upright", pose_photo=1, pose_rivals=[])
    got = register.pose_of(dict(length=31, width=28), app)
    assert got["pose"] == "lying" and got["pose_rivals"] == ["inverted"]
    assert register.pose_of(dict(length=31, width=28), dict(poses=["", ""], elong=[0.1, 0.2]))["pose"] is None


def test_grip_that_stalls_far_before_the_demo_command_is_opened_and_reported(rt, monkeypatch, testbox, sandbox):
    """合到示范指令的路上早早就顶死（落后超过 80）：夹的不是示范的部位，张开、回停放位，不带着大力搬。"""
    import yaml

    p = next(sandbox.rglob("objects/testbox/object.yaml"))
    od = yaml.safe_load(p.read_text())
    od["grip"] = dict(mode="width", cap=1840, judge="lead", source="demo")
    p.write_text(yaml.safe_dump(od, allow_unicode=True, sort_keys=False))
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1600")
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(3)][2]
    assert out["result"]["reason"] == "grip_stalled_early" and p2_words(RunLog.current().dir)[1][-3:] == ["pick", "grip", "park"]


def test_guarded_grasp_descends_until_contact_then_closes(rt, monkeypatch, testbox, sandbox):
    """姿态的抓法是"往下探到碰到再合爪"：没有桌面（假模式默认）走到上限报 no_contact、不合爪；有桌面就停在碰到的地方上面一点合爪。"""
    import yaml

    p = next(sandbox.rglob("objects/testbox/object.yaml"))
    od = yaml.safe_load(p.read_text())
    od.update(grip=dict(mode="width", cap=1840, judge="lead"), grasp=dict(mode="guarded", start_k=0.3), place=dict(k_up=0.0))
    p.write_text(yaml.safe_dump(od, allow_unicode=True, sort_keys=False))
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1800")
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(3)][2]
    rows, sent = p2_words(RunLog.current().dir)
    assert out["result"]["reason"] == "no_contact" and sent[-4:] == ["hover", "descend", "rtguard", "park"]
    start = next(r["result"]["joints"] for r in rows if r["words"][0] == "descend")
    monkeypatch.setenv("RT_P2_FAKE_SHOULDER_FLOOR", f"{start[1] - 40}@{start[0]}")   # 桌面在开始高度下面约 0.4 个 UP，只在这个物体底下
    assert rt("run", "next")["phase"] == "needs_decision"              # 没碰到不是能自动重来的失败：交给任务层决定
    rt("run", "stop")
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(3)][2]
    rows, sent = p2_words(RunLog.current().dir)
    assert out["result"]["status"] == "succeeded" and sent[-4:] == ["hover", "descend", "rtguard", "rtgrip"], (out, sent)
    g = [r["result"] for r in rows if r["words"][0] == "rtguard"][-1]
    assert g["contact"] and abs(g["k"] - 0.4) < 0.05 and g["at"] == "contact" and g["joints"][1] > start[1] - 40
    evs = RunLog.current().read_events()
    env = [e["payload"] for e in evs if e["kind"] == "skill_result" and e["payload"]["skill"] == "pick"][-1]
    assert env["claims"]["object_in_gripper"] is True and env["detail"]["guard"]["k_hold"] == pytest.approx(g["k"] - 0.12)
    grip = [r["result"] for r in rows if r["words"][0] == "rtgrip"][-1]
    assert grip["holding"] and grip["gripper"] == 1800 and grip["command"] == 1830           # 顶住后只多压 30

    monkeypatch.delenv("RT_P2_FAKE_GRIP_STOP")                 # 两指之间没有东西：合到底，报夹空，张开，回停放位
    rt("run", "stop")
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(3)][2]
    assert out["result"]["reason"] == "empty_grasp" and p2_words(RunLog.current().dir)[1][-3:] == ["rtgrip", "grip", "park"]


def test_limited_grip_closes_by_force_at_the_demonstrated_height(rt, monkeypatch, testbox, sandbox):
    """软物体的抓法：高度照示范（不往下探），合爪用限力合爪——顶在哪儿就停在哪儿，不合到示范的指令；搬运时项目二照常看夹爪读数。"""
    import yaml

    p = next(sandbox.rglob("objects/testbox/object.yaml"))
    od = yaml.safe_load(p.read_text())
    od.update(grip=dict(mode="limited"), grasp=dict(k_up=0.2, hold_reading=2073), place=dict(k_up=0.3))
    p.write_text(yaml.safe_dump(od, allow_unicode=True, sort_keys=False))
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "2000")          # 比示范（2073）早顶住：夹到了厚一点的地方
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(5)]
    assert [o["result"]["status"] for o in outs] == ["succeeded"] * 5, outs
    rows, sent = p2_words(RunLog.current().dir)
    assert sent == ["rtlocate", "hover", "descend", "rtgrip", "carry"]
    grip = next(r["result"] for r in rows if r["words"][0] == "rtgrip")
    assert grip["holding"] and grip["gripper"] == 2000 and grip["command"] == 2030           # 顶住后只多压 30，不是合到 2100
    flags = next(r for r in rows if r["words"][0] == "descend")
    ad = json.loads((RunLog.current().dir / "p2" / "adapter.json").read_text())
    assert ad["grip_cap"] == "none" and ad["grasp_mode"] == "fixed" and ad["grasp_k"] == 0.2 and ad["grip_close"] == "limited", (ad, flags)

    monkeypatch.delenv("RT_P2_FAKE_GRIP_STOP")                 # 什么都没夹到：合到底，报夹空，张开
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(3)][2]
    assert out["result"]["reason"] == "empty_grasp" and p2_words(RunLog.current().dir)[1][-3:] == ["rtgrip", "grip", "park"]


def test_ambiguous_pose_prefers_the_guarded_grasp(rt, monkeypatch, testbox, sandbox):
    """认出的姿态用固定高度，但细长度和另一个姿态的照片分不开，而那个姿态是"往下探"：用往下探的。"""
    import numpy as np

    _relabel_testbox(sandbox, ["flat", "tipped", "flat"], {"flat": {"grasp": {"k_up": 0.2}}, "tipped": {"grasp": {"mode": "guarded", "start_k": 0.3}}})
    od = next(sandbox.rglob("objects/testbox/object.yaml"))
    app = dict(np.load(od.with_name("appearance.npz")))
    app["elong"] = np.array([0.50, 0.51, 0.50])            # 三张登记照片细长度几乎一样：怎么认都分不开
    np.savez(od.with_name("appearance.npz"), **app)
    rt("run", "start", "--recipe", "testbox_to_pad")
    [rt("run", "next") for _ in range(2)]
    ad = json.loads((RunLog.current().dir / "p2" / "adapter.json").read_text())
    assert ad["grasp_mode"] == "guarded" and ad["pose"] == "tipped" and ad["grip_cap"] == "none"


# ---- 立着的高物体：悬停抬到平移高度、示范的整份关节差量、夹空后换姿态 ----
def test_hover_high_and_demo_offset_reach_project_two_commands(rt, monkeypatch, testbox, sandbox):
    from nexarm_rt import capture, library

    monkeypatch.setenv("RT_BACKEND", "p2fake")
    be = capture.backend(library.scene("desk_v1"))
    up = np.array([0, 102, 5, 88, 0])
    plain = {}
    for w in ("look", "hover", "descend"):
        plain[w] = be._cmd(w)
        assert plain[w]["ok"], plain[w]
    assert be._cmd("recover")["ok"]
    r = be._cmd("look", flags=("--grasp-k", 1.2))                         # 不带 --hover-high：这么高的差量被拒绝
    assert not r["ok"] and r.get("refused_by") == "rt_launcher"
    flags = ("--hover-high", "--grasp-k", 1.2, "--grasp-res", "30,-10,0,10")
    assert be._cmd("look", flags=flags)["ok"]
    h = be._cmd("hover", flags=flags)
    assert h["ok"] and np.abs(np.array(h["joints"][:5]) - (np.array(plain["hover"]["joints"][:5]) + 1.6 * up)).max() <= 3, h     # 悬停在项目二的平移高度
    g = be._cmd("descend", flags=flags)
    want = np.array(plain["descend"]["joints"][:5]) + 1.2 * up + np.array([30, -10, 0, 10, 0])
    assert g["ok"] and np.abs(np.array(g["joints"][:5]) - want).max() <= 3, (g, want)
    assert be._cmd("grip", "close", flags=(*flags, "--grip-cap", 1840))["ok"]
    log = sandbox / "carry.joints.txt"
    c = be._cmd("carry", "--to", "pad", "--to-start", flags=(*flags, "--grip-cap", 1840, "--place-k", 1.5), env={"AGENT_JOINT_LOG": str(log)})
    assert c["ok"] and c["placed"], c
    writes = np.array([[int(v) for v in ln.split()[2:8]] for ln in log.read_text().splitlines() if ln.split()[1] == "w"])
    # 全程没有在抬高后的悬停位上面再抬 1.6 个 UP（那样肩关节会再多 163 计数）；项目二固定的中转姿势比它高几个计数是正常的
    assert writes[:, 1].max() <= h["joints"][1] + 40
    c2 = be._cmd("rtstate")
    assert c2["ok"]
    assert not be._cmd("look", flags=("--hover-high", "--grasp-k", 1.2, "--grasp-res", "300,0,0,0")).get("ok")        # 差量太大：拒绝


def _joint_writes(log) -> np.ndarray:
    """AGENT_JOINT_LOG 里写给从臂的每一行（底座、肩、肘、腕俯仰、腕旋转、夹爪）。"""
    return np.array([[int(v) for v in ln.split()[2:8]] for ln in Path(log).read_text().splitlines() if ln.split()[1] == "w"])


def test_hover_extra_arrives_high_directly_above_then_descends_once_straight_down(rt, monkeypatch, testbox, sandbox):
    """本人 2026-12-09 04:2x：立着的瓶子"在z轴上不动，只是移动到正上方，然后再下降到位夹取"。原来的抬高悬停只比夹取位高 0.5–1.15 个 UP，
    从 park 过去一边移一边降，04:17 到瓶子跟前手指差不多在瓶盖那么高，把瓶子碰倒了。--hover-extra：悬停在平移高度上再抬，
    到了正上方 descend 一条关节直线竖直下到同一个夹取位；夹住后竖直抬回这个高度再走，不在它上面再抬；放置垫那边一点不变。"""
    from nexarm_rt import capture, library

    monkeypatch.setenv("RT_BACKEND", "p2fake")
    be = capture.backend(library.scene("desk_v1"))
    up = np.array([0, 102, 5, 88, 0])
    base = ("--hover-high", "--grasp-k", 1.2)
    extra = (*base, "--hover-extra=1.0")
    got = {}
    for name, flags in (("high", base), ("extra", extra)):
        if got:
            assert be._cmd("recover")["ok"]                                   # 第二次也从 park 出发
        assert be._cmd("look", flags=flags)["ok"]
        logs = {w: sandbox / f"{name}.{w}.txt" for w in ("hover", "descend", "carry")}
        h = be._cmd("hover", flags=flags, env={"AGENT_JOINT_LOG": str(logs["hover"])})
        g = be._cmd("descend", flags=flags, env={"AGENT_JOINT_LOG": str(logs["descend"])})
        assert h["ok"] and g["ok"], (h, g)
        assert be._cmd("grip", "close", flags=(*flags, "--grip-cap", 1840))["ok"]
        c = be._cmd("carry", "--to", "pad", "--to-start", flags=(*flags, "--grip-cap", 1840, "--place-k", 1.5), env={"AGENT_JOINT_LOG": str(logs["carry"])})
        assert c["ok"] and c["placed"], c
        got[name] = dict(h=np.array(h["joints"][:5]), g=np.array(g["joints"][:5]), **{w: _joint_writes(f) for w, f in logs.items()})
    h0, g0, h1, g1 = got["high"]["h"], got["high"]["g"], got["extra"]["h"], got["extra"]["g"]
    assert np.abs(h1 - (h0 + 1.0 * up)).max() <= 3, (h0, h1)                  # 悬停高了 1.0 个 UP，水平位置（底座、手腕）不变
    assert np.abs(g1 - g0).max() <= 3, (g0, g1)                               # 夹取位一样：只改从哪儿下去
    # 过去的路上不比悬停位高（没有先冲高、被限位夹住再下来）
    assert got["extra"]["hover"][:, 1].max() <= h1[1] + 3, got["extra"]["hover"][:, 1].max()
    # 一次下去：descend 写出的每一行都在 悬停 → 夹取 这条关节直线上，肩关节只往下走，没有先抬一下或拐弯
    down, seg = got["extra"]["descend"][:, :5], g1 - h1
    t = (down - h1) @ seg / (seg @ seg)
    off = down - h1 - np.outer(t, seg)
    assert len(down) > 5 and np.abs(off).max() <= 4 and np.all(np.diff(down[:, 1]) <= 1), (off, down[:, 1])
    assert (h1 - g1)[1] >= (h0 - g0)[1] + 95                                  # 下降段比原来长约 1 个 UP（肩关节 102 计数）
    # 夹住后搬走：先竖直抬回这个悬停高度，全程不在它上面再抬 1.6 个 UP
    writes = got["extra"]["carry"]
    assert writes[:, 1].max() <= h1[1] + 40
    # 底座开始转之前，肩关节已经抬了夹取位到悬停位的八成以上（项目二的平滑轨迹在悬停位那个拐角会切一点，假硬件里约九成）
    i_turn = int(np.argmax(np.abs(writes[:, 0] - g1[0]) > 3))
    assert i_turn > 0 and writes[i_turn, 1] >= g1[1] + 0.8 * (h1[1] - g1[1]), (i_turn, writes[i_turn], g1, h1)
    # 放置垫那边一点不变：从松手前最后一行起，两种悬停下写给从臂的完全一样
    tails = []
    for name in ("high", "extra"):
        w = got[name]["carry"]
        i_rel = int(np.argmax(w[:, 5] < w[0, 5] - 100))
        assert i_rel > 0, w[:, 5]
        tails.append(w[i_rel - 1:])
    assert tails[0].shape == tails[1].shape and np.abs(tails[0] - tails[1]).max() <= 1, (tails[0][:3], tails[1][:3])
    # 停在抬高后的悬停位时回 park（拍参考结束、pick 半路失败）：不在它上面再抬 1.6 个 UP（原来会冲到肩关节限位被夹住）
    assert be._cmd("recover")["ok"] and be._cmd("look", flags=extra)["ok"] and be._cmd("hover", flags=extra)["ok"]
    log = sandbox / "park_from_hover.txt"
    r = be._cmd("park", flags=extra, env={"AGENT_JOINT_LOG": str(log)})
    w = _joint_writes(log)
    assert r["ok"] and w[:, 1].max() <= h1[1] + 3, (r, w[:, 1].max())
    # 夹空以后从夹取高度回 park：先竖直抬到抬高后的悬停位那么高（平滑轨迹在拐角切一点，到九成以上），不更高
    assert be._cmd("look", flags=extra)["ok"] and be._cmd("hover", flags=extra)["ok"] and be._cmd("descend", flags=extra)["ok"]
    log = sandbox / "park_from_grasp.txt"
    r = be._cmd("park", flags=extra, env={"AGENT_JOINT_LOG": str(log)})
    w = _joint_writes(log)
    i_turn = int(np.argmax(np.abs(w[:, 0] - g1[0]) > 3))
    assert r["ok"] and g1[1] + 0.9 * (h1[1] - g1[1]) <= w[:, 1].max() <= h1[1] + 3 and w[i_turn, 1] >= g1[1] + 0.8 * (h1[1] - g1[1]), (r, w[:, 1].max(), w[i_turn])
    # 写错的数都拒绝，不夹紧、不忽略
    for flags in (("--hover-extra=1.0", "--grasp-k", 0.5), (*base, "--hover-extra=1.5"), (*base, "--hover-extra=-0.2"), (*base, "--hover-extra=nan")):
        r = be._cmd("look", flags=flags)
        assert not r["ok"] and r.get("refused_by") == "rt_launcher", (flags, r)


def test_raise_stays_inside_joint_limits_and_knows_the_raised_hover_in_every_command(capsys):
    """raised()：超出关节限位时整体少抬（还是沿"往上"），不让项目二逐个关节夹住；这条命令自己不算目标（park）也知道抬高后的悬停位在哪；
    目标位（悬停位）超限照样拒绝。用一个假的 robot 模块直接测 install_height_offsets，不开子进程。"""
    import types

    from nexarm_rt.backends import p2_launch

    UP6 = np.array([0, 102, 5, 88, 0, 0])
    LIM = np.array([[1170, 2700], [1170, 2080], [1320, 2880], [1860, 3078], [1018, 3078], [1190, 2100]])

    def make(state):
        class Pad:
            def pose(self, xy, a, kind):
                return [2400, 1600, 2000, 2500, 2000, 1200]

        r = types.SimpleNamespace(LIMITS=LIM, CLEAR=1.6, PLACE_CLEAR=0.0, grasp_map=types.SimpleNamespace(PadModel=Pad),
                                  up_for=lambda pose: UP6, pad_up=lambda: UP6, load_state=lambda: state)
        r.raised = lambda pose, k=1.6: [int(round(v)) for v in np.asarray(pose, float) + k * UP6]
        def poses(st):
            b = st["target"].get("base", 1800)
            return [b, *st["target"]["hs"], 2500, 1800, 1200], [b, st["target"]["hs"][0] - 80, 1700, 2420, 1800, 1200], np.zeros(2)

        r._target_poses = poses
        return r

    # 状态里有目标：装好的时候就算出了抬高后的悬停位（这条命令自己没算目标），从它回 park 不再往上抬
    st = {"target": {"area": "start", "hs": [1780, 1700]}}
    rb = make(st)
    p2_launch.install_height_offsets(rb, 1.0, None, None, True, None, 1.0)
    H = [int(round(v)) for v in np.array([1800, 1780, 1700, 2500, 1800, 1200], float) + 2.6 * UP6]
    assert rb.raised(H) == H
    # 在它正下方（同一个底座）从夹取高度往上抬：到它那么高为止
    assert rb.raised([1800, 1850, 1700, 2420, 1800, 1200], 2.6)[1] == H[1]
    # 状态里的目标和机械臂所在的位置对不上（底座差得远）：不拿那边的悬停高度封顶（否则会算成 0、不抬就转底座），照常抬，只按限位少抬
    assert rb.raised([2200, 1850, 1700, 2420, 2200, 1200], 2.6)[1] == 2080
    assert rb._target_poses(st)[0][:5] == H[:5]
    # 状态里没有目标（high 是空的）：离限位近的姿势只抬到肩关节正好 2080，五个关节一起按"往上"的比例少抬，不是只把肩关节夹住
    rb = make({})
    p2_launch.install_height_offsets(rb, 1.0, None, None, True, None, 1.0)
    q = [1800, 2000, 1700, 2600, 1800, 1200]
    out = rb.raised(q)
    k = (2080 - 2000) / 102
    assert out[1] == 2080 and abs(out[3] - (2600 + k * 88)) <= 1 and abs(out[2] - (1700 + k * 5)) <= 1, out
    assert rb.raised([1800, 1700, 1700, 2500, 1800, 1200], 1.0)[1] == 1802          # 不靠近限位：照常抬
    assert p2_launch._lift_room(np.array([1800, 2090, 1700, 2600, 1800]), UP6[:5], LIM) < 0      # 已经在限位外：一点不抬
    assert rb.raised([1800, 2090, 1700, 2600, 1800, 1200])[1] == 2090
    w = rb.raised([1800, 1700, 1700, 3000, 1800, 1200])                          # 腕俯仰先到限位：按它少抬，肩关节跟着少抬
    assert w[3] == 3078 and abs(w[1] - (1700 + (78 / 88) * 102)) <= 1, w
    # 目标的悬停位抬高后超限：拒绝（一行 JSON 退出），不夹紧
    rb = make({})
    p2_launch.install_height_offsets(rb, 1.0, None, None, True, None, 1.0)
    with pytest.raises(SystemExit) as e:
        rb._target_poses({"target": {"area": "start", "hs": [1900, 1700]}})          # 1900 + 2.6 × 102 = 2165 > 2080
    assert "悬停位超出关节限位" in str(e.value)
    # 状态里的目标算不了（超限、不在覆盖范围）：装的时候不拒绝（park、recover 要能走），stderr 里只写原因，不抄拒绝的那行 JSON
    capsys.readouterr()
    rb = make({"target": {"area": "start", "hs": [1900, 1700]}})
    p2_launch.install_height_offsets(rb, 1.0, None, None, True, None, 1.0)
    err = capsys.readouterr().err
    assert "悬停位超出关节限位" in err and '"ok"' not in err and "算出了抬高悬停位" in err, err
    assert rb.raised(q)[1] == 2080
    # 放置垫上的目标不加 hover_extra（只为起点区立着的瓶子）
    rb = make({})
    p2_launch.install_height_offsets(rb, 1.0, None, None, True, None, 1.0)
    pad_h = rb._target_poses({"target": {"area": "pad", "hs": [1700, 1700]}})[0]
    assert pad_h[1] == round(1700 + 1.6 * 102), pad_h


def test_an_upright_tall_object_is_grasped_once_and_never_probed_downward(rt, monkeypatch, testbox, sandbox):
    """长轴沿"竖直方向"：可能是立着，也可能正好朝那边躺着。认成立着的高物体就只按立着抓一次（悬停抬高、示范高度），
    夹空了报 empty_grasp、回 park，不在同一次 pick 里换成往下探（本人 2026-12-08 定：往下探把立着的瓶子顶歪了）。"""
    import cv2
    import yaml

    from nexarm_rt import register

    od = next(sandbox.rglob("objects/testbox/object.yaml"))
    app = dict(np.load(od.with_name("appearance.npz")))
    seen = register.locate(cv2.imread(os.environ["RT_P2_FAKE_FRONT"]), cv2.imread(str(sandbox / "lib/scenes/desk_v1/empty_start.png")), app)
    app.update(poses=np.array(["upright", "upright", "lying"]), elong=np.array([0.7, 0.7, 0.7]), angles=np.array([seen["angle"], seen["angle"], 0.0]))
    np.savez(od.with_name("appearance.npz"), **app)
    _vertical_along(sandbox, seen)
    y = yaml.safe_load(od.read_text())
    y["poses"] = {"upright": {"hover": "high", "grasp": {"k_up": 1.0, "res_counts": [20, 0, 0, 0]}, "grip": {"mode": "width", "cap": 1840, "judge": "lead"}},
                  "lying": {"grasp": {"mode": "guarded", "start_k": 0.3}}}
    od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(3)][2]
    rows, sent = p2_words(RunLog.current().dir)
    loc = next(r["result"] for r in rows if r["words"][0] == "rtlocate")
    assert loc["pose"] == "upright" and loc["pose_rivals"] == ["lying"]
    # 立着：hover（抬高）→ pick（示范高度合爪，假硬件里夹空）→ 张开 → 回 park。没有第二次下降
    assert sent[-4:] == ["hover", "pick", "grip", "park"] and out["result"]["reason"] == "empty_grasp", (sent, out)
    assert "descend" not in sent and "rtguard" not in sent
    ad = json.loads((RunLog.current().dir / "p2" / "adapter.json").read_text())
    assert ad["pose"] == "upright" and ad["grasp_mode"] == "fixed" and ad["hover_high"]


def test_launcher_reads_upright_by_the_scene_vanishing_point(rt, monkeypatch, testbox, sandbox):
    """启动器那一层真的用场景库里竖直线的消失点认"立着"（2026-12-12 审查后加）。登记照片的竖直方向和这一块的长轴差 40°，消失点却正好在它的长轴上：
    场景库里有这一点就认成立着，去掉就认成躺着。只查适配器发了什么的测试拦不住启动器或 register.locate 把这一点丢掉（D 格立着的瓶子又会被认成躺着）。"""
    import cv2
    import yaml

    from nexarm_rt import register

    od = next(sandbox.rglob("objects/testbox/object.yaml"))
    app = dict(np.load(od.with_name("appearance.npz")))
    seen = register.locate(cv2.imread(os.environ["RT_P2_FAKE_FRONT"]), cv2.imread(str(sandbox / "lib/scenes/desk_v1/empty_start.png")), app)
    tilted = seen["angle"] + 40.0
    app.update(poses=np.array(["upright", "upright", "lying"]), elong=np.array([0.7, 0.7, 0.7]), angles=np.array([tilted, tilted, 0.0]))
    np.savez(od.with_name("appearance.npz"), **app)
    y = yaml.safe_load(od.read_text())
    y["poses"] = {"upright": {"hover": "high", "grasp": {"k_up": 1.0}}, "lying": {"grasp": {"mode": "guarded", "start_k": 0.3}}}
    od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))

    def located():
        rt("run", "start", "--recipe", "testbox_to_pad")
        for _ in range(2):                                            # 第 2 步是找物体
            rt("run", "next")
        rows, _ = p2_words(RunLog.current().dir)
        return next(r for r in rows if r["words"][0] == "rtlocate")

    _vertical_along(sandbox, seen)
    row = located()
    assert len(row["words"]) == 9 and row["result"]["found"], row
    # 最后一个是区域范围（2026-12-13 复查后加：启动器只在范围里挑）
    assert json.loads(row["words"][8]) == yaml.safe_load((sandbox / "lib/scenes/desk_v1/scene.yaml").read_text())["regions"]["start"]["bounds_px"], row["words"]
    assert (row["result"]["pose"], row["result"]["pose_rivals"]) == ("upright", ["lying"]), row["result"]
    sc = sandbox / "lib/scenes/desk_v1/scene.yaml"
    s = yaml.safe_load(sc.read_text())
    del s["cameras"]["stand"]["vertical_vp_px"]
    sc.write_text(yaml.safe_dump(s, allow_unicode=True, sort_keys=False))
    row = located()
    assert len(row["words"]) == 9 and row["words"][7] == "" and row["result"]["found"] and row["result"]["pose"] == "lying", row   # 不带消失点：照旧用登记照片的方向


def test_an_empty_upright_grasp_closes_again_at_the_hover_without_going_lower(rt, monkeypatch, testbox, sandbox):
    """本人 2026-12-08 定：立着夹空之后，同一次 pick 里回到正常悬停，就在悬停高度合爪，不再往下（也不往下探），夹住就搬。只来一次。
    夹住后指令定住（项目二搬运途中不按读数判掉没掉），松手高度跟着悬停高度走。retry 写成往下探的，物体库算写错了，定位就拒绝。"""
    import cv2
    import yaml

    from nexarm_rt import register

    od = next(sandbox.rglob("objects/testbox/object.yaml"))
    app = dict(np.load(od.with_name("appearance.npz")))
    seen = register.locate(cv2.imread(os.environ["RT_P2_FAKE_FRONT"]), cv2.imread(str(sandbox / "lib/scenes/desk_v1/empty_start.png")), app)
    app.update(poses=np.array(["upright", "upright", "lying"]), elong=np.array([0.7, 0.7, 0.7]), angles=np.array([seen["angle"], seen["angle"], 0.0]))
    np.savez(od.with_name("appearance.npz"), **app)
    _vertical_along(sandbox, seen)
    y = yaml.safe_load(od.read_text())
    upright = {"hover": "high", "grasp": {"k_up": 1.0, "res_counts": [20, 0, 0, 0], "wrist_photo": True},
               "grip": {"mode": "width", "cap": 1840, "judge": "lead"}, "place": {"k_up": 0.9},
               "retry": {"grasp": {"mode": "hover", "wrist_photo": True}, "grip": {"mode": "limited", "pin": True}, "place": {"at": "hover"}}}
    y["poses"] = {"upright": upright, "lying": {"grasp": {"mode": "guarded", "start_k": 0.3}}}
    od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
    # 物体在 2000 顶住夹爪：立着那次合到上限 1840 也碰不到它（夹空）；retry 限力合爪在 2000 顶住（夹住）
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "2000")
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(4)]
    assert [o["result"]["status"] for o in outs] == ["succeeded"] * 4, outs
    rows, sent = p2_words(RunLog.current().dir)
    i = sent.index("rtlocate")
    assert sent[i + 1:] == ["hover", "wrist", "pick", "grip", "hover", "wrist", "rtgrip", "carry"], sent       # retry 里没有 descend
    assert "rtguard" not in sent and "descend" not in sent
    grip = next(r["result"] for r in rows if r["words"][0] == "rtgrip")
    assert grip["holding"] and grip["command"] == 2030
    hover2 = [r["result"]["joints"] for r in rows if r["words"][0] == "hover"][1]
    j = next(k for k, r in enumerate(rows) if r["words"][0] == "rtgrip")
    after = next(r["result"]["joints"] for r in rows[j:] if r["words"][0] == "rtstate")      # 合爪之后、搬运之前读的姿态
    assert np.abs(np.array(after[:5]) - hover2[:5]).max() <= 3                                 # 就在悬停处合的爪
    assert next(r["result"] for r in rows if r["words"][0] == "carry")["placed"]
    hovers = [r["result"]["joints"] for r in rows if r["words"][0] == "hover"]
    assert hovers[0][1] - hovers[1][1] > 100                                 # 第一次悬停抬高了，retry 回到正常悬停
    ev = [json.loads(line) for line in (RunLog.current().dir / "events.jsonl").read_text().splitlines()]
    pick = next(e["payload"] for e in ev if e["kind"] == "skill_result" and e["payload"]["skill"] == "pick")
    assert [(t["retry"], t["mode"], t["close"], t["status"]) for t in pick["detail"]["tried"]] == [(False, "fixed", "p2", "empty"), (True, "hover", "limited", "held")]
    ad = json.loads((RunLog.current().dir / "p2" / "adapter.json").read_text())
    assert (ad["grasp_mode"], ad["grasp_k"], ad["place_k"], ad["place_at_hover"], ad["hover_high"], ad["grasp_res"], ad["retry"]) == ("hover", None, None, True, False, None, None)
    assert ad["grip_cap"] == 2030                                            # 夹住后定住的指令

    upright["retry"]["grasp"] = {"mode": "guarded", "start_k": 0.3}
    od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(2)]
    assert outs[1]["result"]["reason"] == "unsupported_object", outs[1]


def test_upright_tall_pose_is_kept_even_when_split_from_a_bigger_blob(sandbox, monkeypatch):
    """拆块出来的、姿态分不清的：一般直接换成往下探；但认成立着的瓶子（悬停抬高的姿态）不换。杯子立着不抬高，照旧换成躺着的往下探。"""
    from nexarm_rt import library
    from nexarm_rt.backends.p2 import P2Backend

    tmp_path = sandbox
    for f in ("objects/toner/appearance.npz", "objects/cup/appearance.npz", "scenes/desk_v1/empty_start.png"):
        (tmp_path / "lib" / f).write_bytes(b"")                       # 只要文件在；定位结果是下面给定的，不真的读图
    library.record_empty_photo(library.scene("desk_v1"), "start", None, by="test")

    def adapter_after(oid, **got):
        be = P2Backend(tmp_path / oid, library.scene("desk_v1"), fake=True)
        be.out.mkdir(parents=True, exist_ok=True)                     # 平时第一条项目二命令会建它；这里命令是假的
        canned = dict(ok=True, found=True, center_ref=[316.0, 170.5], angle_deg=86.8, reachable=True, pose="upright", pose_rivals=[], split=False)
        monkeypatch.setattr(be, "_cmd", lambda *w, **k: dict(canned, **got))
        assert be.observe("start", [oid]).ok
        return json.loads((tmp_path / oid / "p2" / "adapter.json").read_text())

    for got in (dict(pose_rivals=["lying"]), dict(split=True), dict(pose_rivals=["lying"], split=True)):
        ad = adapter_after("toner", **got)
        assert (ad["pose"], ad["grasp_mode"], ad["hover_high"]) == ("upright", "fixed", True), (got, ad)
    ad = adapter_after("cup", split=True)
    assert (ad["pose"], ad["grasp_mode"]) == ("lying", "guarded"), ad


def test_axis_rule_tells_lying_from_upright_or_unsure():
    from nexarm_rt import register

    app = dict(poses=["upright", "lying", "lying", "upright"], elong=[0.62, 0.67, 0.95, 0.80], angles=[-90.0, 4.4, 83.5, -88.5])
    assert register.pose_of(dict(length=60, width=30, angle=10.0), app)["pose"] == "lying"
    got = register.pose_of(dict(length=60, width=30, angle=84.0), app)        # 沿竖直方向：立着，或者朝这个方向躺着
    assert got["pose"] == "upright" and got["pose_rivals"] == ["lying"]
    cup = dict(poses=["upright", "lying"], elong=[0.34, 0.10], angles=[80.0, 10.0])        # 立着也不细长的物体：不走长轴规则
    assert register.pose_of(dict(length=31, width=28, angle=80.0), cup) == dict(pose="lying", pose_photo=2, pose_rivals=[])


def test_axis_rule_takes_the_vertical_from_the_vanishing_point_where_it_is_given():
    """立着的东西在画面两边会往中间歪。2026-12-12 02:17 真机：D 格（画面左边）立着的爽肤水长轴偏了 28°，只按登记照片的竖直方向被认成躺着。
    给了竖直线的消失点（相机像素），竖直方向按这块轮廓的位置算。"""
    from nexarm_rt import register

    app = dict(poses=["upright", "lying", "lying", "upright"], elong=[0.62, 0.67, 0.95, 0.80], angles=[-90.0, 4.4, 83.5, -88.5])
    vp = (343.0, 449.8)                                                                     # 场景库 desk_v1 的点换到相机像素
    at_d = dict(center=[233.9, 227.8], length=67.0, width=32.0, angle=61.4)                 # 02:17 那一块（离线重跑存档照片得到的）
    assert register.pose_of(at_d, app)["pose"] == "lying"                                   # 原来：认错
    got = register.pose_of(at_d, app, vp)
    assert got["pose"] == "upright" and got["pose_rivals"] == ["lying"]
    across = dict(at_d, angle=register.upright_axis(at_d["center"], vp) - 90.0)            # 同一处横着躺：还是躺着
    assert register.pose_of(across, app, vp)["pose"] == "lying"
    mid = dict(center=[343.0, 200.0], length=60.0, width=30.0, angle=-90.0)                # 画面中间：两种算法一样
    assert register.upright_axis(mid["center"], vp) == pytest.approx(90.0)
    assert register.pose_of(mid, app)["pose"] == register.pose_of(mid, app, vp)["pose"] == "upright"
    assert register.pose_of(dict(length=60.0, width=30.0, angle=84.0), app, vp)["pose"] == "upright"    # 没有中心：退回登记照片的方向


def test_park_override_moves_the_park_pose_and_refuses_beyond_limits(tmp_path):
    """停靠姿态覆盖（machine.yaml 的 p2.park）：超出软限位又没有放宽 → 拒绝，不悄悄夹到限位；放宽后 park 命令停在新姿态，并被认成 park。"""
    new = [1192, 1680, 2485, 2824, 1525]
    code, res = launch(tmp_path / "a", "rtstate", flags=("--park", ",".join(map(str, new))))
    assert code == 3 and "超出软限位" in res["error"]
    code, res = launch(tmp_path / "b", "rtstate", flags=("--park", "1192,1680"))
    assert code == 3
    code, res = launch(tmp_path / "c", "rtstate", flags=("--base-min", "1600"))
    assert code == 3 and "只放宽" in res["error"]
    flags = ("--park", ",".join(map(str, new)), "--base-min", "1142")
    out = tmp_path / "d"
    code, res = launch(out, "rtstate", flags=flags)                    # 假串口的初始位置就是（覆盖后的）park
    assert res["ok"] and res["pose_kind"] == "park" and res["joints"][:5] == new, res
    code, res = launch(out, "start", "--quiet", flags=flags)
    assert res["ok"], res
    code, res = launch(out, "park", "--quiet", flags=flags)
    assert res["ok"], res
    code, res = launch(out, "rtstate", flags=flags)
    assert res["pose_kind"] == "park" and res["joints"][:5] == new, res
    code, res = launch(out, "rtstate")                                  # 不带覆盖：同一个位置不再是 park
    assert res["pose_kind"] != "park"


def test_view_skips_the_park_command_only_when_already_close_to_park(tmp_path, monkeypatch):
    """起点区的拍照姿态是 park：已经停在 park（离它不超过 PARK_SKIP_TOL）就只读一次姿态，不再发原地的 park（真机每条 4 秒多）。"""
    from nexarm_rt import library
    from nexarm_rt.backends.p2 import PARK_SKIP_TOL, P2Backend

    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(FRONT))

    def backend():                                                      # 每一件是一次新的运行、一个新的后端
        return P2Backend(tmp_path, library.scene("desk_v1"), fake=True)

    def sent():
        return [json.loads(line)["words"][0] for line in (tmp_path / "p2" / "commands.jsonl").read_text().splitlines()]

    be = backend()
    out = be.view("start")                                              # 假臂一开始就在 park
    assert out.status.value == "succeeded" and out.detail["moved"] is False and sent() == ["rtstate"]
    joints = be.arm_state()["detail"]["joints"]
    off = [joints[0], joints[1] - PARK_SKIP_TOL - 20, *joints[2:]]      # 还算"在 park"（项目二的范围是 100），但比门槛远
    (tmp_path / "p2" / "fake_pose.json").write_text(json.dumps(off))
    be = backend()
    assert be.arm_state()["pose"] == "park"
    n = len(sent())
    out = be.view("start")
    assert out.status.value == "succeeded" and sent()[n:] == ["park"]   # 照旧发 park（用刚读的姿态，不再读一次），回到拍空桌面照片时的位置
    n = len(sent())
    assert be.view("start").detail["moved"] is False and sent()[n:] == ["rtstate"]      # park 发过了：重读一次，这回够近


def test_pose_is_read_once_until_something_may_have_moved(tmp_path, monkeypatch):
    """真机 12-07 22:16：项目二每读一次姿态，肩、肘就往下沉 4–5 计数。没发过会动的命令时，短时间内用同一个读数。"""
    from nexarm_rt import library
    from nexarm_rt.backends import p2 as p2mod

    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(FRONT))
    be = p2mod.P2Backend(tmp_path, library.scene("desk_v1"), fake=True)

    def sent():
        return [json.loads(line)["words"][0] for line in (tmp_path / "p2" / "commands.jsonl").read_text().splitlines()]

    a, b = be.arm_state(), be.arm_state()
    assert sent() == ["rtstate"] and b["pose"] == a["pose"] and "reused_s" in b["detail"] and "reused_s" not in a["detail"]
    be.view("start")                                                    # 在 park：不动，也不再读
    be._cmd("rtsay", "测试")                                            # 不动机械臂的命令不作废读数
    be.arm_state()
    assert sent() == ["rtstate", "rtsay"]
    be._cmd("start")                                                    # 会动的命令：之前的读数作废
    assert be.arm_state()["pose"] == "start" and sent() == ["rtstate", "rtsay", "start", "rtstate"]
    monkeypatch.setattr(p2mod, "STATE_REUSE_S", 0.0)                    # 太久了也重读
    be.arm_state()
    assert sent()[-1] == "rtstate" and sent().count("rtstate") == 3


def test_a_missing_serial_port_reads_as_unreadable_with_the_reason(tmp_path, monkeypatch):
    """真机 12-07 22:51、22:55：从臂的 USB 串口不在，rtstate 退出码 1、没有 JSON。读数要说"读不到"，错误里带上串口那一行。"""
    from nexarm_rt import library
    from nexarm_rt.backends import p2 as p2mod

    err = ("Traceback (most recent call last):\n  ...\nserial.serialutil.SerialException: [Errno 2] could not open port "
           "/dev/serial/by-path/x-port0: [Errno 2] No such file or directory\n")
    monkeypatch.setattr(p2mod.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 1, stdout="", stderr=err))
    be = p2mod.P2Backend(tmp_path, library.scene("desk_v1"), fake=True)
    st = be.arm_state()
    assert not st["ok"] and st["pose"] == st["gripper"] == "unknown"
    assert st["detail"]["error"].startswith("命令没有返回 JSON：") and "could not open port /dev/serial/by-path/x-port0" in st["detail"]["error"]
    be.arm_state()
    assert len((tmp_path / "p2" / "commands.jsonl").read_text().splitlines()) == 2     # 读不到的不缓存：下一次照样去读


# ---- 立着的瓶子：到了夹取高度按手腕相机平移对正（本人 2026-12-08 定），参考画面本人手摆瓶子拍 ----
def test_shift_at_grasp_height_respects_its_limits_and_the_pinned_wrist(tmp_path):
    """rtshift：只在抓取位、夹爪张开时挪；一次、累计超过上限就拒绝（不夹紧），硬上限是项目二对正用的 12 / 20。手腕固定成 底座 + wrist_rel。"""
    pin = ("--wrist-rel", "-94", "--grasp-k", "1.0", "--hover-high")
    assert launch(tmp_path, "rtaim", "300", "200", "45", flags=pin)[1]["ok"]
    assert launch(tmp_path, "hover", "--quiet", flags=pin)[1]["ok"]
    r = launch(tmp_path, "rtshift", "1", "1", flags=pin)[1]
    assert not r["ok"] and "抓取位" in r["error"]
    d = launch(tmp_path, "descend", "--quiet", flags=pin)[1]
    assert d["ok"] and d["joints"][4] - d["joints"][0] == -94                # 手腕跟着底座，不按照片里的朝向转
    r = launch(tmp_path, "rtshift", "13", "0", flags=(*pin, "--shift-step-max", "50"))[1]
    assert not r["ok"] and r["refused"] == "step"                            # 物体库给得再大也不超过硬上限 12
    r = launch(tmp_path, "rtshift", "6", "0", flags=(*pin, "--shift-step-max", "5"))[1]
    assert not r["ok"] and r["refused"] == "step"
    lim = (*pin, "--shift-step-max", "5", "--shift-total-max", "12")
    a = launch(tmp_path, "rtshift", "5", "0", flags=lim)[1]
    b = launch(tmp_path, "rtshift", "5", "0", flags=lim)[1]
    assert a["ok"] and b["ok"] and b["offset"] == [10.0, 0.0] and b["joints"][4] - b["joints"][0] == -94
    assert a["joints"] != d["joints"] and b["joints"] != a["joints"]
    r = launch(tmp_path, "rtshift", "5", "0", flags=lim)[1]
    assert not r["ok"] and r["refused"] == "total"
    st = json.loads((tmp_path / "agent_runs/state.json").read_text())
    assert st["offset"] == [10.0, 0.0] and st["phase"] == "grasp"            # 拒绝的那次没存
    assert launch(tmp_path, "grip", "close", "--quiet", flags=pin)[1]["ok"]
    r = launch(tmp_path, "rtshift", "1", "0", flags=pin)[1]
    assert not r["ok"] and "张开" in r["error"]


def _wrist_scenes(tmp_path):
    """假的手腕画面：有纹理的桌面，和摆了一个带条纹椭圆（当瓶子）的同一张。"""
    import cv2

    rng = np.random.default_rng(0)
    bg = cv2.GaussianBlur(rng.normal(110, 40, (480, 640)).astype(np.float32), (0, 0), 3)
    bg = cv2.cvtColor(np.clip((bg - bg.mean()) * 3 + 110, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    bottle = bg.copy()
    m = np.zeros((480, 640), np.uint8)
    cv2.ellipse(m, (320, 260), (60, 90), 0, 0, 360, 255, -1)
    stripes = np.repeat((np.sin(np.arange(640) / 6.0)[None, :] * 60 + 190).astype(np.uint8), 480, axis=0)
    bottle[m > 0] = np.stack([stripes] * 3, -1)[m > 0]
    paths = tmp_path / "wrist_empty.png", tmp_path / "wrist_bottle.png"
    cv2.imwrite(str(paths[0]), bg)
    cv2.imwrite(str(paths[1]), bottle)
    return paths


J_FAKE = "8,1,-1,9"            # 假世界：挪 1 个基准像素，手腕画面里的瓶子动多少像素


def _upright_wrist_box(sandbox, testbox):
    """测试盒当成"立着的瓶子"：悬停抬高、示范高度、合到示范指令，按手腕参考画面对正。示范位置就是这次假支架相机里它在的地方。"""
    import cv2
    import yaml

    from nexarm_rt import register

    od = next(sandbox.rglob("objects/testbox/object.yaml"))
    app = dict(np.load(od.with_name("appearance.npz")))
    seen = register.locate(cv2.imread(os.environ["RT_P2_FAKE_FRONT"]), cv2.imread(str(sandbox / "lib/scenes/desk_v1/empty_start.png")), app)
    app.update(poses=np.array(["upright", "upright", "lying"]), elong=np.array([0.7, 0.7, 0.7]), angles=np.array([seen["angle"], seen["angle"], 0.0]))
    np.savez(od.with_name("appearance.npz"), **app)
    _vertical_along(sandbox, seen)
    y = yaml.safe_load(od.read_text())
    y["poses"] = {"upright": {"hover": "high", "grasp": {"k_up": 1.0}, "grip": {"mode": "width", "cap": 1840, "judge": "lead"},
                              "align": {"mode": "wrist_ref", "wrist_rel": -94, "tol_ref_px": 2, "step_max_ref_px": 12, "total_max_ref_px": 20,
                                        "calls_max": 4, "min_score": 0.7, "probe_ref_px": 4}},
                  "lying": {"grasp": {"mode": "guarded", "start_k": 0.3}}}
    od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
    c = testbox["box"]["center_ref"]
    od.with_name("demo.json").write_text(json.dumps({"located_px": {"x": c[0], "y": c[1], "yaw": testbox["box"]["angle_ref"]}}))
    return od


def test_wrist_reference_is_captured_by_hand_placing_then_calibrated(rt, monkeypatch, testbox, sandbox, tmp_path):
    """rt capture wristref：示范位置的夹取高度拍空的 → 每张"摆瓶子、合爪推正、张开、回到准确抓取位、拍" → 前后左右试挪量出雅可比 → 抬回、停放。"""
    from nexarm_rt import cli

    _upright_wrist_box(sandbox, testbox)
    empty, bottle = _wrist_scenes(tmp_path)
    monkeypatch.setattr(cli, "_confirm", lambda _q: True)
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(empty))
    monkeypatch.setenv("RT_P2_FAKE_WRIST_AFTER_GRIP", str(bottle))          # 合过一次爪之后画面里有瓶子（本人摆进来的）
    monkeypatch.setenv("RT_P2_FAKE_WRIST_SHIFT", J_FAKE + ",0,0")
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1800")                     # 合到 1840 时瓶子在 1800 顶住：落后 40，算夹住
    got = rt("capture", "wristref", "--object", "testbox", "--pose", "upright")
    assert got["ok"] and got["shots_used"] == [1, 2, 3] and got["lifted"], got
    assert np.allclose(got["jacobian"]["J"], [[8, 1], [-1, 9]], atol=0.05) and got["residual_max_px"] < 0.5
    ref = json.loads((sandbox / "lib/objects/testbox/wrist_ref/upright/ref.json").read_text())
    assert ref["wrist_rel"] == -94 and ref["grasp_k"] == 1.0 and [s["hold"]["lead"] for s in ref["shots"]] == [40, 40, 40]
    assert all(len(s["sha256"]) == 64 and len(s["mask_sha256"]) == 64 for s in ref["shots"])
    work = Path(ref["work"])
    sent = [json.loads(line)["words"] for line in (work / "p2" / "commands.jsonl").read_text().splitlines()]
    moves = [w[0] if w[0] != "grip" else f"grip {w[1]}" for w in sent if w[0] not in ("rtstate", "rtsay", "rtsnap")]
    assert moves == ["rtaim", "hover", "descend", *["grip close", "grip open", "rtshift"] * 3, *["rtshift"] * 6, "hover", "park", "rtlocate"], moves
    assert "stand" in got and "stand" in ref                                          # 停放位上用支架相机量一次瓶子（真值），不动机械臂
    assert [w[1:] for w in sent if w[0] == "rtshift"][:1] == [["0", "0"]]            # 合爪张开之后先回到准确的抓取位再拍
    assert all("--wrist-rel" not in w for w in sent)                                  # 开关在 argv 里，不在命令词里
    # 采集用自己的目录：同一天别的采集命令不带这个物体的开关
    assert not (capture_session(sandbox) / "p2" / "adapter.json").exists()


# 假舵机照 2026-12-08 23:19 真机标定时量到的样子（runs/capture/20261208/wristref_toner_upright_231904/p2/commands.jsonl）：
# 肩关节往上走不动（死区 20）、每条命令一开串口往下沉 3；肘往上落后 15；其余几个计数。用同样的开关重放当晚 7 下，读数和真机差几个计数以内。
SERVO_REAL = "4:4,20:0,15:0,5:5,5:5@0,-3,0,0,0"


def _probe_sequence(out, flags):
    """拍参考时的那一串：rtaim → hover → descend → rtshift 0 0 → 前后左右各 ±4 再回来。返回每一下 rtshift 的结果。"""
    assert launch(out, "rtaim", "300", "200", "45", flags=flags)[1]["ok"]
    assert launch(out, "hover", "--quiet", flags=flags)[1]["ok"]
    assert launch(out, "descend", "--quiet", flags=flags)[1]["ok"]
    probe = (*flags, "--shift-step-max", "8", "--shift-total-max", "4")
    got = [launch(out, "rtshift", "0", "0", flags=flags)[1]]
    for d in (("4", "0"), ("-8", "0"), ("4", "0"), ("0", "4"), ("0", "-8"), ("0", "4")):
        got.append(launch(out, "rtshift", *d, flags=probe)[1])
    assert all(g["ok"] for g in got), got
    return got


def test_fake_servo_lags_like_the_real_arm_and_rtshift_reports_command_and_reading(tmp_path):
    """假舵机：读数不再等于指令。rtshift 报这一下的指令、读数和差。
    照项目二的做法（每条命令开串口把目标设成读数，--no-hold）：三次回到同一个指令，肩关节一次比一次低，真机 12-08 当晚就是这样。"""
    pin = ("--wrist-rel", "-94", "--grasp-k", "1.0", "--hover-high", f"--fake-servo={SERVO_REAL}", "--no-hold")
    got = _probe_sequence(tmp_path, pin)
    centres = [g for g in got if g["offset"] == [0.0, 0.0]]
    assert len(centres) == 3 and len({tuple(g["target"]) for g in centres}) == 1            # 指令一模一样
    sh = [g["joints"][1] for g in centres]
    assert sh[0] > sh[1] > sh[2] and sh[0] - sh[2] >= 10, sh                                # 读数一次比一次低
    assert len((tmp_path / "fake_servo_sag.jsonl").read_text().splitlines()) >= 3           # 没到位的关节每开一次串口卸一次力
    for g in got:
        assert g["err"] == [g["joints"][j] - g["target"][j] for j in range(5)]
        assert len(g["before"]) == 5 and len(g["target_before"]) == 5
    assert not (tmp_path / "arm_hold.json").exists()


def test_holding_the_last_command_stops_the_sinking(tmp_path):
    """开串口时保持上一条指令（本人 2026-12-09 同意）：同样的假舵机、同样的一串，一次卸力都没有，肩关节不再一条命令沉一点。
    假舵机只在"目标被设成读数、而原来扛着的目标不在那儿"时下沉：开串口那一下保持了，之后的轨迹还得从保持的指令出发
    （Arm.cmd 跟着改），不然轨迹第一步又把目标拉回读数。后两次回到原处（来的方向一样）读数相同；第一次是从上面下来的，
    差的只是死区（肩关节往下到位、往上十几个计数不动）。每次的决定记在 arm_hold.jsonl。"""
    pin = ("--wrist-rel", "-94", "--grasp-k", "1.0", "--hover-high", f"--fake-servo={SERVO_REAL}")
    got = _probe_sequence(tmp_path, pin)
    assert not (tmp_path / "fake_servo_sag.jsonl").exists(), (tmp_path / "fake_servo_sag.jsonl").read_text()
    sh = [g["joints"][1] for g in got if g["offset"] == [0.0, 0.0]]
    assert sh[1] == sh[2] and sh[0] - sh[2] <= 5, sh
    log = [json.loads(line) for line in (tmp_path / "arm_hold.jsonl").read_text().splitlines()]
    assert log[0]["used"] is False and log[0]["why"] == "no_record"                         # 第一条命令还没有记录：照项目二
    assert all(x["used"] for x in log[1:]) and {x["word"] for x in log} >= {"hover", "descend", "rtshift"}, log
    rec = json.loads((tmp_path / "arm_hold.json").read_text())
    assert rec["word"] == "rtshift" and rec["cmd"][:5] == got[-1]["target"]


def test_hold_falls_back_to_the_reading_when_the_record_is_far_or_old(tmp_path):
    """记录离读数太远（被手推过、断过电）或太旧：照项目二的做法设成读数，不往记录那里跳。"""
    import time

    rec = tmp_path / "arm_hold.json"
    assert launch(tmp_path, "rtstate")[1]["ok"]                                             # 假臂在 park，记下了 park
    park = json.loads(rec.read_text())["cmd"]
    far = [park[0] + 31, *park[1:]]
    rec.write_text(json.dumps(dict(cmd=far, t=time.time(), word="test")))
    assert launch(tmp_path, "rtstate")[1]["joints"][:5] == park[:5]                         # 没往记录那里跳
    near = [park[0] + 20, *park[1:]]
    rec.write_text(json.dumps(dict(cmd=near, t=time.time() - 601, word="test")))
    assert launch(tmp_path, "rtstate")[1]["joints"][:5] == park[:5]
    rec.write_text(json.dumps(dict(cmd=near, t=time.time(), word="test")))
    assert launch(tmp_path, "rtstate")[1]["joints"][:5] == near[:5]                         # 近、新：保持记录里的指令（假串口照指令走）
    log = [json.loads(line) for line in (tmp_path / "arm_hold.jsonl").read_text().splitlines()]
    assert [x["used"] for x in log[-3:]] == [False, False, True] and [x.get("why") for x in log[-3:-1]] == ["too_far", "too_old"]


def test_hold_keeps_a_sagging_arm_up_but_releases_one_pressing_on_something(tmp_path):
    """逐个关节：读数在指令下面（扛着重量往下沉）保持；读数在指令上面超过 3 计数（指尖顶着桌面、瓶盖，舵机在往下顶）
    这个关节照项目二设成读数，把劲卸掉。只看管上下的关节（肩、腕俯仰）。"""
    import time

    rec = tmp_path / "arm_hold.json"
    assert launch(tmp_path, "rtstate")[1]["ok"]
    now = json.loads(rec.read_text())["cmd"]                                                 # 假臂现在的读数
    for dj, sh in ((+12, "cmd"), (-12, "reading"), (-3, "cmd")):
        cmd = [now[0], now[1] + dj, now[2] + 5, *now[3:]]                                    # 肩关节：+ 是往上；肘不管上下，照保持
        rec.write_text(json.dumps(dict(cmd=cmd, t=time.time(), word="test")))
        got = launch(tmp_path, "rtstate")[1]["joints"][:5]
        x = json.loads((tmp_path / "arm_hold.jsonl").read_text().splitlines()[-1])
        assert x["used"] and x["push"]["2"] == -dj and x["released"] == ([2] if sh == "reading" else []), x
        assert got == [now[0], now[1] if sh == "reading" else cmd[1], cmd[2], *cmd[3:5]], (got, cmd, now)
        now = got


def test_hold_does_not_keep_pressing_after_a_descent_lands_on_something(tmp_path):
    """审查找到的情形：下到抓取位时指尖落在东西上（假桌面把肩关节顶在指令上面 12 计数）。之后的命令（rtstate、合爪）开串口时
    肩关节不保持那条压下去的指令，照项目二设成读数；不保持时（--no-hold）也是这样。"""
    pin = ("--wrist-rel", "-94", "--grasp-k", "0.0")
    for mode, extra in (("hold", ()), ("nohold", ("--no-hold",))):
        out = tmp_path / mode
        out.mkdir()
        flags = (*pin, *extra)
        assert launch(out, "rtaim", "300", "200", "45", flags=flags)[1]["ok"]
        assert launch(out, "hover", "--quiet", flags=flags)[1]["ok"]
        tgt = launch(out, "descend", "--quiet", flags=flags)[1]["joints"]
        floor = (*flags, "--fake-shoulder-floor", f"{tgt[1] + 12}@{tgt[0]}")
        assert launch(out, "rtstate", flags=floor)[1]["joints"][1] == tgt[1] + 12
        assert json.loads((out / "fake_pose.json").read_text())[1] == tgt[1] + 12, mode       # 指令跟着读数，不再往下顶
        g = launch(out, "rtgrip", flags=(*floor, "--grip-full"))[1]
        assert g["ok"] and json.loads((out / "fake_pose.json").read_text())[1] == tgt[1] + 12, (mode, g)
        if mode == "hold":
            x = [json.loads(line) for line in (out / "arm_hold.jsonl").read_text().splitlines()]
            assert x[-2]["word"] == "rtstate" and x[-2]["released"] == [2], x[-2]

def _wristref_env(monkeypatch, tmp_path, shift):
    from nexarm_rt import cli

    empty, bottle = _wrist_scenes(tmp_path)
    monkeypatch.setattr(cli, "_confirm", lambda _q: True)
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(empty))
    monkeypatch.setenv("RT_P2_FAKE_WRIST_AFTER_GRIP", str(bottle))
    monkeypatch.setenv("RT_P2_FAKE_WRIST_SHIFT", shift)
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1800")
    return empty, bottle


def test_wrist_reference_calibration_uses_where_the_arm_really_went(rt, monkeypatch, testbox, sandbox, tmp_path):
    """舵机走不到指令（照真机当晚的量级）：按读数算实际挪了多少再拟合，雅可比还是对的；按指令拟合的会偏。
    注意：假画面就是按"读数 → 换成平移 → 乘 J"生成的，和被测代码用的是同一种换算（M 各自独立估），所以这里验的是按读数换算这条路
    接得对（符号、投影、M 的估法），不验真机上关节误差怎么变成画面位移；肩关节离开平面的那部分对画面的影响这里设成 0。"""
    _upright_wrist_box(sandbox, testbox)
    _wristref_env(monkeypatch, tmp_path, J_FAKE + ",0,0")
    monkeypatch.setenv("RT_P2_FAKE_SERVO", SERVO_REAL)
    got = rt("capture", "wristref", "--object", "testbox", "--pose", "upright")
    assert got["ok"], got
    assert np.allclose(got["jacobian"]["J"], [[8, 1], [-1, 9]], atol=0.6), got["jacobian"]
    off = np.abs(np.subtract(got["jacobian_commanded"]["J"], [[8, 1], [-1, 9]])).max()
    assert off > 1.5, got["jacobian_commanded"]                                                  # 把指令当成位置：差得多
    assert got["arm"]["worst_off_plane"]["joint"] == "肩关节" and got["arm"]["worst_off_plane"]["counts"] < -6
    ref = json.loads((sandbox / "lib/objects/testbox/wrist_ref/upright/ref.json").read_text())
    assert ref["jacobian"]["fit_on"] == "actual" and len(ref["jacobian"]["arm"]["actual_ref"]) == 7


def test_wrist_reference_blames_the_arm_when_it_sank_and_the_bottle_when_the_arm_was_fine(rt, monkeypatch, testbox, sandbox, tmp_path):
    """标定对不上时先看读数：肩关节沉下去（不是平移）、画面跟着动 → 报机械臂没走到；机械臂走到了、画面却跳了 → 才说瓶子被碰。"""
    _upright_wrist_box(sandbox, testbox)
    # 和当晚一样只拍 1 张：拍参考时肩关节只差几个计数，标定那几下沉到差 20（拍 3 张时到最后一张已经沉到底，差不多是常数，会被拟合的常数项吃掉）。
    # 每沉 1 计数画面往上 1.2 px（高度变了），平移换算不进去。照项目二原来的做法（开串口把目标设成读数）肩关节一条命令沉一点
    _wristref_env(monkeypatch, tmp_path, J_FAKE + ",0,0,0,-1.2")
    monkeypatch.setenv("RT_P2_FAKE_SERVO", SERVO_REAL)
    monkeypatch.setenv("RT_P2_FAKE_NO_HOLD", "1")
    got = rt("capture", "wristref", "--object", "testbox", "--pose", "upright", "--shots", "1")
    assert not got["ok"] and got.get("lifted"), got
    assert got["error"].startswith("机械臂没走到指令的位置") and "肩关节" in got["error"] and "瓶子被碰" not in got["error"], got["error"]
    assert not (sandbox / "lib/objects/testbox/wrist_ref/upright/ref.json").exists()

    # 同一个假舵机、同一个假画面，开串口时保持上一条指令（2026-12-09 起的默认）：肩关节不再越沉越多，标定过了
    monkeypatch.delenv("RT_P2_FAKE_NO_HOLD")
    got = rt("capture", "wristref", "--object", "testbox", "--pose", "upright", "--shots", "1")
    assert not (Path(got["since_ref"]["photo"]).parents[1] / "p2/fake_servo_sag.jsonl").exists()   # 一次卸力都没有
    # 剩下的是死区：肩关节往下到位、往上十几个计数不动，标定往前那几下肩关节没跟上（偏离平面 7–10 计数），画面跟着偏的那点
    # 被拟合吃进去，J 的一个元素差 2 左右。这个保持治不了（不是越沉越多），闭环对正时一张张照片补得回来
    assert got["ok"] and np.allclose(got["jacobian"]["J"], [[8, 1], [-1, 9]], atol=2.5) and got["jacobian"]["rms_px"] < 3.0, got
    assert min(o[1] for o in got["arm"]["off_plane"]) > -12, got["arm"]
    assert (sandbox / "lib/objects/testbox/wrist_ref/upright/ref.json").exists()

    # 舵机照指令走（读数 = 指令），第 6 次拍手腕（空的、合着、参考、标定起点、标定第 1–2 下）之后瓶子在画面里跳了 12 px：
    # 标定不过，原来那份参考留着（新的没存）
    monkeypatch.delenv("RT_P2_FAKE_SERVO")
    monkeypatch.setenv("RT_P2_FAKE_WRIST_SHIFT", J_FAKE + ",0,0")
    monkeypatch.setenv("RT_P2_FAKE_WRIST_BUMP", "6,12,0")
    got = rt("capture", "wristref", "--object", "testbox", "--pose", "upright", "--shots", "1")
    assert not got["ok"], got
    assert got["error"].startswith("机械臂按读数换算走到了") and "瓶子被碰动了" in got["error"], got["error"]

    # 瓶子在拍完参考之后、标定之前动了（12-08 23:19：语音让转瓶子、随后按了回车不拍）：标定相对起点重拍的那张算，照样过；动了多少记下来
    monkeypatch.setenv("RT_P2_FAKE_WRIST_BUMP", "3,10,0")
    got = rt("capture", "wristref", "--object", "testbox", "--pose", "upright", "--shots", "1")
    assert got["ok"] and got["residual_max_px"] < 0.5, got
    assert np.allclose(got["since_ref"]["e"], [10, 0], atol=0.5), got["since_ref"]


def test_upright_pick_alignment_checks_the_arm_readings_before_blaming_the_image(rt, monkeypatch, testbox, sandbox, tmp_path):
    """对正时每一下都记指令、读数、走了几成。舵机照真机的样子落后：闭环照样对得上。一下平移读数几乎没动：
    报"机械臂没跟上"（align_no_progress，cause = arm_lag），不说雅可比不对、瓶子被碰。"""
    _upright_wrist_box(sandbox, testbox)
    empty, bottle = _wristref_env(monkeypatch, tmp_path, J_FAKE + ",0,0")
    assert rt("capture", "wristref", "--object", "testbox", "--pose", "upright")["ok"]
    monkeypatch.delenv("RT_P2_FAKE_WRIST_AFTER_GRIP")
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(bottle))
    monkeypatch.setenv("RT_P2_FAKE_WRIST_SHIFT", J_FAKE + ",30,-25")

    def pick_detail():
        ev = [json.loads(line) for line in (RunLog.current().dir / "events.jsonl").read_text().splitlines()]
        return next(e["payload"] for e in ev if e["kind"] == "skill_result" and e["payload"]["skill"] == "pick")

    monkeypatch.setenv("RT_P2_FAKE_SERVO", SERVO_REAL)
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(3)]
    pick = pick_detail()
    wa = pick["detail"]["wrist_align"]
    assert pick["status"] == "succeeded" and wa[-1]["aligned"] and len(wa) <= 5, wa
    assert all(len(r["target"]) == 5 and len(r["joints"]) == 6 and r["followed"] is not None for r in wa[:-1]), wa

    # 假舵机落后多少，闭环都在下一张照片里看得到、补得上；要报"没跟上"得是一下平移读数几乎没动（真机肩关节往上走不动那种）
    from nexarm_rt.backends.p2 import P2Backend

    lag = dict(followed=0.1, err=[0, -19, -15, -4, -1])
    why = P2Backend._align_why(lag, 3.2)
    assert why["cause"] == "arm_lag" and why["why"].startswith("机械臂没跟上") and "肩关节读数比指令低 19 计数" in why["why"], why
    why = P2Backend._align_why(dict(followed=0.9, err=[1, -2, 0, 0, 0]), 3.2)
    assert why["cause"] == "image" and "雅可比" in why["why"] and "瓶子被碰动了" in why["why"], why
    assert P2Backend._align_why(None, 3.2) == {"why": "还差 3.2 个基准像素"}


def test_upright_pick_reports_arm_lag_end_to_end_when_a_shift_did_not_move_the_arm(rt, monkeypatch, testbox, sandbox, tmp_path):
    """整条路走一遍：对正时一下平移读数没动（真机肩关节往上走不动那种）、画面也就没变 → align_no_progress，
    原因看的是上一下的读数（rows[-2]），走了 0 成 → cause = arm_lag，说明写进技能结果。"""
    import shutil

    from nexarm_rt.backends import p2 as p2mod

    _upright_wrist_box(sandbox, testbox)
    empty, bottle = _wristref_env(monkeypatch, tmp_path, J_FAKE + ",0,0")
    assert rt("capture", "wristref", "--object", "testbox", "--pose", "upright")["ok"]
    monkeypatch.delenv("RT_P2_FAKE_WRIST_AFTER_GRIP")
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(bottle))
    monkeypatch.setenv("RT_P2_FAKE_WRIST_SHIFT", J_FAKE + ",30,-25")
    orig, first = p2mod.P2Backend._cmd, {}

    def stuck(self, *words, **kw):
        r = orig(self, *words, **kw)
        if words[0] == "rtsnap" and "wrist_align_" in str(words[2]):
            if "img" in first:
                shutil.copy(first["img"], words[2])                  # 机械臂没动，画面也不变
            else:
                first["img"] = str(words[2])
        if words[0] == "rtshift" and r.get("ok") and r.get("before"):
            r = dict(r, joints=[*r["before"][:5], *r["joints"][5:]], err=[r["before"][j] - r["target"][j] for j in range(5)])
        return r

    monkeypatch.setattr(p2mod.P2Backend, "_cmd", stuck)
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(3)]
    assert outs[2]["result"]["reason"] == "align_no_progress", outs[2]
    ev = [json.loads(line) for line in (RunLog.current().dir / "events.jsonl").read_text().splitlines()]
    pick = next(e["payload"] for e in ev if e["kind"] == "skill_result" and e["payload"]["skill"] == "pick")
    d = pick["detail"]
    assert d["cause"] == "arm_lag" and d["followed"] == 0.0 and d["why"].startswith("机械臂没跟上"), d
    assert d["wrist_align"][0]["followed"] == 0.0 and len(d["wrist_align"]) == 2


def _aim_base_box(sandbox, testbox, monkeypatch, tmp_path):
    import yaml

    od = _upright_wrist_box(sandbox, testbox)
    y = yaml.safe_load(od.read_text())
    y["poses"]["upright"]["aim"] = "base"
    od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
    _, bottle = _wristref_env(monkeypatch, tmp_path, J_FAKE + ",0,0")
    return bottle


def test_aiming_at_the_base_point_refuses_when_it_is_out_of_reach_and_falls_back_to_the_centre_only_without_one(
        rt, monkeypatch, testbox, sandbox, tmp_path):
    """瓶底点不在手教覆盖范围里（rtaim 拒绝）：这个目标算够不着，pick 在动之前被门检查拒绝，不退回去瞄中心。
    轮廓算不出瓶底点：瞄中心，记下 aim_used = center / no_base_point。"""
    from nexarm_rt.backends import p2 as p2mod

    bottle = _aim_base_box(sandbox, testbox, monkeypatch, tmp_path)
    assert rt("capture", "wristref", "--object", "testbox", "--pose", "upright")["ok"]
    monkeypatch.delenv("RT_P2_FAKE_WRIST_AFTER_GRIP")
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(bottle))
    orig = p2mod.P2Backend._cmd

    def aim_refused(self, *words, **kw):
        if words[0] == "rtaim":
            return dict(ok=False, error="目标不在手教覆盖范围里")
        return orig(self, *words, **kw)

    monkeypatch.setattr(p2mod.P2Backend, "_cmd", aim_refused)
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(3)]
    assert outs[2]["result"]["status"] == "refused" and outs[2]["result"]["reason"] == "out_of_coverage", outs[2]
    _, sent = p2_words(RunLog.current().dir)
    assert "hover" not in sent and "descend" not in sent, sent
    ad = json.loads((RunLog.current().dir / "p2/adapter.json").read_text())
    assert ad["aim_used"]["at"] == "base" and ad["aim_used"]["ok"] is False, ad["aim_used"]
    rt("run", "stop")

    def no_base(self, *words, **kw):
        r = orig(self, *words, **kw)
        if words[0] == "rtlocate":
            r = {k: v for k, v in r.items() if k != "base_ref"}
        return r

    monkeypatch.setattr(p2mod.P2Backend, "_cmd", no_base)
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(3)]
    assert outs[2]["result"]["status"] == "succeeded", outs[2]
    rows, sent = p2_words(RunLog.current().dir)
    assert "rtaim" not in sent, sent
    loc = next(r["result"] for r in rows if r["words"][0] == "rtlocate")
    hover = next(r["result"] for r in rows if r["words"][0] == "hover")
    assert hover["target_ref"] == loc["center_ref"], hover
    ad = json.loads((RunLog.current().dir / "p2/adapter.json").read_text())
    assert ad["aim_used"] == {"at": "center", "why": "no_base_point"}, ad


def test_wrist_reference_condition_limit_is_8(rt, monkeypatch, testbox, sandbox, tmp_path):
    """条件数上限从 4 放到 8（12-09：真机这一片两个方向本来就差 4–6 倍）：5 左右的过，超过 8 的拒绝、不存。"""
    _upright_wrist_box(sandbox, testbox)
    _wristref_env(monkeypatch, tmp_path, "8,0,0,1.5,0,0")
    got = rt("capture", "wristref", "--object", "testbox", "--pose", "upright", "--shots", "1")
    assert got["ok"] and 4 < got["jacobian"]["cond"] < 8, got["jacobian"]
    ref = sandbox / "lib/objects/testbox/wrist_ref/upright/ref.json"
    before = ref.read_text()
    monkeypatch.setenv("RT_P2_FAKE_WRIST_SHIFT", "10,0,0,1.1,0,0")
    got = rt("capture", "wristref", "--object", "testbox", "--pose", "upright", "--shots", "1")
    assert not got["ok"] and got["error"].startswith("标定结果不可用") and got["jacobian"]["cond"] > 8, got
    assert ref.read_text() == before


def test_wrist_reference_stops_when_the_bottle_left_the_fingers_after_the_reference_shot(rt, monkeypatch, testbox, sandbox, tmp_path):
    """拍完参考、标定之前瓶子被拿走或挪得很远（标定起点那张和参考对不上）：不标定，参考不存。"""
    _upright_wrist_box(sandbox, testbox)
    _wristref_env(monkeypatch, tmp_path, J_FAKE + ",0,0")
    monkeypatch.setenv("RT_P2_FAKE_WRIST_BUMP", "3,400,0")
    got = rt("capture", "wristref", "--object", "testbox", "--pose", "upright", "--shots", "1")
    assert not got["ok"] and got["stopped_at"] == "probe_start" and "对不上" in got["error"], got
    assert got.get("lifted") and not (sandbox / "lib/objects/testbox/wrist_ref/upright/ref.json").exists()


def test_upright_bottle_can_be_aimed_between_the_centre_and_the_base_point(rt, monkeypatch, testbox, sandbox, tmp_path):
    """aim 是 0–1 之间的数（本人 2026-12-09 02:5x 为立着的瓶子定 0.5）：瞄 中心 + k ×（瓶底点 − 中心），悬停、下降都去那里。
    aim 写错了（超出 0–1、不认识的字）：定位时就拒绝，不猜。"""
    import yaml

    od = _upright_wrist_box(sandbox, testbox)
    y = yaml.safe_load(od.read_text())
    y["poses"]["upright"]["aim"] = 0.5
    od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
    _, bottle = _wristref_env(monkeypatch, tmp_path, J_FAKE + ",0,0")
    assert rt("capture", "wristref", "--object", "testbox", "--pose", "upright")["ok"]
    monkeypatch.delenv("RT_P2_FAKE_WRIST_AFTER_GRIP")
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(bottle))

    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(3)]
    assert outs[2]["result"]["status"] == "succeeded", outs[2]
    rows, sent = p2_words(RunLog.current().dir)
    i = sent.index("rtlocate")
    assert sent[i + 1:i + 4] == ["rtaim", "hover", "descend"], sent
    loc = next(r["result"] for r in rows if r["words"][0] == "rtlocate")
    aim = next(r for r in rows if r["words"][0] == "rtaim")
    c, b = loc["center_ref"], loc["base_ref"]
    mid = [round(c[j] + 0.5 * (b[j] - c[j]), 1) for j in range(2)]
    assert [float(v) for v in aim["words"][1:3]] == mid and aim["result"]["target_ref"] == mid, (aim, c, b)
    assert next(r["result"] for r in rows if r["words"][0] == "hover")["target_ref"] == mid
    ad = json.loads((RunLog.current().dir / "p2/adapter.json").read_text())
    assert ad["aim_used"] == {"at": "between", "k": 0.5, "ref": mid, "ok": True, "error": None}, ad["aim_used"]
    ev = [json.loads(line) for line in (RunLog.current().dir / "events.jsonl").read_text().splitlines()]
    pick = next(e["payload"] for e in ev if e["kind"] == "skill_result" and e["payload"]["skill"] == "pick")
    assert pick["detail"]["aim"] == ad["aim_used"], pick["detail"].get("aim")                 # 这次 pick 瞄的点跟着 pick 的结果走
    # 同一个运行目录里后一次定位没有瞄（这里是没找到）：aim_used 清掉，不留上一次的
    from nexarm_rt import library
    from nexarm_rt.backends.p2 import P2Backend

    be = P2Backend(RunLog.current().dir, library.scene("desk_v1"), fake=True)
    front = os.environ["RT_P2_FAKE_FRONT"]
    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(sandbox / "lib/scenes/desk_v1/empty_start.png"))
    assert be.observe("start", ["testbox"]).ok
    ad2 = json.loads((RunLog.current().dir / "p2/adapter.json").read_text())
    assert ad2["look_seq"] == ad["look_seq"] + 1 and ad2["aim_used"] is None, ad2.get("aim_used")
    monkeypatch.setenv("RT_P2_FAKE_FRONT", front)
    rt("run", "stop")

    for bad in (1.5, "top", True):
        y["poses"]["upright"]["aim"] = bad
        od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
        rt("run", "start", "--recipe", "testbox_to_pad")
        outs = [rt("run", "next") for _ in range(2)]
        assert outs[1]["result"]["reason"] == "unsupported_object" and outs[1]["result"]["status"] != "succeeded", (bad, outs[1])
        _, sent = p2_words(RunLog.current().dir)
        assert "rtaim" not in sent and "hover" not in sent, sent
        rt("run", "stop")


def test_wrist_reference_measures_where_the_aim_point_sits_on_the_hand_placed_bottle(rt, monkeypatch, testbox, sandbox, tmp_path):
    """拍完参考、回到停放位、瓶子还没拿走：支架相机定位一次（不动机械臂），算出拍参考时瞄的点在"中心 → 瓶底点"上的位置 k，
    记进输出和 ref.json。定位不到时只记原因，参考照样存。"""
    from nexarm_rt import wristref

    _upright_wrist_box(sandbox, testbox)
    _wristref_env(monkeypatch, tmp_path, J_FAKE + ",0,0")
    got = rt("capture", "wristref", "--object", "testbox", "--pose", "upright", "--shots", "1")
    assert got["ok"] and got["lifted"], got
    st = got["stand"]
    assert st["ok"] and st["pose"] == "upright" and st["base_ref"], st
    loc = json.loads(next(sandbox.rglob("objects/testbox/demo.json")).read_text())["located_px"]
    assert st["target_ref"] == [round(loc["x"], 1), round(loc["y"], 1)]
    assert st == {**st, **wristref.aim_fraction(st["target_ref"], st["center_ref"], st["base_ref"])}
    ref = json.loads((sandbox / "lib/objects/testbox/wrist_ref/upright/ref.json").read_text())
    assert ref["stand"] == st
    rows, sent = p2_words(Path(got["shots"][0]["photo"]).parents[1])
    assert sent[-3:] == ["park", "rtlocate", "rtsay"], sent                                  # 回到停放位以后、叫人拿走瓶子之前

    assert st["calibrated"] is True and np.hypot(*st["since_ref_e"]) < 1, st

    # 拍完参考到标定起点之间瓶子在手腕画面里差了 10 px（> 6）：照样量、数留着，但不当真值（ok False、写明原因），不拿 J 修正目标
    monkeypatch.setenv("RT_P2_FAKE_WRIST_BUMP", "3,10,0")
    got = rt("capture", "wristref", "--object", "testbox", "--pose", "upright", "--shots", "1")
    s2 = got["stand"]
    assert got["ok"] and s2["ok"] is False and "瓶子可能被挪过或转过" in s2["why"] and s2["k"] is not None, s2
    assert s2["target_ref"] == st["target_ref"] and np.allclose(s2["since_ref_e"], [10, 0], atol=0.5), s2
    monkeypatch.delenv("RT_P2_FAKE_WRIST_BUMP")

    # 标定没过（瓶子在标定中被碰）：照样量，ok False
    from nexarm_rt import capture

    class _Be:
        def locate_registered(self, oid, region):
            return dict(ok=True, found=True, pose="upright", center_ref=[10, 10], base_ref=[10, 25], angle_deg=90.0)

    s3 = capture._stand_truth(_Be(), "testbox", "upright", [10, 17.5], since_ref={"e": [0.1, 0.0]}, calibrated=False)
    assert s3["ok"] is False and "标定没过" in s3["why"] and s3["k"] == 0.5, s3
    assert capture._stand_truth(_Be(), "testbox", "upright", [10, 17.5], since_ref={"e": [0.1, 0.0]})["ok"] is True

    # 支架相机里找不到（这里换成空桌面）：只记原因，参考照样存
    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(sandbox / "lib/scenes/desk_v1/empty_start.png"))
    got = rt("capture", "wristref", "--object", "testbox", "--pose", "upright", "--shots", "1")
    assert got["ok"] and got["stand"]["ok"] is False and got["stand"]["why"], got["stand"]
    assert got.get("saved"), got                                                              # 量不到不影响参考存
    assert json.loads((sandbox / "lib/objects/testbox/wrist_ref/upright/ref.json").read_text())["stand"] == got["stand"]

    # 最后"抬回、回停放位"那一问答 N：机械臂还在夹取高度、在支架相机画面里，不量（不发 rtlocate），也不回停放位
    from nexarm_rt import cli

    monkeypatch.setattr(cli, "_confirm", lambda q: "竖直抬回高处" not in q)
    got = rt("capture", "wristref", "--object", "testbox", "--pose", "upright", "--shots", "1")
    assert not got.get("lifted") and "stand" not in got, {k: got.get(k) for k in ("lifted", "stand", "next")}
    _, sent = p2_words(Path(got["shots"][0]["photo"]).parents[1])
    assert sent[-1] != "rtlocate" and "park" not in sent, sent


def test_aim_value_outside_zero_to_one_is_refused_not_guessed():
    from nexarm_rt.backends.p2 import P2Backend

    for bad in (-0.5, 1.5, float("nan"), float("inf"), "top", "0.5", True, False, [0.5]):
        with pytest.raises(ValueError):
            P2Backend.aim_k(bad)
    assert [P2Backend.aim_k(v) for v in (None, "center", 0, 0.5, 1, "base")] == [0.0, 0.0, 0.0, 0.5, 1.0, 1.0]


def test_aim_fraction_puts_the_target_on_the_centre_to_base_line():
    from nexarm_rt import wristref

    assert wristref.aim_fraction([10, 17.5], [10, 10], [10, 25]) == {"k": 0.5, "side_ref_px": 0.0, "base_minus_center_ref_px": 15.0}
    got = wristref.aim_fraction([12, 10], [10, 10], [10, 25])
    assert got["k"] == 0.0 and got["side_ref_px"] == -2.0
    with pytest.raises(ValueError):
        wristref.aim_fraction([1, 1], [10, 10], [10, 10])


def test_upright_bottle_is_aimed_at_its_base_point_not_the_blob_centre(rt, monkeypatch, testbox, sandbox, tmp_path):
    """aim: base（本人 2026-12-09 为立着的瓶子定）：定位之后把项目二的目标换成瓶底点（rtaim），悬停、下降都去那里。不改的物体照旧瞄中心。"""
    import yaml

    od = _upright_wrist_box(sandbox, testbox)
    y = yaml.safe_load(od.read_text())
    y["poses"]["upright"]["aim"] = "base"
    od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
    _, bottle = _wristref_env(monkeypatch, tmp_path, J_FAKE + ",0,0")
    assert rt("capture", "wristref", "--object", "testbox", "--pose", "upright")["ok"]
    monkeypatch.delenv("RT_P2_FAKE_WRIST_AFTER_GRIP")
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(bottle))

    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(3)]
    assert outs[2]["result"]["status"] == "succeeded", outs[2]
    rows, sent = p2_words(RunLog.current().dir)
    i = sent.index("rtlocate")
    assert sent[i + 1:i + 4] == ["rtaim", "hover", "descend"], sent
    loc = next(r["result"] for r in rows if r["words"][0] == "rtlocate")
    aim = next(r for r in rows if r["words"][0] == "rtaim")
    base = loc["base_ref"]
    assert base and [float(v) for v in aim["words"][1:3]] == base and aim["result"]["target_ref"] == base
    assert np.hypot(base[0] - loc["center_ref"][0], base[1] - loc["center_ref"][1]) > 3        # 瓶底点和中心确实不是一个点
    hover = next(r["result"] for r in rows if r["words"][0] == "hover")
    assert hover["target_ref"] == base, hover
    ev = [json.loads(line) for line in (RunLog.current().dir / "events.jsonl").read_text().splitlines()]
    obs = [json.loads(line) for line in (RunLog.current().dir / "observations.jsonl").read_text().splitlines()]
    assert obs[-1]["extra"]["aim"] == {"at": "base", "k": 1.0, "ref": base, "ok": True, "error": None}, obs[-1]
    pk = next(e["payload"] for e in ev if e["kind"] == "skill_result" and e["payload"]["skill"] == "pick")
    assert pk["detail"]["aim"] == obs[-1]["extra"]["aim"], pk["detail"].get("aim")          # 定位时瞄的点跟着这次 pick 的结果走


def capture_session(sandbox):
    from nexarm_rt import capture

    return capture.session()


def test_upright_pick_aligns_by_the_wrist_reference_at_grasp_height_then_closes(rt, monkeypatch, testbox, sandbox, tmp_path):
    """立着：抬高悬停 → 降到示范高度（一次）→ 手腕相机拍、和参考比、平移，直到对正 → 合爪。全程手腕固定 底座 − 94。
    没有参考画面：动之前拒绝。画面里认不出瓶子：不挪，抬回悬停再回 park。挪了反而更远：停。"""
    from nexarm_rt import cli

    od = _upright_wrist_box(sandbox, testbox)
    empty, bottle = _wrist_scenes(tmp_path)
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1800")

    # 没有参考画面：pick 在动之前拒绝
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(bottle))
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(3)]
    assert outs[2]["result"]["status"] == "refused" and outs[2]["result"]["reason"] == "wrist_ref_missing", outs[2]
    rows, sent = p2_words(RunLog.current().dir)
    assert sent[-1] == "rtlocate"

    monkeypatch.setattr(cli, "_confirm", lambda _q: True)
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(empty))
    monkeypatch.setenv("RT_P2_FAKE_WRIST_AFTER_GRIP", str(bottle))
    monkeypatch.setenv("RT_P2_FAKE_WRIST_SHIFT", J_FAKE + ",0,0")
    assert rt("capture", "wristref", "--object", "testbox", "--pose", "upright")["ok"]
    monkeypatch.delenv("RT_P2_FAKE_WRIST_AFTER_GRIP")

    # 参考照片被换过（不进 git，看不出来）：和 ref.json 的哈希对不上，动之前拒绝
    ref1 = sandbox / "lib/objects/testbox/wrist_ref/upright/ref_1.png"
    keep = ref1.read_bytes()
    ref1.write_bytes(keep + b"\0")
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(bottle))
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(3)]
    assert outs[2]["result"]["reason"] == "wrist_ref_missing", outs[2]
    ref1.write_bytes(keep)

    # 瓶子在画面里偏了 (30, −25) 像素：挪一次就对正，再合爪、搬走
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(bottle))
    monkeypatch.setenv("RT_P2_FAKE_WRIST_SHIFT", J_FAKE + ",30,-25")
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(4)]
    assert [o["result"]["status"] for o in outs] == ["succeeded"] * 4, outs
    rows, sent = p2_words(RunLog.current().dir)
    i = sent.index("rtlocate")
    assert sent[i + 1:] == ["hover", "descend", "rtsnap", "rtshift", "rtsnap", "grip", "carry"], sent
    assert "pick" not in sent and "rtguard" not in sent
    for w in ("hover", "descend", "rtshift"):
        j = next(r["result"]["joints"] for r in rows if r["words"][0] == w)
        assert j[4] - j[0] == -94, (w, j)
    ev = [json.loads(line) for line in (RunLog.current().dir / "events.jsonl").read_text().splitlines()]
    pick = next(e["payload"] for e in ev if e["kind"] == "skill_result" and e["payload"]["skill"] == "pick")
    wa = pick["detail"]["wrist_align"]
    assert len(wa) == 2 and wa[1]["aligned"] and np.allclose(wa[0]["step_ref"], [-4.04, 2.33], atol=0.05), wa
    assert pick["detail"]["align"] == "wrist_ref" and pick["detail"]["align_calls"] == 1 and pick["claims"]["object_in_gripper"] is True
    assert len([p for p in pick["evidence"]["images"] if "wrist_align" in p]) == 2

    # 画面里认不出瓶子（分数低）：不挪，抬回悬停再回 park
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(empty))
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(3)]
    assert outs[2]["result"]["reason"] == "align_low_confidence", outs[2]
    rows, sent = p2_words(RunLog.current().dir)
    i = sent.index("rtlocate")
    assert sent[i + 1:i + 6] == ["hover", "descend", "rtsnap", "hover", "park"], sent

    # 假世界里挪的方向和标定的相反：挪了一次更远了就停
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(bottle))
    monkeypatch.setenv("RT_P2_FAKE_WRIST_SHIFT", "-8,-1,1,-9,30,-25")
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(3)]
    assert outs[2].get("result", {}).get("reason") == "align_no_progress", outs
    rows, sent = p2_words(RunLog.current().dir)
    i = sent.index("rtlocate")
    assert sent[i + 1:i + 8] == ["hover", "descend", "rtsnap", "rtshift", "rtsnap", "hover", "park"], sent
    assert od.exists()


def test_a_stale_empty_photo_stops_the_run_before_locating(rt, monkeypatch, testbox, sandbox):
    """空桌面照片和它的记录对不上（被换过）：不做差、不找物体，定位报 empty_photo_stale，停下等人（配方不许改成自动处理）。"""
    img = sandbox / "lib/scenes/desk_v1/empty_start.png"
    img.write_bytes(img.read_bytes() + b"\0")
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(2)]
    assert outs[1]["result"]["reason"] == "empty_photo_stale" and outs[1]["phase"] == "needs_operator", outs[1]
    rows, sent = p2_words(RunLog.current().dir)
    assert "rtlocate" not in sent
    ev = [json.loads(line) for line in (RunLog.current().dir / "events.jsonl").read_text().splitlines()]
    loc = next(e["payload"] for e in ev if e["kind"] == "skill_result" and e["payload"]["skill"] == "locate")
    assert "不是同一张" in loc["detail"]["error"]


def test_upright_pick_with_alignment_observe_only_closes_without_shifting_or_refusing(rt, monkeypatch, testbox, sandbox, tmp_path):
    """align.act: false（本人 2026-12-09 03:5x 取消了对正判定）：降到示范高度以后拍一张、和参考比、记下来，不挪、不拒绝，直接合爪。
    瓶子偏得再多（要挪的超过一步上限）、画面里认不出、没有参考画面，都照样合爪；下去只有一次，中间不抬回悬停。"""
    import shutil

    import yaml

    od = _upright_wrist_box(sandbox, testbox)
    y = yaml.safe_load(od.read_text())
    y["poses"]["upright"]["align"]["act"] = False
    od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
    empty, bottle = _wristref_env(monkeypatch, tmp_path, J_FAKE + ",0,0")
    assert rt("capture", "wristref", "--object", "testbox", "--pose", "upright")["ok"]
    monkeypatch.delenv("RT_P2_FAKE_WRIST_AFTER_GRIP")

    def pick_once(wrist_img):
        monkeypatch.setenv("RT_P2_FAKE_WRIST", str(wrist_img))
        rt("run", "start", "--recipe", "testbox_to_pad")
        [rt("run", "next") for _ in range(3)]
        ev = [json.loads(line) for line in (RunLog.current().dir / "events.jsonl").read_text().splitlines()]
        pick = next(e["payload"] for e in ev if e["kind"] == "skill_result" and e["payload"]["skill"] == "pick")
        _, sent = p2_words(RunLog.current().dir)
        rt("run", "stop")
        i = sent.index("descend")
        return pick, sent, sent[i:sent.index("grip", i) + 1]

    # 偏很多：对正会要挪超过一步上限 12（act: true 时会挪、会被拒），这里一下不挪就合爪
    monkeypatch.setenv("RT_P2_FAKE_WRIST_SHIFT", J_FAKE + ",100,-90")
    pick, sent, seg = pick_once(bottle)
    wa = pick["detail"]["wrist_align"]
    assert pick["status"] == "succeeded" and "rtshift" not in sent, (pick["status"], sent)
    assert seg == ["descend", "rtsnap", "grip"] and sent.count("descend") == 1, seg
    assert len(wa) == 1 and wa[0]["acted"] is False and wa[0]["score"] is not None and np.hypot(*wa[0]["need_ref"]) > 12, wa

    # 画面里认不出瓶子（空画面）：照样合爪，分数记下来
    pick, sent, seg = pick_once(empty)
    assert pick["status"] == "succeeded" and seg == ["descend", "rtsnap", "grip"], (pick, seg)

    # 没有参考画面：只拍不比，照样合爪（act: true 时 pick 动之前就拒绝 wrist_ref_missing）
    shutil.rmtree(sandbox / "lib/objects/testbox/wrist_ref/upright")
    pick, sent, seg = pick_once(bottle)
    wa = pick["detail"]["wrist_align"]
    assert pick["status"] == "succeeded" and seg == ["descend", "rtsnap", "grip"] and "参考" in wa[0]["error"], (pick, wa)


def test_hover_extra_from_the_object_library_raises_only_the_approach(rt, monkeypatch, testbox, sandbox, tmp_path):
    """物体库 hover_extra_k（立着的瓶子 1.0）：同一个目标，悬停高 1.0 个 UP，夹取位不变，下去还是一次。
    写在没有 hover: high 的摆法上是物体库写错了：启动器拒绝，机械臂不动，不悄悄当成没写。"""
    import yaml

    od = _upright_wrist_box(sandbox, testbox)
    _wristref_env(monkeypatch, tmp_path, J_FAKE + ",0,0")
    up = np.array([0, 102, 5, 88, 0])

    def pick_with(**upright):
        y = yaml.safe_load(od.read_text())
        y["poses"]["upright"]["align"]["act"] = False
        y["poses"]["upright"].pop("hover_extra_k", None)
        y["poses"]["upright"].update(upright)
        od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
        rt("run", "start", "--recipe", "testbox_to_pad")
        outs = [rt("run", "next") for _ in range(3)]
        rows, sent = p2_words(RunLog.current().dir)
        ad = json.loads((RunLog.current().dir / "p2" / "adapter.json").read_text())
        ev = [json.loads(line) for line in (RunLog.current().dir / "events.jsonl").read_text().splitlines()]
        ad["_tried"] = next(e["payload"] for e in ev if e["kind"] == "skill_result" and e["payload"]["skill"] == "pick")["detail"]["tried"]
        rt("run", "stop")
        res = {r["words"][0]: r["result"] for r in rows if r["words"][0] in ("hover", "descend")}
        return outs, sent, res, ad

    _, sent0, r0, ad0 = pick_with()
    outs, sent1, r1, ad1 = pick_with(hover_extra_k=1.0)
    assert ad0["hover_extra"] is None and ad1["hover_extra"] == 1.0
    assert [t["hover_extra"] for t in ad1["_tried"]] == [1.0] and [t["hover_extra"] for t in ad0["_tried"]] == [None]     # 抓取记录里分得出是哪种下法
    assert outs[2]["result"]["status"] == "succeeded" and sent1.count("descend") == 1 and "rtshift" not in sent1, (outs[2], sent1)
    h0, h1 = np.array(r0["hover"]["joints"][:5]), np.array(r1["hover"]["joints"][:5])
    assert np.abs(h1 - (h0 + up)).max() <= 3, (h0, h1)
    assert np.abs(np.subtract(r1["descend"]["joints"][:5], r0["descend"]["joints"][:5])).max() <= 3

    # 物体库写错了：定位那一步就报 unsupported_object（和 aim 写错一样），不写进 adapter.json、机械臂不动
    def locate_with(upright=None, lying=None):
        y = yaml.safe_load(od.read_text())
        for name, extra in (("upright", upright), ("lying", lying)):
            y["poses"][name].pop("hover_extra_k", None)
            y["poses"][name].update(extra or {})
        od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
        rt("run", "start", "--recipe", "testbox_to_pad")
        [rt("run", "next") for _ in range(2)]
        ev = [json.loads(line) for line in (RunLog.current().dir / "events.jsonl").read_text().splitlines()]
        loc = next(e["payload"] for e in ev if e["kind"] == "skill_result" and e["payload"]["skill"] == "locate")
        _, sent = p2_words(RunLog.current().dir)
        f = RunLog.current().dir / "p2" / "adapter.json"
        ad = json.loads(f.read_text()) if f.exists() else {}
        rt("run", "stop")
        return loc, sent, ad

    def refused(loc, sent, ad, why):
        assert loc["reason"] == "unsupported_object" and why in loc["detail"]["error"], loc
        assert not {"hover", "descend", "pick", "grip"} & set(sent) and ad.get("hover_extra") is None, (sent, ad.get("hover_extra"))

    for bad in ("1.0", True, 1.5, -0.1, float("nan"), [1.0]):
        refused(*locate_with(upright={"hover_extra_k": bad}), "hover_extra_k")
    # 夹空后换的那种抓法（retry）里写错，也在定位时就拒绝
    retry = {"grasp": {"mode": "hover"}, "grip": {"mode": "limited", "pin": True}, "place": {"at": "hover"}, "hover_extra_k": "abc"}
    refused(*locate_with(upright={"hover_extra_k": 1.0, "retry": retry}), "hover_extra_k")
    # 写在没抬高悬停的摆法上：认成"躺着"（它不抬高悬停）时拒绝
    refused(*locate_with(upright={"hover": "normal"}, lying={"hover_extra_k": 1.0}), "hover: high")
    # 拍手腕参考也是同一个检查：写错的数不写进它的 adapter.json，一条命令都不发
    y = yaml.safe_load(od.read_text())
    y["poses"]["upright"].update(hover="high", hover_extra_k="1.0")
    y["poses"]["lying"].pop("hover_extra_k", None)
    od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
    got = rt("capture", "wristref", "--object", "testbox", "--pose", "upright")
    assert not got["ok"] and "hover_extra_k" in got["error"], got
    assert not list((sandbox / "runs").rglob("wristref_testbox_upright_*/p2/commands.jsonl")), "拍参考不该发出任何命令"
    # 启动器自己也拒绝（万一绕过定位直接给了）
    monkeypatch.setenv("RT_BACKEND", "p2fake")
    from nexarm_rt import capture, library

    be = capture.backend(library.scene("desk_v1"))
    r = be._cmd("look", flags=("--hover-extra=1.0",))
    assert not r["ok"] and r.get("refused_by") == "rt_launcher" and "--hover-high" in r["error"], r


def test_shift_step_sent_to_the_launcher_never_exceeds_the_step_limit():
    """限到 12 以后四舍五入会多出一点点（2026-12-09 03:49 两次 (−11.1, 4.56) = 12.0002，启动器拒绝，没合爪就抬回去了）。往零截就不会。"""
    from nexarm_rt import wristref

    assert np.hypot(*[round(v, 2) for v in wristref.limit_step([-12.8, 5.26], 12)]) > 12            # 原来的做法：超了
    sent = wristref.step_to_send([-12.8, 5.26], 12)
    assert np.hypot(*sent) <= 12 and np.allclose(sent, wristref.limit_step([-12.8, 5.26], 12), atol=0.011), sent
    for a in np.linspace(0, 2 * np.pi, 3601):
        for n in (12.0, 12.004, 30.0, 100.0):
            sent = wristref.step_to_send([n * np.cos(a), n * np.sin(a)], 12)
            assert np.hypot(*sent) <= 12 and all(round(v, 2) == v for v in sent), (a, n, sent)
    assert wristref.step_to_send([3.456, -1.234], 12) == [3.45, -1.23]                                # 没到上限只截小数



def test_near_park_walks_the_last_stretch_slowly_and_refuses_everything_else(rt, monkeypatch, sandbox):
    """本人 2026-12-10 03:1x："就不能通过命令回到起始状态吗"，选了"写，500 计数以内"。真机 03:09 手扳回来的姿态
    [1211, 1834, 2267, 2762, 1839] 离停放位最多差 314（腕旋转），项目二的 recover / park 都认不出、不动。
    rt capture park：五个关节都在 500 以内就按关节直线慢速走过去，走完按读数报；太远、读数在软限位外、夹爪合着、
    确认之后被动过、move 不带确认时的读数，都在动之前拒绝；项目二认得的桌面附近的姿态（例如放置垫的夹取位）交给 recover（它先抬高）；
    走不到就照实报，不记成 park。"""
    from nexarm_rt import capture, library
    from nexarm_rt.backends.p2_launch import NEAR_PARK_GRIP_BELOW, NEAR_PARK_MOVED_TOL, NEAR_PARK_TOL, NEAR_PARK_V

    assert NEAR_PARK_TOL == 500 and NEAR_PARK_V == 100.0          # 500 是本人定的；100 计数/秒是第一次上真机的慢速，要改先说
    assert NEAR_PARK_GRIP_BELOW == 250
    monkeypatch.setenv("RT_BACKEND", "p2fake")
    be = capture.backend(library.scene("desk_v1"))
    be.out.mkdir(parents=True, exist_ok=True)
    park = [int(v) for v in config.machine()["p2"]["park"]["joints"]]
    pose_file = be.out / "fake_pose.json"

    def at(p5, grip=1199):
        pose_file.write_text(json.dumps([*p5, grip]))

    def now():
        return json.loads(pose_file.read_text())

    # 1. plan：只读一次，说清每个关节差多少、要几秒，不动
    real = [1211, 1834, 2267, 2762, 1839]
    at(real)
    assert be._cmd("rtstate")["pose_kind"] is None                   # 项目二认不出：它的 recover / park 不会动
    plan = be.near_park()
    assert plan["ok"] and plan["would_move"] and plan["max_diff"] == 314, plan
    assert plan["diff"] == [park[j] - real[j] for j in range(5)] and plan["joints"][:5] == real and plan["park"] == park
    assert plan["seconds"] == round(314 / NEAR_PARK_V, 1)
    assert now()[:5] == real

    # 2. move：每一条指令都在"读数 → 停放位"这条关节直线上，每个周期（50 Hz）不超过 2 计数（100 计数/秒），夹爪不动；
    #    走完按读数在停放位，项目二的记录改成 park、扔掉合爪指令
    state = be.out / "agent_runs" / "state.json"
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps({"phase": "hover", "grip_cmd": 1199}))      # 合爪指令要和夹爪读数差不多（否则项目二开串口时会照它把夹爪合上）
    log = sandbox / "near.log"
    r = be._cmd("rtnearpark", "move", ",".join(map(str, real)), env={"AGENT_JOINT_LOG": str(log)})
    assert r["ok"] and r["at"] == "park" and r["moved"] and r["joints"][:5] == park and r["park_distance"] == 0, r
    assert json.loads(state.read_text()) == {"phase": "park"}
    w = _joint_writes(log)
    assert (w[:, 5] == 1199).all()
    a, b = np.array(real, float), np.array(park, float)
    t = (w[:, 4] - a[4]) / (b[4] - a[4])                                  # 腕旋转动得最多：按它算走到了哪
    assert (t >= -1e-9).all() and (t <= 1 + 1e-9).all() and (np.diff(t) >= -1e-9).all()
    assert np.abs(w[:, :5] - (a + t[:, None] * (b - a))).max() <= 1
    assert np.abs(np.diff(w[:, :5], axis=0)).max() <= 2 and len(w) >= int(314 / 100 * 50)
    assert w[-1, :5].tolist() == park
    assert be._cmd("rtstate")["pose_kind"] == "park"

    # 3. 已经在停放位：plan 说不用走，move 不动、照样报到了
    plan = be.near_park()
    assert plan["ok"] and plan["would_move"] is False and plan["seconds"] == 0.0, plan
    r = be._cmd("rtnearpark", "move", ",".join(map(str, park)))
    assert r["ok"] and r["moved"] is False and r["park_distance"] == 0, r

    # 4. 拒绝，都在动之前（读数前后不变）
    pad1 = json.loads((ROOT / "agent/calibration/pad_points.jsonl").read_text().splitlines()[0])
    cases = [
        ([*park[:4], park[4] + NEAR_PARK_TOL + 1], 1199, "plan", None, "太远"),
        ([2038, 1842, 1304, 1972, 2105], 1199, "plan", None, "软限位"),          # 真机 12-09 19:55 的姿态：肘 1304 在限位 1320 下面
        (real, 1190 - NEAR_PARK_GRIP_BELOW - 1, "plan", None, "夹爪 939（软限位"),   # 夹爪比张开那头的限位低太多（多半是坏读数）：不带回去，拒绝
        (real, 2150, "plan", None, "夹爪 2150（软限位"),                          # 夹爪超过合爪那头的限位
        (real, 1700, "plan", None, "没张开"),
        ([int(v) for v in pad1["grasp"][:5]], 1199, "plan", None, "rt capture recover"),     # 放置垫的夹取位：离停放位不到 500，但要先抬高
        ([int(v) for v in pad1["grasp"][:5]], 1199, "move", [int(v) for v in pad1["grasp"][:5]], "rt capture recover"),
        (real, 1199, "move", [real[0], real[1] + NEAR_PARK_MOVED_TOL + 1, *real[2:]], "被动过"),
        ([park[0], park[1], park[2], 3100, park[4]], 1199, "plan", None, "腕俯仰 3100（软限位"),    # 离停放位 276，但超过腕俯仰上限 3078
        ([park[0], 2100, park[2], park[3], park[4]], 1199, "plan", None, "肩 2100（软限位"),       # 离停放位 420，但超过肩上限 2080
        (real, 1199, "move", None, "先跑 plan"),
        (real, 1199, "move", [1, 2, 3], "5 个整数"),
        (real, 1199, "go", None, "plan"),
    ]
    for pose, grip, mode, seen, why in cases:
        at(pose, grip)
        words = ["rtnearpark", mode, *([",".join(map(str, seen))] if seen else [])]
        r = be._cmd(*words)
        assert not r["ok"] and why in r["error"] and r.get("would_move", False) is False, (words, r)
        assert now() == [*pose, grip], words
    at([*park[:4], park[4] + NEAR_PARK_TOL])                                # 正好 500：肯走
    assert be.near_park()["would_move"]

    # 4b. 夹爪比张开那头的软限位低一点（上电后读到过 1033）：不拒绝，说出来，走的时候一起慢慢带回 1190；已经在停放位、只有夹爪低，也走这一下
    at(real, 1033)
    plan = be.near_park()
    assert plan["ok"] and plan["would_move"] and plan["gripper"] == 1033 and plan["gripper_to"] == 1190 and "1033" in plan["gripper_note"], plan
    assert plan["seconds"] == round(314 / NEAR_PARK_V, 1) and now() == [*real, 1033]
    low_log = sandbox / "near_low.log"
    r = be._cmd("rtnearpark", "move", ",".join(map(str, real)), env={"AGENT_JOINT_LOG": str(low_log)})
    assert r["ok"] and r["at"] == "park" and now() == [*park, 1190], r
    g = _joint_writes(low_log)[:, 5]
    assert g[0] >= 1033 and g[-1] == 1190 and (np.diff(g) >= 0).all() and np.diff(g).max() <= 2          # 夹爪也是每周期最多 2 计数
    at(park, 1100)
    plan = be.near_park()
    # 手臂不用动、只有夹爪要带回去：项目二的 move 只按前 5 个关节算时间（最少 0.4 秒），夹爪这 90 计数就是 0.4 秒走完的。
    # 原来这里报 0.9 秒（按 100 计数/秒算的），和实际不符（2026-12-10 审查）；动作没改，报的数改成实际的
    assert plan["ok"] and plan["would_move"] and plan["max_diff"] == 0 and plan["seconds"] == 0.4 and "0.4 秒" in plan["gripper_note"], plan
    r = be._cmd("rtnearpark", "move", ",".join(map(str, park)))
    assert r["ok"] and r["moved"] and now() == [*park, 1190], r
    at([*park[:4], park[4] + NEAR_PARK_TOL], 1190 - NEAR_PARK_GRIP_BELOW)   # 正好低 250：还肯带；时间按动得最多的那个算
    assert be.near_park()["seconds"] == round(NEAR_PARK_TOL / NEAR_PARK_V, 1)

    # 5. 走不到（腕旋转往小走有 150 计数死区）：项目二的到位检查报故障，照实报；项目二的记录不改成 park
    at(real)
    state = be.out / "agent_runs" / "state.json"
    state.write_text(json.dumps({"phase": "hover"}))
    monkeypatch.setenv("RT_P2_FAKE_SERVO", "0:0,0:0,0:0,0:0,0:150@0,0,0,0,0")
    r = be._cmd("rtnearpark", "move", ",".join(map(str, real)))
    assert not r["ok"] and r["fault"] == "arrival" and r["miss"] == 150, r
    monkeypatch.delenv("RT_P2_FAKE_SERVO")
    assert json.loads(state.read_text())["phase"] == "hover"
    assert be._cmd("rtstate")["pose_kind"] is None

    # 6. 命令行：--dry-run 只读；问的时候说清路线，不同意不动，同意才走；真机上不带 --allow-motion 在碰硬件之前就拒绝，--dry-run 也要硬件开关
    from nexarm_rt import cli

    at(real)
    out = rt("capture", "park", "--dry-run")
    assert out["ok"] and out["dry_run"] and out["would_move"] and now()[:5] == real, out
    asked = []
    monkeypatch.setattr(cli, "_confirm", lambda q: asked.append(q) or False)
    out = rt("capture", "park")
    assert not out["ok"] and "没有同意" in out["error"] and now()[:5] == real, out
    assert str(real) in asked[0] and str(park) in asked[0] and f"{314 / NEAR_PARK_V:.1f} 秒" in asked[0], asked
    monkeypatch.setattr(cli, "_confirm", lambda _q: True)
    out = rt("capture", "park")
    assert out["ok"] and out["at"] == "park" and now()[:5] == park, out
    asked.clear()
    monkeypatch.setattr(cli, "_confirm", lambda q: asked.append(q) or True)
    out = rt("capture", "park")                                         # 已经在停放位：不问、不走
    assert out["ok"] and out["would_move"] is False and asked == [], out
    at([real[0], real[1] + NEAR_PARK_MOVED_TOL, *real[2:]])              # 确认之后被挪了正好 30：还肯走
    r = be._cmd("rtnearpark", "move", ",".join(map(str, real)))
    assert r["ok"] and r["at"] == "park", r
    for action in ("recover", "view", "touch"):                       # --dry-run 只有 park 认：别的动作加了也会动，所以不收
        with pytest.raises(SystemExit, match="--dry-run"):
            rt("capture", action, "--dry-run", "--region", "start")
    monkeypatch.setenv("RT_BACKEND", "p2")
    with pytest.raises(SystemExit, match="allow-motion"):
        rt("capture", "park")
    with pytest.raises(SystemExit, match="RT_ALLOW_HARDWARE"):
        rt("capture", "park", "--dry-run")


def test_near_park_cli_says_it_may_have_moved_when_interrupted(monkeypatch, capsys):
    """走到一半被 Ctrl-C 打断：命令行打印一行"可能动过，先看姿态"，退出码 130，不是一屏回溯。问的那句话里带上夹爪要被带回去的说明。"""
    from nexarm_rt import cli
    from nexarm_rt.backends.p2 import P2Backend

    plan = dict(ok=True, would_move=True, joints=[1211, 1834, 2267, 2762, 1839, 1033], park=[1192, 1680, 2485, 2824, 1525], deg=[0.0] * 5, max_diff=314,
                seconds=3.1, gripper_note="夹爪读数 1033 比张开那头的软限位 1190 低 157 计数，走的时候一起带回 1190")

    def near_park(self, seen=None):
        if seen is None:
            return plan
        raise KeyboardInterrupt

    asked = []
    monkeypatch.setenv("RT_BACKEND", "p2fake")
    monkeypatch.setattr(P2Backend, "near_park", near_park)
    monkeypatch.setattr(cli, "_confirm", lambda q: asked.append(q) or True)
    with pytest.raises(SystemExit) as e:
        cli.main(["capture", "park"])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert e.value.code == 130 and out["ok"] is False and out["moved"] == "unknown" and "rt capture state" in out["error"], out
    assert "带回 1190" in asked[0] and asked[0].endswith("可以动吗？")


def test_near_park_tells_the_truth_when_the_read_back_disagrees_or_fails():
    """假串口读数总是等于指令，走不到、读不到的分支在假模式里到不了：用一个替身 robot 模块直接调 rtnearpark。
    走完读回来不在停放位 → 报失败、报读回来的数、不改项目二的记录；走了一半读不到 / 被打断 → 说"动过、现在停在哪不知道"；
    还没走就读不到 → 说没动；成功时报的是读回来的数，不是目标。"""
    import types

    from nexarm_rt.backends.p2_launch import NEAR_PARK_V, rtnearpark

    park = [1192, 1680, 2485, 2824, 1525]
    real = [1211, 1834, 2267, 2762, 1839, 1199]

    def stub(reads):
        rec = dict(out=[], saved=[], moves=[])

        class MotionFault(RuntimeError):
            pass

        class Arm:
            def __init__(self):
                self.cmd = list(real)

            def read(self):
                r = reads.pop(0)
                if isinstance(r, BaseException):
                    raise r
                return list(r)

            def move(self, target, v):
                rec["moves"].append((list(target), v))
                self.cmd = list(target)

            def close(self):
                pass

        def classify_pose(p, st=None):
            d = max(abs(p[i] - park[i]) for i in range(5))
            return ("park" if d <= 100 else None), float(d), "PARK"

        robot = types.SimpleNamespace(
            PARK=[*park, 1198], PARK_TOL=100, MotionFault=MotionFault, Arm=Arm, classify_pose=classify_pose,
            LIMITS=np.array([[1142, 2700], [1400, 2080], [1320, 2880], [1860, 3078], [1018, 3078], [1190, 2100]]),
            load_state=lambda: {"phase": "hover"}, save_state=rec["saved"].append, out=lambda **kw: rec["out"].append(kw),
            _gripper_closed=lambda p: p[5] > 1238)
        return robot, rec

    seen = ",".join(map(str, real[:5]))
    short = [1192, 1680, 2485, 2824, 1680, 1199]                        # 腕旋转差 155：不算到了
    robot, rec = stub([real, short])
    rtnearpark(robot, "move", seen)
    r = rec["out"][-1]
    assert not r["ok"] and r["joints"] == short and r["park_distance"] == 155 and rec["saved"] == [], r
    assert rec["moves"] == [([*park, 1199], NEAR_PARK_V)]

    robot, rec = stub([real, RuntimeError("读不到可信的从臂位置（连续两次读数对不上）")])
    rtnearpark(robot, "move", seen)
    r = rec["out"][-1]
    assert not r["ok"] and r["moved"] == "unknown" and "rt capture state" in r["error"] and rec["saved"] == [], r

    robot, rec = stub([RuntimeError("读不到可信的从臂位置（连续两次读数对不上）")])
    rtnearpark(robot, "move", seen)
    r = rec["out"][-1]
    assert not r["ok"] and r["moved"] is False and rec["moves"] == [] and rec["saved"] == [], r

    robot, rec = stub([real, KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        rtnearpark(robot, "move", seen)
    assert rec["out"][-1]["moved"] == "unknown" and rec["saved"] == []

    close = [1194, 1678, 2483, 2826, 1527, 1199]
    robot, rec = stub([real, close])
    rtnearpark(robot, "move", seen)
    r = rec["out"][-1]
    assert r["ok"] and r["joints"] == close and r["park_distance"] == 2 and rec["saved"] == [{"phase": "park"}], r


# ---- 落点修正（2026-12-12）：立着的瓶子、杯子沿合爪方向抵消项目二手教表的开环落点误差 ----
LANDING_FIELD = config.REPO / "libraries/scenes/desk_v1/landing_field.json"
# 立着的瓶子在启动器上的开关（物体库 toner 的数）：抬高悬停再加 1.0 个 UP、手腕 底座 − 94、示范高度、合到示范指令
BOTTLE_FLAGS = ("--hover-high", "--hover-extra=1.0", "--wrist-rel", "-94", "--grasp-k", "1.77", "--grip-cap", "2074", "--fake-grip-stop", "1900")


def _fake_state(out: Path) -> dict:
    return json.loads((out / "agent_runs/state.json").read_text()) if (out / "agent_runs/state.json").exists() else {}


def _fake_pose(out: Path) -> list[int]:
    return json.loads((out / "fake_pose.json").read_text())


@pytest.mark.parametrize("aim", [(246.1, 240.1), (247.1, 230.1), (244.8, 244.8)])
def test_landing_shift_becomes_the_offset_that_hover_descend_pick_and_carry_use(tmp_path, aim):
    """D 格（12-12 两次没夹住的瓶子瞄的点、D 格中心）：rtaim 带上场以后修正量存成项目二的 offset，center_ref 还是瞄的点；
    hover 的目标 = 瞄的点 + 修正量；descend、pick 走到的关节和"直接瞄修正后的点、不带场"一模一样，和"瞄原来的点"不一样；carry 照常走。
    抬高悬停（+1.0 UP）的肩关节在修正后的点上仍在 2080 以内。"""
    x, y = (str(v) for v in aim)
    code, res = launch(tmp_path / "a", "rtaim", x, y, "60", str(LANDING_FIELD), flags=BOTTLE_FLAGS)
    corr = res["correction"]
    assert res["ok"] and res["target_ref"] == list(aim) and corr["applied"] and not corr["clipped"], res
    assert corr["by"] == "wrist_rel" and abs(corr["closing_deg"] - 31.0) <= 1.0 and 15 < corr["shift_px"] < 18, corr
    shift = np.array(corr["shift"])
    q = np.array(aim) + shift
    assert res["command_ref"] == [round(float(v), 2) for v in q]
    st = _fake_state(tmp_path / "a")
    assert st["target"]["center_ref"] == list(aim) and np.allclose(st["offset"], shift), st

    def walk(out, *words):
        h = launch(out, "hover", flags=BOTTLE_FLAGS)[1]
        assert h["ok"], h
        d = launch(out, "descend", flags=BOTTLE_FLAGS)[1]
        assert d["ok"], d
        at_grasp = _fake_pose(out)[:5]
        assert launch(out, "hover", flags=BOTTLE_FLAGS)[1]["ok"]
        p = launch(out, "pick", flags=BOTTLE_FLAGS)[1]
        assert p["ok"], p
        return h, at_grasp, _fake_pose(out)[:5]

    hov, grasp_a, pick_a = walk(tmp_path / "a")
    assert np.allclose(hov["target_ref"], q, atol=0.051), (hov["target_ref"], q)
    assert np.allclose(_fake_state(tmp_path / "a")["offset"], shift)                         # pick 之后 offset 还在：carry 从这里算
    carry = launch(tmp_path / "a", "carry", "--to", "pad", flags=BOTTLE_FLAGS)[1]
    assert carry["ok"], carry
    # 不带场、直接瞄修正后的点：一模一样
    assert launch(tmp_path / "b", "rtaim", f"{q[0]:.4f}", f"{q[1]:.4f}", "60", flags=BOTTLE_FLAGS)[1]["ok"]
    hov_b, grasp_b, pick_b = walk(tmp_path / "b")
    assert hov_b["joints"][:5] == hov["joints"][:5] and grasp_b == grasp_a and pick_b == pick_a
    # 不带场、瞄原来的点：不一样
    assert launch(tmp_path / "c", "rtaim", x, y, "60", flags=BOTTLE_FLAGS)[1]["ok"]
    hov_c, grasp_c, _ = walk(tmp_path / "c")
    assert grasp_c != grasp_a and hov_c["target_ref"] == list(aim)
    # 抬高悬停的肩关节（关节 2）：修正后仍在限位 2080 以内（项目二的 LIMITS；超了启动器在 hover 时拒绝，不夹紧）
    print(f"aim {aim}: shift {corr['shift']} |{corr['shift_px']}| raised-hover shoulder corrected {hov['joints'][1]} / uncorrected {hov_c['joints'][1]}")
    assert hov["joints"][1] <= 2080 and hov_c["joints"][1] <= 2080


def test_landing_field_refuses_when_stale_broken_or_off_the_map_and_never_falls_back(tmp_path):
    """场是按另一版项目二手教表拟合的（哈希对不上）：拒绝，code landing_field_stale；场写错了、读不出来：landing_field_bad。
    修正后的点不在手教覆盖范围里：拒绝（不退回不修的点），修正记录照样给出。都不写项目二的目标。"""
    F = json.loads(LANDING_FIELD.read_text())
    out = tmp_path / "out"

    def aim(field, x="246.1", y="240.1"):
        return launch(out, "rtaim", x, y, "60", str(field), flags=("--wrist-rel", "-94"))[1]

    for name in ("agent/grasp_map.py", "agent/calibration/teach_points.jsonl"):
        stale = tmp_path / "stale.json"
        stale.write_text(json.dumps(dict(F, p2_sha256={**F["p2_sha256"], name: "0" * 64})))
        r = aim(stale)
        assert not r["ok"] and r["refused"] == "landing_field_stale" and name in r["error"], r
    for bad in (dict(F, iterations=0), {k: v for k, v in F.items() if k != "wx"}):
        (tmp_path / "bad.json").write_text(json.dumps(bad))
        r = aim(tmp_path / "bad.json")
        assert not r["ok"] and r["refused"] == "landing_field_bad", r
    (tmp_path / "bad.json").write_text("{not json")
    assert aim(tmp_path / "bad.json")["refused"] == "landing_field_bad"
    assert aim(tmp_path / "missing.json")["refused"] == "landing_field_bad"
    assert "target" not in _fake_state(out)
    # 覆盖范围的左下角（项目二 inside() 外扩 10 px 以内）：不带场能瞄，带场修完出了范围就拒绝
    pts = [json.loads(line) for line in (ROOT / "agent/calibration/teach_points.jsonl").read_text().splitlines()]
    X = np.array([p["box"]["center_ref"] for p in pts])
    x, y = f"{X[:, 0].min() - 9:.1f}", f"{X[:, 1].max() + 9:.1f}"
    r = aim(LANDING_FIELD, x, y)
    assert not r["ok"] and "修正后的点不在手教覆盖的范围里" in r["error"] and r["correction"]["applied"], r
    assert "target" not in _fake_state(out)
    assert launch(out, "rtaim", x, y, "60", flags=("--wrist-rel", "-94"))[1]["ok"]


def _opt_in_box(sandbox, testbox, upright: dict, L=None):
    """测试盒当成立着的物体，只有立着这一种摆法（不然认姿态拿不准时会换成躺着的往下探）。
    L：把沙盒场景库的场换成处处一样的 (Lx, Ly)（哈希照抄，不算过期），让修正一定发生。"""
    import yaml

    od = _upright_wrist_box(sandbox, testbox)
    y = yaml.safe_load(od.read_text())
    y["poses"] = {"upright": upright}
    od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
    f = sandbox / "lib/scenes/desk_v1/landing_field.json"
    if L is not None:
        F = json.loads(f.read_text())
        f.write_text(json.dumps(dict(F, wx=[float(L[0]), 0.0, 0.0], wy=[float(L[1]), 0.0, 0.0])))
    return f


def _pick_run(rt, steps=3):
    """跑 testbox_to_pad 的前几步。返回 rt run next 的结果、发给项目二的命令、adapter.json、定位记录，和 pick（没走到 pick 时是 locate）的结果。"""
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(steps)]
    run_dir = RunLog.current().dir
    rows, sent = p2_words(run_dir)
    ad = json.loads((run_dir / "p2/adapter.json").read_text()) if (run_dir / "p2/adapter.json").exists() else {}
    obs = [json.loads(line) for line in (run_dir / "observations.jsonl").read_text().splitlines()] if (run_dir / "observations.jsonl").exists() else []
    ev = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    res = next((e["payload"] for e in ev if e["kind"] == "skill_result" and e["payload"]["skill"] == "pick"), None)
    if res is None:          # 没走到 pick：给定位那一步的结果（看拒绝的原因）
        res = next((e["payload"] for e in ev if e["kind"] == "skill_result" and e["payload"]["skill"] == "locate"), None)
    return outs, rows, sent, ad, obs, res


def test_an_opted_in_upright_object_is_aimed_through_the_landing_field(rt, monkeypatch, testbox, sandbox):
    """立着的杯子那样（瞄轮廓中心、按轮廓朝向转手腕，aim_correct: landing_field）：定位以后 rtaim 带上场景库的场，
    修正量沿合爪方向 (−sin a, cos a)，hover 去 瞄的点 + 修正量；修正记录进 aim_used、定位结果的 extra、pick 的结果。"""
    field = _opt_in_box(sandbox, testbox, {"aim_correct": "landing_field"}, L=(0.0, -15.0))
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1800")
    outs, rows, sent, ad, obs, pick = _pick_run(rt)
    assert outs[2]["result"]["status"] == "succeeded", (outs[2]["result"], sent)
    assert sent[:3] == ["rtlocate", "rtaim", "hover"], sent
    loc = next(r["result"] for r in rows if r["words"][0] == "rtlocate")
    aim = next(r for r in rows if r["words"][0] == "rtaim")
    c, a = loc["center_ref"], float(aim["words"][3])
    assert [float(v) for v in aim["words"][1:3]] == c and aim["words"][4] == str(field), aim["words"]
    corr = aim["result"]["correction"]
    n = np.array([-np.sin(np.radians(a)), np.cos(np.radians(a))])
    assert corr["by"] == "angle" and corr["applied"] and np.allclose(corr["shift"], 15.0 * np.cos(np.radians(a)) * n, atol=0.02), (corr, a)
    hover = next(r["result"] for r in rows if r["words"][0] == "hover")
    assert np.allclose(hover["target_ref"], np.add(c, corr["shift"]), atol=0.051), (hover["target_ref"], c, corr)
    assert ad["aim_used"] == {"at": "center", "k": 0.0, "ref": c, "ok": True, "error": None, "correction": corr}, ad["aim_used"]
    assert obs[-1]["extra"]["aim"] == ad["aim_used"] and pick["detail"]["aim"] == ad["aim_used"]
    assert np.allclose(json.loads((RunLog.current().dir / "p2/agent_runs/state.json").read_text())["offset"], corr["shift"])
    rt("run", "stop")

    # 立着的瓶子那样（瞄中心和瓶底点的正中间、手腕固定 底座 − 94）：合爪方向由 wrist_rel 定。场换回真的：这里 |L·n| 不到 8，不挪
    import shutil

    shutil.copy(LANDING_FIELD, field)
    _opt_in_box(sandbox, testbox, {"hover": "high", "grasp": {"k_up": 1.0}, "grip": {"mode": "width", "cap": 1840, "judge": "lead"}, "aim": 0.5,
                                   "aim_correct": "landing_field",
                                   "align": {"mode": "wrist_ref", "act": False, "wrist_rel": -94, "tol_ref_px": 2, "step_max_ref_px": 12,
                                             "total_max_ref_px": 20, "calls_max": 4, "min_score": 0.7}})
    outs, rows, sent, ad, _, _ = _pick_run(rt)
    assert outs[2]["result"]["status"] == "succeeded", outs[2]
    loc = next(r["result"] for r in rows if r["words"][0] == "rtlocate")
    mid = [round(loc["center_ref"][j] + 0.5 * (loc["base_ref"][j] - loc["center_ref"][j]), 1) for j in range(2)]
    corr = ad["aim_used"]["correction"]
    assert ad["aim_used"]["at"] == "between" and ad["aim_used"]["ref"] == mid and corr["by"] == "wrist_rel", ad["aim_used"]
    assert abs(corr["closing_deg"] - 31.0) <= 1.0 and corr["applied"] is False and corr["shift"] == [0.0, 0.0] and abs(corr["e"]) < 8, corr
    assert next(r["result"] for r in rows if r["words"][0] == "hover")["target_ref"] == mid
    rt("run", "stop")


def test_aim_correct_refuses_unknown_values_a_missing_or_stale_field_and_project_two_objects(rt, monkeypatch, testbox, sandbox, tmp_path):
    """写错的值、场景库没有场、场过期（项目二手教表改过）：定位就报 unsupported_object，机械臂不动，不退回不修的点。
    项目二自己检测的药盒走 look：从来不发 rtaim；物体库给它写了 aim_correct 也拒绝（它有自己的 hover_bias 和对正）。"""
    from nexarm_rt import library
    from nexarm_rt.backends.p2 import P2Backend

    field = _opt_in_box(sandbox, testbox, {"aim_correct": "landing_fields"})
    outs, rows, sent, ad, obs, loc = _pick_run(rt, 2)
    assert loc["reason"] == "unsupported_object" and "aim_correct" in loc["detail"]["error"], loc
    assert "rtaim" not in sent and "hover" not in sent, sent
    rt("run", "stop")

    _opt_in_box(sandbox, testbox, {"aim_correct": "landing_field"})
    keep = field.read_text()
    field.unlink()
    outs, rows, sent, ad, obs, loc = _pick_run(rt, 2)
    assert loc["reason"] == "unsupported_object" and loc["detail"]["code"] == "landing_field_missing", loc
    assert "rtaim" not in sent and "hover" not in sent, sent
    rt("run", "stop")

    F = json.loads(keep)
    field.write_text(json.dumps(dict(F, p2_sha256={**F["p2_sha256"], "agent/calibration/teach_points.jsonl": "0" * 64})))
    outs, rows, sent, ad, obs, loc = _pick_run(rt, 2)
    assert loc["reason"] == "unsupported_object" and loc["detail"]["code"] == "landing_field_stale", loc
    assert "hover" not in sent and ad["aim_used"]["refused"] == "landing_field_stale", (sent, ad["aim_used"])
    rt("run", "stop")

    # 药盒（项目二的 look）：不发 rtaim；物体库硬写上 aim_correct 也只是拒绝，不发场
    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(FRONT))
    be = P2Backend(tmp_path / "m", library.scene("desk_v1"), fake=True)
    assert be.observe("start", ["medbox_a"]).ok
    mb = sandbox / "lib/objects/medbox_a/object.yaml"
    mb.write_text(mb.read_text() + "aim_correct: landing_field\n")
    ob = be.observe("start", ["medbox_a"])
    assert not ob.ok and ob.error == "unsupported_object" and "aim_correct" in ob.detail["error"], ob
    words = [json.loads(line)["words"] for line in (be.out / "commands.jsonl").read_text().splitlines()]
    assert [w[0] for w in words] == ["look", "look"], words


# ---- 窄物体放宽夹爪上限（物体库顶层 grip_max，machine.yaml 的 p2.grip_max_ceiling；本人 2026-12-13 定 2573）----
def test_grip_max_flag_widens_only_up_to_the_ceiling(tmp_path):
    """--grip-max：没给上限、上限是 null、超过上限、比项目二现在的 2100 还低、不是整数 → 拒绝，一条命令都不跑；合格的放宽三处一起改。"""
    for i, (flags, msg) in enumerate([
            (("--grip-max", "2400"), "--grip-max-ceiling"),
            (("--grip-max", "2400", "--grip-max-ceiling", "null"), "--grip-max-ceiling"),
            (("--grip-max", "2600", "--grip-max-ceiling", "2573"), "超过上限"),
            (("--grip-max", "2000", "--grip-max-ceiling", "2573"), "只放宽"),
            (("--grip-max", "2400.5", "--grip-max-ceiling", "2573"), "整数")]):
        code, res = launch(tmp_path / f"r{i}", "rtstate", flags=flags)
        assert code == 3 and msg in res["error"], (flags, res)
    out = tmp_path / "ok"
    code, res = launch(out, "grip", "close", "--quiet", flags=("--grip-max", "2573", "--grip-max-ceiling", "2573", "--grip-cap", "none"))
    # 两指之间没东西：合到放宽后的上限，读数过了跟着平移的 HOLD_MAX（2553），照旧判夹空
    assert res["ok"] and res["command"] == 2573 and res["gripper"] == 2573 and res["holding"] is False, res
    code, res = launch(tmp_path / "old", "grip", "close", "--quiet", flags=("--grip-cap", "none"))
    assert 2100 <= res["command"] < 2100 + 15                             # 不带开关：还是项目二的 2100（它最后一步本来就会越过不到一步）


def test_rtgrip_on_a_narrow_object_closes_past_2100_only_with_grip_max(tmp_path):
    """限力合爪（rtgrip）：东西在 2300 才碰到。不放宽：合到 2100 都没碰到，判夹空；放宽到 2573：碰到、多压 30、判夹住。"""
    stop = ("--fake-grip-stop", "2300", "--grip-cap", "none")
    code, res = launch(tmp_path / "a", "rtgrip", flags=stop)
    assert res["ok"] and not res["holding"] and res["command"] <= 2100, res
    code, res = launch(tmp_path / "b", "rtgrip", flags=(*stop, "--grip-max", "2573", "--grip-max-ceiling", "2573"))
    assert res["ok"] and res["holding"] and res["gripper"] == 2300 and res["command"] == 2330, res


def _narrow_testbox(sandbox, **extra):
    import yaml

    p = next(sandbox.rglob("objects/testbox/object.yaml"))
    od = yaml.safe_load(p.read_text())
    od.pop("grip_max", None)
    od.update(grip=dict(mode="width", cap=2400, judge="lead", source="demo"), **extra)        # 示范合到 2400（capture fit 写的样子）
    p.write_text(yaml.safe_dump(od, allow_unicode=True, sort_keys=False))


def _grip_writes(log: Path) -> list[list[int]]:
    return [[int(v) for v in ln.split()[2:8]] for ln in log.read_text().splitlines() if ln.split()[1:2] == ["w"]]


def test_grip_max_object_keeps_squeezing_while_carried(rt, monkeypatch, testbox, sandbox, tmp_path):
    """写了 grip_max 的物体：合到示范的 2400，搬运抬起时指令还是 2400（不放宽时项目二按 LIMITS 把它截回 2100，筷子 05 那次离线复现的松手）。
    同一次运行里每条命令都带 --grip-max。合爪上限 2400 却没写 grip_max 的物体：原来项目二悄悄合到 2100 就停（测试原来照这个断言），
    2026-12-18 起定位时就拒绝（grip_cap_ok），一条会动的命令都不发。"""
    log = tmp_path / "joints.txt"
    monkeypatch.setenv("AGENT_JOINT_LOG", str(log))
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "2350")
    _narrow_testbox(sandbox, grip_max=2573)
    rt("run", "start", "--recipe", "testbox_to_pad")
    outs = [rt("run", "next") for _ in range(5)]
    assert [o["result"]["status"] for o in outs] == ["succeeded"] * 5, outs
    rows, sent = p2_words(RunLog.current().dir)
    assert sent == ["rtlocate", "hover", "pick", "carry"], sent
    rows_flags = [(r["words"][0], r["flags"]) for r in rows]
    after = rows_flags[next(i for i, (w, _) in enumerate(rows_flags) if w == "rtlocate") + 1:]
    assert after and all("--grip-max=2573" in f and "--grip-max-ceiling" in f for _, f in after), "定位之后每条命令都要带"
    w = _grip_writes(log)
    grasp = next(q for q in w if q[5] == 2400)
    lifted = [q for q in w if q[5] == 2400 and q[1] - grasp[1] >= 20]          # 肩关节抬起 20 计数以上时还压着 2400
    assert lifted, "搬运抬起时合爪指令被截了"

    log.unlink()
    _narrow_testbox(sandbox)                                                    # 不写 grip_max：项目二原来的上限 2100 比合爪上限 2400 小
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(3)]
    obs = next(o for o in out if o["result"]["status"] != "succeeded")
    assert obs["result"]["skill"] == "locate" and obs["result"]["reason"] == "unsupported_object", obs
    assert "grip.cap 2400" in _locate_event()["detail"]["error"]
    assert p2_words(RunLog.current().dir)[1] == ["rtlocate"]          # 只拍照定位了，没发会动的命令
    assert not any("--grip-max" in " ".join(r) for r in _argv(RunLog.current().dir))


def test_grip_max_above_the_ceiling_is_refused_before_moving(rt, monkeypatch, testbox, sandbox):
    _narrow_testbox(sandbox, grip_max=2700)
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(3)]
    obs = next(o for o in out if o["result"]["status"] != "succeeded")
    assert "grip_max" in json.dumps(obs, ensure_ascii=False), obs
    assert p2_words(RunLog.current().dir)[1] == ["rtlocate"]


def _locate_event() -> dict:
    """这次运行里定位那一步的结果（运行日志）：拒绝的原因在 detail 里。"""
    ev = [json.loads(line) for line in (RunLog.current().dir / "events.jsonl").read_text().splitlines()]
    return next(e["payload"] for e in ev if e["kind"] == "skill_result" and e["payload"]["skill"] == "locate")


def _argv(run_dir) -> list[list[str]]:
    """每条命令给启动器的开关（commands.jsonl 的 flags）。"""
    return [r["flags"] for r in p2_words(run_dir)[0]]


def test_grip_max_validator_only_widens_and_stock_matches_p2():
    import re

    from nexarm_rt.backends.p2 import GRIP_MAX_STOCK, P2Backend

    assert re.search(r"^GRIP_MAX = (\d+)", (ROOT / "agent/robot.py").read_text(), re.M).group(1) == str(GRIP_MAX_STOCK)
    P2Backend.grip_max_ok({"grip_max": 2573}, 2573)
    P2Backend.grip_max_ok({}, None)
    for v, ceil in ((2100, 2573), (1800, 2573), (-1, 2573), (True, 2573), (2573.0, 2573), ("2573", 2573), (2400, None), (2400, 2000), (2400, "2573")):
        with pytest.raises(ValueError):
            P2Backend.grip_max_ok({"grip_max": v}, ceil)


def test_grip_cap_validator_refuses_a_cap_above_the_limit_and_passes_every_library_object():
    """grip_cap_ok：固定的合爪上限（width 的 cap）不能超过这次的夹爪上限（grip_max，没写就是 2100）；力道 / 限力 / 合到底 / 项目二默认不管。
    库里现有的物体（杯子 1858、瓶子立着 2074）每个摆法都过。"""
    from nexarm_rt import library
    from nexarm_rt.backends.p2 import P2Backend

    for fields in ({"grip_cap": 2100}, {"grip_cap": 2281, "grip_max": 2281}, {"grip_cap": 2400, "grip_max": 2573}, {"grip_cap": "none"},
                   {"grip_cap": None}, {}, {"grip_cap": "none", "grip_max": 2573}):
        P2Backend.grip_cap_ok(fields)
    for fields in ({"grip_cap": 2101}, {"grip_cap": 2400}, {"grip_cap": 2601, "grip_max": 2573}):
        with pytest.raises(ValueError, match="grip.cap"):
            P2Backend.grip_cap_ok(fields)
    caps = {}
    for oid in library.list_ids("objects"):
        od = library.obj(oid)
        for pose in (list(od.get("poses") or {}) or [None]):
            f = P2Backend._variant_fields(od, (od.get("poses") or {}).get(pose) if pose else {}, pose)
            P2Backend.grip_cap_ok(f)
            caps[(oid, pose)] = f["grip_cap"]
    assert caps[("cup", "upright")] == 1858 and caps[("toner", "upright")] == 2074, caps


def test_an_unusable_object_is_refused_before_anything_is_sent(rt, monkeypatch, testbox, sandbox, tmp_path):
    """rt capture fit 时本人选了放弃这件（unusable）：定位就拒绝（unsupported_object），不拍照、不写 adapter.json；配方停在定位。"""
    import yaml

    from nexarm_rt import library
    from nexarm_rt.backends.p2 import P2Backend

    p = next(sandbox.rglob("objects/testbox/object.yaml"))
    od = yaml.safe_load(p.read_text())
    od["unusable"] = dict(reason="k_out_of_range", decided=dict(action="give_up", by="operator"))
    p.write_text(yaml.safe_dump(od, allow_unicode=True, sort_keys=False))
    be = P2Backend(tmp_path / "u", library.scene("desk_v1"), fake=True)
    ob = be.observe("start", ["testbox"])
    assert not ob.ok and ob.error == "unsupported_object" and ob.detail["code"] == "object_unusable" and "unusable" in ob.detail["error"]
    assert not (be.out / "commands.jsonl").exists() and not (be.out / "adapter.json").exists()
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(2)]
    assert out[1]["result"]["skill"] == "locate" and out[1]["result"]["reason"] == "unsupported_object", out
    assert _locate_event()["detail"]["code"] == "object_unusable" and "rtlocate" not in p2_words(RunLog.current().dir)[1]


def test_detection_says_whether_the_centre_is_inside_the_teach_coverage(monkeypatch, testbox, sandbox, tmp_path):
    """定位结果带上轮廓中心在不在手教覆盖范围里（rtlocate 自己的 reachable）和轮廓的长、宽、颜色分：录示范要的是中心，不是瞄的点。
    瞄瓶底点的物体，瞄的点出了范围（rtaim 拒绝）时 reachable 是 false，center_reachable 还是 true。"""
    import yaml

    from nexarm_rt import library
    from nexarm_rt.backends import p2 as p2mod

    be = p2mod.P2Backend(tmp_path / "c", library.scene("desk_v1"), fake=True)
    ob = be.observe("start", ["testbox"])
    det = ob.detections[0]
    assert ob.ok and det.reachable and det.extra["center_reachable"] is True, ob
    assert det.extra["length"] > det.extra["width"] > 0 and 0 < det.extra["hist_score"] <= 1

    p = next(sandbox.rglob("objects/testbox/object.yaml"))
    od = yaml.safe_load(p.read_text())
    od["aim"] = "base"
    p.write_text(yaml.safe_dump(od, allow_unicode=True, sort_keys=False))
    orig = p2mod.P2Backend._cmd

    def fake(self, *words, **kw):
        if words[0] == "rtaim":
            return dict(ok=False, error="目标不在手教覆盖范围里")
        r = orig(self, *words, **kw)
        if words[0] == "rtlocate" and r.get("found"):
            r = dict(r, base_ref=[r["center_ref"][0] + 30, r["center_ref"][1]])        # 算得出瓶底点：要瞄它
        return r

    monkeypatch.setattr(p2mod.P2Backend, "_cmd", fake)
    det = be.observe("start", ["testbox"]).detections[0]
    assert det.reachable is False and det.extra["center_reachable"] is True and det.extra["aim"]["at"] == "base", det


def test_full_close_is_refused_with_a_widened_grip_limit(tmp_path):
    """合到底（软物体）的夹空门槛只在 2100 下量过：放宽以后不用它，拒绝，不动。"""
    code, res = launch(tmp_path / "a", "rtgrip", flags=("--grip-full", "--grip-max", "2573", "--grip-max-ceiling", "2573", "--grip-cap", "none"))
    assert not res["ok"] and "--grip-full" in res["error"], res
    assert not (tmp_path / "a" / "fake_pose.json").exists()                 # 串口都没开
    code, res = launch(tmp_path / "b", "rtgrip", flags=("--grip-full", "--grip-cap", "none"))
    assert res["ok"], res


def test_rtlocate_result_carries_what_an_offline_replay_needs(rt, monkeypatch, testbox, sandbox):
    """定位结果带上重放要的东西（对齐矩阵、输入文件的哈希、定位器版本和参数），发给启动器的命令不变；用这些在存下的原图上重放，得到同一个结果。
    只在假硬件上：真机上这几个字段 2 月之前没法验。"""
    import importlib.util

    from nexarm_rt import register

    rt("run", "start", "--recipe", "testbox_to_pad")
    assert [rt("run", "next")["result"]["status"] for _ in range(2)] == ["succeeded"] * 2          # view（已经在 park）、locate
    run_dir = RunLog.current().dir
    rows, sent = p2_words(run_dir)
    assert sent == ["rtlocate"]
    row = next(r for r in rows if r["words"][0] == "rtlocate")
    words, loc = row["words"], row["result"]
    assert len(words) == 9                                                 # 命令还是原来那 8 个参数
    lib = sandbox / "lib"
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()       # noqa: E731
    assert loc["found"] and np.asarray(loc["affine"]).shape == (2, 3)
    assert loc["inputs"] == dict(empty_sha256=sha(lib / "scenes/desk_v1/empty_start.png"), appearance_sha256=sha(lib / "objects/testbox/appearance.npz"),
                                 rivals_sha256=[sha(p) for p in json.loads(words[5])])
    assert loc["locator"] == json.loads(json.dumps(dict(version=register.VERSION, params=register.params())))
    # 适配器把版本和原图路径带进观测，别的不动
    obs = json.loads((run_dir / "observations.jsonl").read_text().splitlines()[-1])
    assert obs["extra"]["locator"] == {"version": register.VERSION, "raw": loc["raw"]} and obs["extra"]["method"] == "register_diff"

    spec = importlib.util.spec_from_file_location("replay_locate", config.REPO / "scripts" / "replay_locate.py")
    rl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rl)
    assert rl.manifest(config.runs_dir()) == []                            # 假硬件的运行不算存档
    (fr,) = rl.manifest(config.runs_dir(), include_fake=True)
    assert fr["klass"] == "A" and fr["object"] == "testbox" and fr["raw"] == loc["raw"], fr
    got = rl.replay(fr)
    assert rl.compare(fr["logged"], got)["verdict"] == "same", (fr["logged"], got)      # 原图是 JPEG，中心允许差一点（默认 3 px）
    # 外观在那次定位之后被改了：哈希对不上，降成"可能变了"，不装作还是那份
    app = dict(np.load(lib / "objects/testbox/appearance.npz"))
    np.savez(lib / "objects/testbox/appearance.npz", **dict(app, margin=np.asarray(0.5)))
    rl._EMPTY.clear()
    (fr,) = rl.manifest(config.runs_dir(), include_fake=True)
    assert fr["klass"] == "C" and "外观 testbox" in fr["reasons"][0], fr["reasons"]
