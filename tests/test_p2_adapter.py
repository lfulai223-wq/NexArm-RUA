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


def test_recipe_through_p2_commands_leaves_p2_untouched(rt, monkeypatch, sandbox):
    monkeypatch.setenv("RT_BACKEND", "p2fake")
    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(FRONT))
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(WRIST))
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
    assert sent[-3:] == ["pick", "carry --to pad --to-start", "look --pad"]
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

    from nexarm_rt import register

    pts = [json.loads(line) for line in (ROOT / "agent/calibration/teach_points.jsonl").read_text().splitlines()]
    pts = [p for p in pts if p["time"].startswith(("20261125", "20261126")) and p["point"] != 17]
    imgs = [register.small(cv2.imread(str(ROOT / "outputs/agent_teach" / p["image"]))) for p in pts]
    empty = register.background(imgs)
    lib = sandbox / "lib"
    for region in ("start", "pad"):
        cv2.imwrite(str(lib / "scenes/desk_v1" / f"empty_{region}.png"), empty)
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


def test_upright_guess_falls_back_to_lying_when_the_grasp_is_empty(rt, monkeypatch, testbox, sandbox):
    """长轴沿"竖直方向"：可能是立着，也可能正好朝那边躺着。先按立着来（悬停抬高），夹空了在同一次 pick 里换成躺着的抓法（往下探）。"""
    import cv2
    import yaml

    from nexarm_rt import register

    od = next(sandbox.rglob("objects/testbox/object.yaml"))
    app = dict(np.load(od.with_name("appearance.npz")))
    seen = register.locate(cv2.imread(os.environ["RT_P2_FAKE_FRONT"]), cv2.imread(str(sandbox / "lib/scenes/desk_v1/empty_start.png")), app)
    app.update(poses=np.array(["upright", "upright", "lying"]), elong=np.array([0.7, 0.7, 0.7]), angles=np.array([seen["angle"], seen["angle"], 0.0]))
    np.savez(od.with_name("appearance.npz"), **app)
    y = yaml.safe_load(od.read_text())
    y["poses"] = {"upright": {"hover": "high", "grasp": {"k_up": 1.0, "res_counts": [20, 0, 0, 0]}, "grip": {"mode": "width", "cap": 1840, "judge": "lead"}},
                  "lying": {"grasp": {"mode": "guarded", "start_k": 0.3}}}
    od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
    rt("run", "start", "--recipe", "testbox_to_pad")
    out = [rt("run", "next") for _ in range(3)][2]
    rows, sent = p2_words(RunLog.current().dir)
    loc = next(r["result"] for r in rows if r["words"][0] == "rtlocate")
    assert loc["pose"] == "upright" and loc["pose_rivals"] == ["lying"]
    # 立着：hover（抬高）→ pick → 夹空张开；躺着：hover → descend → 往下探。假模式没有桌面，探不到，报 no_contact
    assert sent[-7:] == ["hover", "pick", "grip", "hover", "descend", "rtguard", "park"] and out["result"]["reason"] == "no_contact", (sent, out)
    hovers = [r["result"]["joints"] for r in rows if r["words"][0] == "hover"]
    assert hovers[0][1] - hovers[1][1] > 100                                 # 第一次悬停比第二次高（肩关节计数大 = 更高）
    ad = json.loads((RunLog.current().dir / "p2" / "adapter.json").read_text())
    assert ad["pose"] == "lying" and ad["grasp_mode"] == "guarded" and ad["fallback"] is None and not ad["hover_high"]


def test_axis_rule_tells_lying_from_upright_or_unsure():
    from nexarm_rt import register

    app = dict(poses=["upright", "lying", "lying", "upright"], elong=[0.62, 0.67, 0.95, 0.80], angles=[-90.0, 4.4, 83.5, -88.5])
    assert register.pose_of(dict(length=60, width=30, angle=10.0), app)["pose"] == "lying"
    got = register.pose_of(dict(length=60, width=30, angle=84.0), app)        # 沿竖直方向：立着，或者朝这个方向躺着
    assert got["pose"] == "upright" and got["pose_rivals"] == ["lying"]
    cup = dict(poses=["upright", "lying"], elong=[0.34, 0.10], angles=[80.0, 10.0])        # 立着也不细长的物体：不走长轴规则
    assert register.pose_of(dict(length=31, width=28, angle=80.0), cup) == dict(pose="lying", pose_photo=2, pose_rivals=[])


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
