"""登记采集（空桌面、物体照片、桌面差量、示范读数），假模式：项目二的真实命令代码 + 假串口 + 存档照片。

测得了：命令通路、拒绝条件、记录格式、照片登记后能不能被自动流程找到。测不了：真相机拍出来什么样、指尖到底碰没碰到桌面。
"""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import numpy as np
import pytest

from nexarm_rt import capture, config, demo, library
from nexarm_rt.backends.p2 import LAUNCHER
from nexarm_rt.runlog import RunLog

M = config.machine()["p2"]
ROOT, PY = Path(M["root"]).expanduser(), Path(M["python"]).expanduser()
FRONT = ROOT / "outputs/agent_teach/img/p01_20261125_234605.jpg"
WRIST = ROOT / "outputs/agent_teach/img/pad05_20261203_015624_wrist.jpg"
has_p2 = pytest.mark.skipif(not (ROOT.exists() and PY.exists() and FRONT.exists()), reason="这台机器上没有项目二、它的解释器或存档照片")
YES = lambda _q: True       # noqa: E731


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setenv("RT_BACKEND", "p2fake")
    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(FRONT))
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(WRIST))
    return library.scene("desk_v1")


def words(be):
    return [json.loads(line)["words"][0] for line in (be.out / "commands.jsonl").read_text().splitlines()]


# ---- 照片登记 ----
@pytest.fixture
def teach(tmp_path):
    """项目二 11-25/26 的手教照片（药盒在起点区不同位置）和它们的中位数（当空桌面）。"""
    import cv2

    from nexarm_rt import register

    pts = [json.loads(line) for line in (ROOT / "agent/calibration/teach_points.jsonl").read_text().splitlines()]
    pts = [p for p in pts if p["time"].startswith(("20261125", "20261126")) and p["point"] != 17]
    files = [ROOT / "outputs/agent_teach" / p["image"] for p in pts]
    empty = tmp_path / "empty_table.png"
    cv2.imwrite(str(empty), register.background([cv2.imread(str(f)) for f in files]))
    return pts, files, empty


@has_p2
def test_photos_register_an_object_that_the_recipe_then_finds(rt, fake, monkeypatch, teach, sandbox):
    from nexarm_rt import cli

    monkeypatch.setattr(cli, "_confirm", YES)
    pts, files, empty = teach
    assert "先拍空桌面" in rt("capture", "photo", "--object", "probecase")["error"]
    for region in ("start", "pad"):
        monkeypatch.setenv("RT_P2_FAKE_FRONT", str(empty))
        got = rt("capture", "empty", "--region", region)
        assert got["ok"] and got["camera_check"]["status"] == "ok", got
        rec = json.loads((sandbox / f"lib/scenes/desk_v1/empty_{region}.json").read_text())       # 照片不进 git，旁边的记录进 git
        assert rec["view_pose"] == got["view_pose"] and len(rec["arm_joints"]) == 6 and library.empty_photo_problem(fake, region) is None
        assert (rec["park"] is not None) == (rec["view_pose"] == "park")
    assert "已经有" in rt("capture", "empty", "--region", "start")["error"]            # 不带 --replace 不覆盖

    for n, k in enumerate((0, 2, 13), 1):
        monkeypatch.setenv("RT_P2_FAKE_FRONT", str(files[k]))
        got = rt("capture", "photo", "--object", "probecase", "--name", "耳机盒")
        if got.get("need_pick"):                                    # 范围里不止一块变化：按编号选，不重拍
            ref = pts[k]["box"]["center_ref"]
            best = min(got["candidates"], key=lambda c: abs(c["center"][0] - ref[0]) + abs(c["center"][1] - ref[1]))
            got = rt("capture", "photo", "--object", "probecase", "--pick", str(best["n"]))
        assert got["ok"] and got["accepted"] and got["photos"] == n and got["found_back"] == f"{n}/{n}", got
    od = library.obj("probecase")
    assert od["names"] == ["耳机盒"] and od["detect"]["method"] == "register_diff" and od["grip"]["mode"] == "force"
    st = rt("capture", "status")
    assert st["objects"]["probecase"] == dict(photos=3, appearance=True, demo=False, detect="register_diff") and st["empty"] == dict(start=True, pad=True)
    sent = words(capture.backend(fake))
    # 两个区域都在 park 拍（2026-12-12 起放置垫也是）：假臂一开始就在 park，从头到尾不动
    assert sent.count("rtsnap") == 5 and sent.count("rtsay") == 10 and set(sent) == {"rtstate", "rtsay", "rtsnap"}
    # 每一张都是：读姿态 →（不在拍照姿态就先过去）→ 语音提示 → 拍 → 语音报结果
    assert sent[:4] == ["rtstate", "rtsay", "rtsnap", "rtsay"]                          # 空的起点区：已经在停放位，没动
    assert sent[4:8] == ["rtstate", "rtsay", "rtsnap", "rtsay"]                         # 空的垫子：也在停放位拍，没动
    assert sent[8:12] == ["rtstate", "rtsay", "rtsnap", "rtsay"]                        # 物体照片在起点区：还在停放位

    # 接上自动流程：照配方草稿，在一张没参加登记的照片上找到它并按力道夹
    got = rt("recipe", "clone", "medbox_to_pad", "--object", "probecase")
    assert got["ok"] and got["recipe"] == "probecase_to_pad" and got["status"]["status"] == "draft"
    assert library.recipe("probecase_to_pad")["says"][0] == "把耳机盒放到垫子上"
    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(files[4]))
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1800")
    rt("run", "start", "--recipe", "probecase_to_pad")
    outs = [rt("run", "next") for _ in range(3)]
    assert [o["result"]["status"] for o in outs] == ["succeeded"] * 3, outs
    sent = [json.loads(line)["words"][0] for line in (RunLog.current().dir / "p2" / "commands.jsonl").read_text().splitlines()]
    assert [w for w in sent if w != "rtstate"] == ["rtlocate", "hover", "pick"]          # 拍完物体照片就停在 park：不再发 park


@has_p2
def test_photo_goes_to_the_view_pose_first_and_never_moves_without_consent(fake, teach, sandbox, monkeypatch):
    import shutil

    pts, files, empty = teach
    shutil.copy2(empty, sandbox / "lib/scenes/desk_v1/empty_start.png")
    library.record_empty_photo(fake, "start", None, by="test")
    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(files[0]))
    be = capture.backend(fake)
    be._cmd("start")                                                                            # 停在起始姿势，夹爪在起点区上方（录示范以后就是这样）
    assert be.arm_state()["pose"] == "start"
    n = len(words(be))
    got = capture.capture_photo(fake, "probecase", "start", confirm=None)                       # 真机上没带 --allow-motion
    assert not got["ok"] and "--allow-motion" in got["error"]
    got = capture.capture_photo(fake, "probecase", "start", confirm=lambda q: False)
    assert not got["ok"] and got["stopped_at"] == "view"
    assert set(words(be)[n:]) == {"rtstate"} and not (sandbox / "lib/objects/probecase").exists()   # 没动、没说话、没拍、库里没东西
    got = capture.capture_photo(fake, "probecase", "start", confirm=YES, shots=2, names=["耳机盒"])
    if got.get("need_pick"):
        pytest.skip("这张存档照片里不止一块变化，连拍在第一张就停下等人选（这本身是对的）")
    assert got["ok"] and got["photos"] == 2 and len(got["shots"]) == 2
    assert words(be)[n + 2:] == ["rtstate", "park", "rtsay", "rtsnap", "rtsay", "rtsay", "rtsnap", "rtsay"]


@has_p2
def test_register_runs_both_regions_in_one_go_and_reports_what_it_could_not_get(fake, teach, sandbox, monkeypatch):
    import shutil

    pts, files, empty = teach
    for region in ("start", "pad"):
        shutil.copy2(empty, sandbox / f"lib/scenes/desk_v1/empty_{region}.png")
        library.record_empty_photo(fake, region, None, by="test")
    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(files[0]))        # 假相机永远是这一张：药盒在起点区，垫子上什么都没有
    assert "没有开始" in capture.register_object(fake, "probecase", ["测试盒"], lambda q: False)["error"]
    asked = []
    got = capture.register_object(fake, "probecase", ["测试盒"], lambda q: asked.append(q) or True,
                                  shots={"start": 2, "pad": 0}, keep_empty=True)
    assert len(asked) == 1 and got["ok"]                          # 只在开头问一次
    assert got["regions"] == {"start": dict(wanted=2, accepted=2, tries=2, last_error=None)} and got["photos"] == 2
    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(empty))            # 桌上什么都没有：认不出，重试两次后如实报，不硬收
    got = capture.register_object(fake, "probecase", None, YES, shots={"start": 1, "pad": 1}, keep_empty=True)
    assert not got["ok"] and got["regions"]["start"]["accepted"] == 0 and got["regions"]["start"]["tries"] == 3
    assert got["regions"]["pad"]["accepted"] == 0 and got["photos"] == 2 and got["arm_left_at"] == "park"
    sent = words(capture.backend(fake))
    assert sent.count("rtsnap") == 8 and "start" not in sent          # 两个区域都在 park 拍（2026-12-12 起放置垫也是）


def test_capture_needs_a_camera_backend(rt):
    with pytest.raises(SystemExit, match="mock 后端没有相机"):
        rt("capture", "empty", "--region", "start")


@has_p2
def test_real_capture_needs_the_owner_switch_and_allow_motion(rt, monkeypatch):
    monkeypatch.setenv("RT_BACKEND", "p2")
    with pytest.raises(SystemExit, match="RT_ALLOW_HARDWARE"):
        rt("capture", "empty", "--region", "start")
    with pytest.raises(SystemExit, match="--allow-motion"):
        rt("capture", "touch")


# ---- 抓取位到桌面的差量 ----
@has_p2
def test_touch_steps_down_records_delta_and_returns(fake, sandbox):
    got = capture.touch_point(fake, YES, keys="down\ndown\ndown\nup\nsave\n")
    assert got["ok"] and got["saved"] and got["k"] == pytest.approx(0.08) and got["point"] == 1 and got["recovered"], got
    be = capture.backend(fake)
    assert words(be) == ["rtstate", "look", "hover", "descend", "rttouch", "recover"]
    rec = json.loads((sandbox / "lib/scenes/desk_v1/table_touch.jsonl").read_text())
    down = np.array(rec["touch_cmd"]) - np.array(rec["grasp_cmd"])
    assert np.allclose(down[:5], -0.08 * np.array(rec["up"][:5]), atol=0.51) and down[5] == 0        # 沿"往上"的反方向走了 0.08 个 UP，夹爪没动
    assert [s["k"] for s in rec["steps"]] == [0.04, 0.08, 0.12, 0.08] and got["summary"]["points"] == 1
    assert be.arm_state()["pose"] == "park"

    got = capture.touch_point(fake, YES, keys="down\nquit\n")                      # 放弃：不记，照样回去
    assert got["ok"] and not got["saved"] and got["summary"]["points"] == 1


@has_p2
def test_touch_refuses_beyond_its_depth_limit_and_without_consent(fake, sandbox):
    got = capture.touch_point(fake, YES, keys="down\ndown\ndown\nsave\n", flags=("--touch-max", "0.04"))
    assert got["saved"] and got["k"] == pytest.approx(0.04)                         # 第 2、3 步被拒绝，没有夹到上限继续走
    be = capture.backend(fake)
    n = len(words(be))
    asked = []
    got = capture.touch_point(fake, lambda q: asked.append(q) or "hover" not in q, keys="down\nsave\n")
    assert not got["ok"] and got["stopped_at"] == "hover" and words(be)[n:] == ["rtstate", "look"]     # 没同意就没发 hover
    r = be._cmd("rttouch", sandbox / "x.json", stdin="down\nsave\n")
    assert not r["ok"] and "descend" in r["error"] and not (sandbox / "x.json").exists()               # 不在抓取位不量


@has_p2
def test_touch_backs_off_when_the_table_pushes_back(fake, sandbox):
    be = capture.backend(fake)
    for w in ("look", "hover", "descend"):
        r = be._cmd(w)
        assert r["ok"], r
    floor = r["joints"][1] - 6                 # 假桌面：肩关节读数最多比抓取位低 6 计数
    r = be._cmd("rttouch", sandbox / "t.json", stdin="down\ndown\ndown\ndown\nsave\n",
                flags=("--fake-shoulder-floor", floor, "--touch-push-stop", 3))
    rec = json.loads((sandbox / "t.json").read_text())
    assert r["ok"] and r["backed_off"] and rec["steps"][2]["push"] > 3 and rec["steps"][3].get("backed_off")
    assert max(s["k"] for s in rec["steps"]) == pytest.approx(0.12) and rec["touch_read"][1] == floor      # 顶住后没有继续往下压


@has_p2
def test_auto_touch_finds_the_table_by_itself_and_stops_pressing(fake, sandbox):
    """自动量桌面：假桌面让肩关节读数降不下去，rtguard 落后量一超过门槛就停，回抓取位，记下碰到的深度。"""
    be = capture.backend(fake)
    x, y = capture.touch_spots(fake)[0]
    for w in (("rtaim", x, y, 89.0), ("hover",), ("descend",)):
        r = be._cmd(*w, flags=("--grasp-k", 0))
        assert r["ok"], r
    grasp = r["joints"]
    floor = grasp[1] - 20                 # 假桌面在抓取位下面 20 计数（肩），约 0.2 个 UP
    r = be._cmd("rtguard", sandbox / "g.json", flags=("--grasp-k", 0, "--fake-shoulder-floor", floor, "--touch-step", 0.03, "--touch-push-stop", 8))
    rec = json.loads((sandbox / "g.json").read_text())
    assert r["ok"] and r["contact"] and r["at"] == "grasp" and abs(r["k"] - 0.2) < 0.04, r
    assert rec["steps"][-1]["push"] > 8 and all(s["push"] <= 8 for s in rec["steps"][:-1])       # 一过门槛就停，没有再往下压
    assert rec["touch_cmd"][1] >= floor - 8 - 4 and max(abs(a - b) for a, b in zip(r["joints"][:5], grasp[:5])) <= 2

    r = be._cmd("rtguard", sandbox / "n.json", flags=("--grasp-k", 0, "--touch-max", 0.09))                # 没有桌面：走到上限，报没碰到，回去
    assert r["ok"] and r["contact"] is False and r["reason"] == "max_depth" and r["k_trigger"] == pytest.approx(0.08)      # 每步 0.04，不越过上限


@has_p2
def test_auto_touch_can_stay_at_contact_lifted_a_little(fake, sandbox):
    be = capture.backend(fake)
    x, y = capture.touch_spots(fake)[0]
    for w in (("rtaim", x, y, 89.0), ("hover",), ("descend",)):
        r = be._cmd(*w, flags=("--grasp-k", 0))
    floor = r["joints"][1] - 20
    r = be._cmd("rtguard", sandbox / "s.json", flags=("--grasp-k", 0, "--fake-shoulder-floor", floor, "--touch-push-stop", 8,
                                                      "--guard-stay", "--guard-lift", 0.04))
    assert r["ok"] and r["at"] == "contact" and r["k_hold"] == pytest.approx(r["k"] - 0.04) and r["joints"][1] > floor      # 停在桌面上方一点


@has_p2
def test_touch_auto_one_point_records_and_parks(fake, sandbox):
    got = capture.touch_auto(fake, 1, YES, flags=("--touch-max", 0.06))               # 假模式没有桌面：没碰到就不记
    assert got["ok"] and got["contact"] is False and got["recovered"] and got["summary"]["points"] == 0
    be = capture.backend(fake)
    assert words(be)[-5:] == ["rtaim", "hover", "descend", "rtguard", "recover"] and be.arm_state()["pose"] == "park"
    assert not capture.touch_auto(fake, 9, YES)["ok"]
    assert capture.touch_auto(fake, 2, lambda q: False)["stopped_at"] == "confirm"


# ---- 遥操作限力、示范读数 ----
@has_p2
def test_grip_lead_only_lowers_the_gripper_command_and_only_for_teleop(tmp_path):
    def launch(*flags_and_words):
        done = subprocess.run([str(PY), str(LAUNCHER), "--p2-root", str(ROOT), "--out", str(tmp_path / "o"), "--fake", *flags_and_words],
                              capture_output=True, text=True, timeout=60)
        return json.loads(done.stdout.strip().splitlines()[-1])

    r = launch("--fake-grip-stop", "1500", "--grip-lead", "40", "--", "rtleadprobe")
    assert r["asked"] == 2100 and r["written"] == r["read"] + 40
    assert "只能用于 teleop" in launch("--grip-lead", "40", "--", "pick")["error"]


@pytest.mark.parametrize("trial", [False, True])
def test_demo_cli_matches_recorder_signature(rt, monkeypatch, trial):
    from nexarm_rt import cli

    record = create_autospec(capture.record_demo, return_value={"ok": True})
    monkeypatch.setattr(capture, "record_demo", record)
    assert rt("capture", "demo", "--object", "cup", *(["--trial"] if trial else []))["ok"]
    record.assert_called_once_with(library.scene("desk_v1"), "cup", cli._confirm, trial=trial)


def test_demo_yes_applies_only_to_one_command(rt, monkeypatch):
    from nexarm_rt import cli

    record = create_autospec(capture.record_demo, return_value={"ok": True})
    monkeypatch.setattr(capture, "record_demo", record)
    monkeypatch.setattr(cli, "_confirm", lambda _: False)
    rt("capture", "demo", "--object", "cup", "--yes")
    assert record.call_args.args[2]("test")
    rt("capture", "demo", "--object", "cup")
    assert not record.call_args.args[2]("test")


@pytest.mark.parametrize("args", [["--slot", "pad_ll"], ["--trial", "--slot", ""]])
def test_demo_slot_refused_before_capture(rt, monkeypatch, args):
    monkeypatch.setattr(capture, "backend", lambda *_: pytest.fail("opened backend"))
    monkeypatch.setattr(capture, "session", lambda: pytest.fail("created session"))
    with pytest.raises(SystemExit, match="--slot"):
        rt("capture", "demo", "--object", "cup", *args)


@pytest.mark.parametrize("trial,pad_view", [(False, "park"), (False, "start"), (True, "park")])
def test_demo_cli_saves_only_compatible_observations(rt, monkeypatch, trial, pad_view):
    from nexarm_rt import cli

    scene = library.scene("desk_v1")
    scene["regions"]["pad"]["view_pose"] = pad_view
    monkeypatch.setattr(library, "scene", lambda _: scene)
    od = capture._objdir("cup")
    (od / "appearance.npz").touch()
    calls = []

    def command(name, **kwargs):
        calls.append(name)
        if name == "teleop":
            Path(kwargs["env"]["AGENT_JOINT_LOG"]).write_text("test log")
        return dict(ok=True, ended="released", seconds=10)

    def observe(region, objects):
        calls.append(region + "_photo")
        return SimpleNamespace(ok=True, detections=[SimpleNamespace(pose_px={"x": 42})])

    backend = SimpleNamespace(arm_state=lambda: dict(ok=True, pose="park"), _cmd=command, observe=observe)
    monkeypatch.setattr(capture, "backend", lambda _: backend)
    monkeypatch.setattr(demo, "summarise", lambda _: dict(ok=True, hold_reading=10, hold_command=20,
                        gripper_open=0, grasp_joints=[], release_joints=[]))
    monkeypatch.setattr(cli, "_confirm", YES)
    result = rt("capture", "demo", "--object", "cup", *(["--trial"] if trial else []))
    assert result["ok"]
    want_pad = not trial and pad_view == "start"
    assert calls == ["start_photo", "start", "teleop"] + (["pad_photo"] if want_pad else [])
    if trial:
        assert result["trial"] and not (od / "demos").exists() and not (od / "demo.json").exists()
        assert not (od / "demo.joints.txt").exists()
        return
    saved = json.loads((od / "demo.json").read_text())
    assert saved == json.loads((od / "demos/01.json").read_text())
    assert saved["located_px"] == {"x": 42}
    if want_pad:
        assert saved["placed_px"] == {"x": 42}
    else:
        assert "placed_px" not in saved
        assert saved["pad_skipped"] == result["pad_skipped"] == "view_pose_mismatch"


@has_p2
def test_demo_asks_before_each_motion_and_stops_when_declined(fake, sandbox):
    """遥操作那一步本身在假模式里跑不了（没有假主臂）；这里只测到它之前：先问、不同意就不发命令。"""
    got = capture.record_demo(fake, "medbox_a", lambda q: "开始录" not in q)
    be = capture.backend(fake)
    assert not got["ok"] and got["stopped_at"] == "teleop" and words(be) == ["rtstate", "start"]
    got = capture.record_demo(fake, "medbox_a", lambda q: False)        # 已经在起始姿势：只剩"开始录"这一问
    assert got["stopped_at"] == "teleop" and words(be) == ["rtstate", "start", "rtstate"]


def write_log(path, rows):
    path.write_text("".join(f"{t:.4f} {k} {' '.join(str(int(v)) for v in q)}\n" for t, k, q in rows))


def test_demo_summary_reads_grasp_hold_and_release(tmp_path):
    rows, t = [], 100.0
    home, grasp, place = [2057, 1767, 1522, 2210, 2065], [2000, 1600, 1500, 2100, 2065], [1700, 1650, 2500, 2850, 1600]

    def hold(pose, cmd_g, read_g, seconds):
        nonlocal t
        for _ in range(int(seconds * 50)):
            rows.append((t, "w", [*pose, cmd_g]))
            rows.append((t + 0.005, "r", [*pose, read_g]))
            t += 0.02

    hold(home, 1198, 1200, 1.0)
    hold(grasp, 1198, 1200, 1.0)
    for g in range(1200, 1500, 15):             # 合爪：读数跟着走，到 1500 被物体顶住
        hold(grasp, g + 60, g, 0.02)
    hold(grasp, 1525, 1500, 1.0)
    hold(place, 1525, 1500, 2.0)
    for g in range(1500, 1200, -30):
        hold(place, g, g, 0.02)
    hold(place, 1198, 1200, 1.0)
    write_log(tmp_path / "j.txt", rows)
    s = demo.summarise(tmp_path / "j.txt")
    assert s["ok"] and s["hold_reading"] == 1500 and s["hold_command"] == 1525 and s["gripper_open"] == 1200
    assert s["grasp_joints"] == grasp and s["release_joints"] == place

    # 停在闭合平台时中断，不能拿最后一帧生成放置姿态。
    write_log(tmp_path / "interrupted.txt", rows[:-120])
    interrupted = demo.summarise(tmp_path / "interrupted.txt")
    assert not interrupted["ok"] and "松手" in interrupted["error"]
    assert "release_joints" not in interrupted

    write_log(tmp_path / "open.txt", [r for r in rows if r[2][5] <= 1201][:200])
    assert "没有合过" in demo.summarise(tmp_path / "open.txt")["error"]


@has_p2
def test_demo_summary_matches_what_project_two_logged():
    ep = ROOT / "data/pad_script_raw/ep_0000"
    if not ep.exists():
        pytest.skip("没有存档的示范")
    s = demo.summarise(ep / "joints.txt")
    assert s["ok"] and abs(s["hold_reading"] - json.loads((ep / "meta.json").read_text())["grip"]["reading"]) <= 3


# ---- 示范给的高度差量 ----
@has_p2
def test_demo_height_offsets_change_grasp_and_place_height_and_are_refused_out_of_range(fake, sandbox):
    be = capture.backend(fake)

    def grasp_joints(*flags):
        for w in ("park", "look", "hover"):
            assert be._cmd(w, flags=flags)["ok"]
        r = be._cmd("descend", flags=flags)
        assert r["ok"], r
        assert be._cmd("recover", flags=flags)["ok"]
        return np.array(r["joints"][:5], float)

    base, up = grasp_joints(), np.array([0, 102, 5, 88, 0], float)        # 项目二起点区的"往上"（robot.UP）
    high = grasp_joints("--grasp-k", "0.35")
    assert np.allclose(high - base, 0.35 * up, atol=1.01)                 # 抓取位正好高 0.35 个 UP，别的没变
    r = be._cmd("hover", flags=("--grasp-k", "2.0"))
    assert not r["ok"] and r.get("refused_by") == "rt_launcher" and "范围" in r["error"]


@has_p2
def test_fit_writes_grasp_and_place_height_from_a_demo(fake, sandbox):
    import yaml

    od = sandbox / "lib/objects/probecase"
    od.mkdir()
    (od / "object.yaml").write_text(yaml.safe_dump(dict(schema_version=1, id="probecase", names=["测试盒"], grip={"mode": "force"})))
    assert "还没有示范" in capture.fit_demo(fake, "probecase")["error"]
    pts = [json.loads(line) for line in (ROOT / "agent/calibration/teach_points.jsonl").read_text().splitlines()]
    p1 = pts[0]
    up = np.array([0, 102, 5, 88], float)
    demo_grasp = [int(round(v)) for v in np.array(p1["grasp"][:4], float) + 0.4 * up] + [int(p1["grasp"][4])]
    (od / "demo.json").write_text(json.dumps(dict(
        grasp_joints=demo_grasp, release_joints=demo_grasp, hold_reading=1800, recorded="2026-12-06T00:00:00",
        located_px=dict(x=p1["box"]["center_ref"][0], y=p1["box"]["center_ref"][1], yaw=p1["box"]["angle_ref"]))))
    got = capture.fit_demo(fake, "probecase")
    # 手教点 1 上抬 0.4 个 UP。读回来不是正好 0.4：手教表是 26 个点的拟合，它在自己的手教点上高度就差 ±0.2 个 UP（标准差 0.21）
    assert got["ok"] and abs(got["grasp_k"] - 0.4) < 0.25 and got["place_k"] == pytest.approx(got["grasp_k"] + 0.1)
    saved = yaml.safe_load((od / "object.yaml").read_text())
    assert saved["grasp"]["k_up"] == got["grasp_k"] and saved["grasp"]["hold_reading"] == 1800 and saved["place"]["k_up"] == got["place_k"]
    # 软材质：不合到示范的指令，改用限力合爪
    saved.update(material="soft")
    (od / "object.yaml").write_text(yaml.safe_dump(saved, allow_unicode=True, sort_keys=False))
    assert capture.fit_demo(fake, "probecase")["ok"]
    assert yaml.safe_load((od / "object.yaml").read_text())["grip"]["mode"] == "full"


def test_material_is_written_into_the_object_library(sandbox):
    import yaml

    od = sandbox / "lib/objects/probecase"
    od.mkdir()
    (od / "object.yaml").write_text("# 手写的注释\nschema_version: 1\nid: probecase\nnames:\n- 测试盒\n- box\ngrip: {mode: force}\n")
    assert capture.set_material("probecase", "plastic") == "plastic" and capture.set_material("probecase", "metal") == "metal"       # 改写不重复
    text = (od / "object.yaml").read_text()
    y = yaml.safe_load(text)
    assert y["material"] == "metal" and y["names"] == ["测试盒", "box"] and text.startswith("# 手写的注释") and text.count("material:") == 1
    with pytest.raises(SystemExit):
        capture.set_material("probecase", "wood")


def test_a_missing_serial_port_is_not_reported_as_the_arm_holding_still():
    """真机 12-07 23:5x：从臂串口不在时 capture empty 停在读姿态，提示却说"机械臂停在这一步的位置、保持力矩"。串口没打开就说没连上、没动。"""
    gone = {"ok": False, "_no_result": True, "error": "命令没有返回 JSON：serial.serialutil.SerialException: [Errno 2] could not open port /dev/serial/by-path/x"}
    out = capture._stop("state", gone)
    assert out["stopped_at"] == "state" and "没连上、也没动" in out["next"] and "保持力矩" not in out["next"]
    assert "保持力矩" in capture._stop("park", {"ok": False, "error": "关节 2 没走到终点"})["next"]


def test_empty_photo_record_catches_a_swapped_photo_and_a_changed_park_pose(sandbox, monkeypatch):
    """空桌面照片不进 git，换了看不出来（12-08 00:38：停靠姿态换回去了，照片还是在另一个姿态拍的，两次没找到瓶子）。
    用之前和旁边的记录核对：没有记录、照片被换过、拍照姿态或停靠姿态的设置变了，都报出来，不拿来做差。只读文件，不碰硬件。"""
    sc = library.scene("desk_v1")
    img = sandbox / "lib/scenes/desk_v1/empty_start.png"
    assert "先拍空桌面" in library.empty_photo_problem(sc, "start")
    img.write_bytes(b"photo taken at park")
    assert "没有记录" in library.empty_photo_problem(sc, "start")
    rec = library.record_empty_photo(sc, "start", [1, 2, 3, 4, 5, 6])
    assert library.empty_photo_problem(sc, "start") is None and rec["view_pose"] == "park" and rec["park"]["joints"] == config.machine()["p2"]["park"]["joints"]
    img.write_bytes(b"photo copied in by hand")                    # 手动换了照片、没改记录
    assert "不是同一张" in library.empty_photo_problem(sc, "start")
    library.record_empty_photo(sc, "start", None)
    real = config.machine()
    moved = {**real, "p2": {**real["p2"], "park": {**real["p2"]["park"], "joints": [1510, 1516, 2620, 2964, 1502]}}}
    monkeypatch.setattr(config, "machine", lambda: moved)          # 停靠姿态改了、照片没重拍
    why = library.empty_photo_problem(sc, "start")
    assert "停靠姿态" in why and "1510" in why and "--replace" in why
    monkeypatch.setattr(config, "machine", lambda: real)
    assert library.empty_photo_problem(sc, "start") is None
    sc2 = {**sc, "regions": {**sc["regions"], "start": {**sc["regions"]["start"], "view_pose": "start"}}}
    assert "拍照姿态" in library.empty_photo_problem(sc2, "start") or "用 start" in library.empty_photo_problem(sc2, "start")


@pytest.mark.parametrize("grip_max,ceiling,ok", [(2573, 2573, True), (None, 2573, True), (2600, 2573, False), (2573, None, False)])
def test_demo_passes_grip_max_to_teleop_and_refuses_before_moving(monkeypatch, grip_max, ceiling, ok):
    """物体库顶层 grip_max（窄物体放宽夹爪上限，本人 2026-12-13 定）：遥操作那条命令带 --grip-max；超过 machine.yaml 的上限或上限没定 → 一条命令都不发。"""
    import yaml

    p = capture._objdir("cup") / "object.yaml"
    od = yaml.safe_load(p.read_text())
    od.pop("grip_max", None)
    od["grip"] = {"mode": "force"}
    if grip_max is not None:
        od["grip_max"] = grip_max
    p.write_text(yaml.safe_dump(od, allow_unicode=True, sort_keys=False))
    calls = []

    def command(name, **kwargs):
        calls.append((name, kwargs.get("flags", ())))
        return dict(ok=False, error="测试到这里为止")

    backend = SimpleNamespace(arm_state=lambda: dict(ok=True, pose="start"), _cmd=command, grip_ceiling=ceiling,
                              observe=lambda *_: SimpleNamespace(ok=False, detections=[]))
    monkeypatch.setattr(capture, "backend", lambda _: backend)
    got = capture.record_demo(library.scene("desk_v1"), "cup", lambda q: True)
    if not ok:
        assert got["stopped_at"] == "config" and "grip_max" in got["error"] and calls == []
        return
    teleop = next(f for n, f in calls if n == "teleop")
    assert ("--grip-max=2573" in teleop) == (grip_max is not None) and "--grip-cap" in teleop


@has_p2
def test_open_gripper_in_place_asks_first_and_moves_only_the_gripper(fake):
    """rt capture open：停放位上夹爪没张开（recover 只在起点区那边看手腕相机才自己张开，这里拒绝）。先问；不同意不动；同意只张开夹爪。"""
    be = capture.backend(fake)
    got = capture.open_gripper(fake, lambda q: pytest.fail("已经张开还问"))
    assert got["ok"] and got["moved"] is False
    assert be._cmd("grip", "close")["ok"]
    before = be._cmd("rtstate")["joints"]
    assert before[5] > 1500
    asked = []
    got = capture.open_gripper(fake, lambda q: asked.append(q) or False)
    assert not got["ok"] and "没动" in got["error"] and len(asked) == 1 and "夹指之间没有东西" in asked[0]
    assert be._cmd("rtstate")["joints"] == before
    got = capture.open_gripper(fake, YES)
    assert got["ok"] and got["moved"] and got["pose"] == "park", got
    assert got["joints"][:5] == before[:5] and got["joints"][5] < 1300
    assert [w for w in words(be) if w != "rtstate"] == ["grip", "grip"]


def test_open_needs_allow_motion_on_the_real_arm(rt, monkeypatch):
    monkeypatch.setenv("RT_BACKEND", "p2")
    monkeypatch.setattr(capture, "backend", lambda *_: pytest.fail("opened backend"))
    with pytest.raises(SystemExit, match="--allow-motion"):
        rt("capture", "open", "--yes")


def test_demo_refuses_before_moving_when_the_gripper_is_closed(monkeypatch):
    """示范要从夹爪张开开始：读到夹爪合着就停，不先带着它去停放位（2026-12-13 20:02 真机）；下一步指向 rt capture open，不是 recover。"""
    calls = []
    backend = SimpleNamespace(arm_state=lambda: dict(ok=True, pose="table", gripper="closed", detail={"joints": [2022, 1615, 1501, 2018, 1923, 1965]}),
                              _cmd=lambda *a, **k: calls.append(a) or pytest.fail("动了"), grip_ceiling=2573,
                              observe=lambda *_: pytest.fail("拍了"))
    monkeypatch.setattr(capture, "backend", lambda _: backend)
    got = capture.record_demo(library.scene("desk_v1"), "cup", lambda q: pytest.fail("问了"))
    assert not got["ok"] and got["stopped_at"] == "state" and "rt capture open" in got["next"] and calls == []


@has_p2
def test_capture_backend_does_not_inherit_another_objects_grip_max(fake):
    """采集目录一天一个、所有物体共用：上一个物体留在 adapter.json 里的 grip_max 不带到下一条采集命令。"""
    be = capture.backend(fake)
    be.out.mkdir(parents=True, exist_ok=True)
    (be.out / "adapter.json").write_text(json.dumps({"look_seq": 3, "grip_max": 2573, "grip_cap": "none"}))
    be = capture.backend(fake)
    assert "grip_max" not in json.loads((be.out / "adapter.json").read_text())
    be._cmd("rtstate")
    row = json.loads((be.out / "commands.jsonl").read_text().splitlines()[-1])
    assert not any("--grip-max" in f for f in row["flags"])
