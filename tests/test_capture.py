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
    # 新物体带登记照片的规矩（起点区至少两张、不在同一行）：这三张手教照片在第 195、246、238 行，满足
    assert st["objects"]["probecase"] == dict(photos=3, appearance=True, demo=False, detect="register_diff",
                                              photo_rule=dict(ok=True, rows=[195.2, 246.3, 238.2], spread=51.1)) and st["empty"] == dict(start=True, pad=True)
    assert od["registered"]["photo_rule"] == "start_two_rows"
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
        return SimpleNamespace(ok=True, detections=[SimpleNamespace(pose_px={"x": 42}, reachable=True, extra=dict(
            center_reachable=True, length=50.0, width=20.0, hist_score=0.9))])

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
    assert saved["located_detail"] == dict(center=[42, None], length=50.0, width=20.0, hist_score=0.9, center_reachable=True)
    # 杯子：合爪方式来自示范（width + source: demo），录示范带 --grip-lead 40；原来记成 None（2026-12-18 修）。老物体没有新物体的标记：2100
    assert saved["grip_limit"] == dict(mode="width", lead=capture.TELEOP_GRIP_LEAD, grip_max=2100, grip_max_source="stock")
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
    # 不高的示范（约 0.4，规则给 normal）：fit 不写悬停；高度在范围里，没有要本人选的
    assert got["hover"] is None and "hover" not in saved and "hover_rule" not in saved and "fit_decision" not in saved and "fit_k_up" not in saved["grasp"]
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


@pytest.mark.parametrize("grip_max,ceiling,marker,want", [
    (2573, 2573, None, 2573), (None, 2573, None, None), (2600, 2573, None, "config"), (2573, None, None, "config"),
    # 新物体（registered.demo_grip_max: ceiling，本人 2026-12-18 定）：放到 machine.yaml 的上限；比 fit 写过的 grip_max 优先；上限没定就不录
    (None, 2601, "ceiling", 2601), (2281, 2601, "ceiling", 2601), (None, None, "ceiling", "config"), (None, 2601, "wide", "config")])
def test_demo_passes_grip_max_to_teleop_and_refuses_before_moving(monkeypatch, grip_max, ceiling, marker, want):
    """物体库顶层 grip_max（窄物体放宽夹爪上限，本人 2026-12-13 定）：遥操作那条命令带 --grip-max；超过 machine.yaml 的上限或上限没定 → 一条命令都不发。
    新物体的标记 registered.demo_grip_max: ceiling：带 machine.yaml 的上限（去起始姿势那一条也带），确认的话里说上限是多少。"""
    import yaml

    p = capture._objdir("cup") / "object.yaml"
    od = yaml.safe_load(p.read_text())
    od.pop("grip_max", None)
    od["grip"] = {"mode": "force"}
    if grip_max is not None:
        od["grip_max"] = grip_max
    if marker is not None:
        od["registered"]["demo_grip_max"] = marker
    p.write_text(yaml.safe_dump(od, allow_unicode=True, sort_keys=False))
    calls, asked = [], []

    def command(name, **kwargs):
        calls.append((name, kwargs.get("flags", ())))
        return dict(ok=name == "start", error="测试到这里为止")

    backend = SimpleNamespace(arm_state=lambda: dict(ok=True, pose="table"), _cmd=command, grip_ceiling=ceiling,
                              observe=lambda *_: SimpleNamespace(ok=False, detections=[]))
    monkeypatch.setattr(capture, "backend", lambda _: backend)
    got = capture.record_demo(library.scene("desk_v1"), "cup", lambda q: asked.append(q) or True)
    if want == "config":
        assert got["stopped_at"] == "config" and ("grip_max" in got["error"]) and calls == [], got
        return
    start = next(f for n, f in calls if n == "start")
    teleop = next(f for n, f in calls if n == "teleop")
    flag = f"--grip-max={want}"
    assert (flag in teleop) == (want is not None) and (flag in start) == (want is not None) and "--grip-cap" in teleop
    assert sum(str(f).startswith("--grip-max") for f in teleop) == (want is not None)            # 只带一个上限
    assert f"夹爪最多合到 {want or 2100}" in asked[-1], asked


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


# ---- 录示范之前没定位到物体就停下（本人 2026-12-18 定）----
def _located(ok=True, dets=(), error=None, detail=None):
    return SimpleNamespace(ok=ok, error=error, detections=list(dets), image="img.png", camera={"status": "ok"}, detail=detail or {})


def _det(center_reachable=True, reachable=True):
    return SimpleNamespace(pose_px={"x": 300.0, "y": 200.0, "yaw": 10.0}, reachable=reachable,
                           extra=dict(center_reachable=center_reachable, length=80.0, width=20.0, hist_score=0.8))


def _demo_backend(monkeypatch, obs):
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
        return obs

    monkeypatch.setattr(capture, "backend", lambda _: SimpleNamespace(arm_state=lambda: dict(ok=True, pose="park"), _cmd=command, observe=observe))
    monkeypatch.setattr(demo, "summarise", lambda _: dict(ok=True, hold_reading=1800, hold_command=1830, gripper_open=1200, grasp_joints=[], release_joints=[]))
    return od, calls


@pytest.mark.parametrize("obs,code,word", [
    (_located(), "demo_object_not_located", "not_found"),
    (_located(detail={"reason": "outside_region", "center_ref": [100, 50]}), "demo_object_not_located", "outside_region"),
    (_located(ok=False, error="empty_photo_stale", detail={"error": "空桌面照片和记录对不上"}), "demo_locate_failed", "empty_photo_stale"),
    (_located(ok=False, error="camera_moved"), "demo_locate_failed", "camera_moved"),
    (_located(dets=[_det(center_reachable=False)]), "demo_object_out_of_coverage", "覆盖"),
    (_located(dets=[SimpleNamespace(pose_px={"x": 1.0, "y": 2.0}, reachable=True, extra={})]), "demo_object_out_of_coverage", "没有"),
])
def test_demo_refuses_before_teleop_when_object_not_located(rt, monkeypatch, sandbox, obs, code, word):
    """N02 两次（2026-12-13）：定位没找到筷子照样录完，示范里 located_px 是空的，fit 时才发现。现在拍照之后、去起始姿势之前就停下：不录、不存。"""
    from nexarm_rt import cli

    od, calls = _demo_backend(monkeypatch, obs)
    monkeypatch.setattr(cli, "_confirm", YES)
    got = rt("capture", "demo", "--object", "cup")
    assert not got["ok"] and got["stopped_at"] == "locate" and got["code"] == code and word in got["error"] + str(got.get("observe_error")), got
    assert calls == ["start_photo"] and got["image"] == "img.png" and "rt capture demo" in got["next"]
    assert not (od / "demo.json").exists() and not (od / "demos").exists()
    rows = [json.loads(line) for line in (capture.session() / "capture.jsonl").read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["demo_refused"] and rows[0]["code"] == code and rows[0]["object"] == "cup"


def test_trial_demo_still_runs_without_a_location(rt, monkeypatch, sandbox):
    """试录（--trial，不进库）照旧：没定位到也能空着夹爪走一遍。"""
    from nexarm_rt import cli

    od, calls = _demo_backend(monkeypatch, _located())
    monkeypatch.setattr(cli, "_confirm", YES)
    got = rt("capture", "demo", "--object", "cup", "--trial")
    assert got["ok"] and got["trial"] and got["located_px"] is None and calls == ["start_photo", "start", "teleop"]
    assert not (od / "demo.json").exists()


def test_demo_judges_coverage_by_the_centre_not_by_the_aim_point(rt, monkeypatch, sandbox):
    """瞄瓶底点 / 落点修正的物体：瞄的点出了覆盖范围（det.reachable false），轮廓中心还在里面。fit 用的是中心：照样录，记下定位的细节。"""
    from nexarm_rt import cli

    od, calls = _demo_backend(monkeypatch, _located(dets=[_det(center_reachable=True, reachable=False)]))
    monkeypatch.setattr(cli, "_confirm", YES)
    got = rt("capture", "demo", "--object", "cup")
    assert got["ok"] and calls == ["start_photo", "start", "teleop"], got
    saved = json.loads((od / "demo.json").read_text())
    assert saved["located_px"] == {"x": 300.0, "y": 200.0, "yaw": 10.0}
    assert saved["located_detail"] == dict(center=[300.0, 200.0], length=80.0, width=20.0, hist_score=0.8, center_reachable=True)


# ---- 老物体录示范的开关不变（新物体的标记只有 _process_photo 写）----
OLD_OBJECTS = {"medbox_a": (), "cup": ("--grip-cap", "none", "--grip-lead", 40), "toner": ("--grip-cap", "none", "--grip-lead", 40),
               "plush": ("--grip-cap", "none", "--grip-lead", 40)}


@pytest.mark.parametrize("oid", sorted(OLD_OBJECTS))
def test_old_objects_record_demos_with_the_same_flags_as_before(monkeypatch, oid):
    import yaml

    real = yaml.safe_load((config.REPO / "libraries/objects" / oid / "object.yaml").read_text())
    assert "demo_grip_max" not in (real.get("registered") or {}) and "grip_max" not in real      # 仓库里的物体库没被改
    calls, asked = [], []
    backend = SimpleNamespace(arm_state=lambda: dict(ok=True, pose="start"), grip_ceiling=2601, observe=lambda *_: pytest.fail("老物体在沙盒里没有外观，不该拍"),
                              _cmd=lambda name, **kw: calls.append((name, kw.get("flags", ()))) or dict(ok=False, error="测试到这里为止"))
    monkeypatch.setattr(capture, "backend", lambda _: backend)
    got = capture.record_demo(library.scene("desk_v1"), oid, lambda q: asked.append(q) or True)
    assert got["stopped_at"] == "teleop" and calls == [("teleop", OLD_OBJECTS[oid])], calls
    assert "夹爪最多合到 2100（项目二原来的上限）" in asked[-1]


def test_new_objects_are_marked_for_the_demo_grip_ceiling_when_created(sandbox):
    """_process_photo 是唯一建 object.yaml 的地方：新物体写 registered.demo_grip_max: ceiling。已有的物体库条目不改。"""
    import cv2
    import yaml

    sc = library.scene("desk_v1")
    empty = np.full((360, 640, 3), 120, np.uint8)
    cv2.imwrite(str(sandbox / "lib/scenes/desk_v1/empty_start.png"), empty)
    library.record_empty_photo(sc, "start", None, by="test")
    img = empty.copy()
    cv2.rectangle(img, (280, 190), (340, 215), (30, 60, 200), -1)
    photo = sandbox / "shot.png"
    cv2.imwrite(str(photo), img)
    got = capture._process_photo(sc, "newthing", "start", photo, None, None, ["新东西"])
    assert got["ok"] and got["accepted"], got
    od = yaml.safe_load((sandbox / "lib/objects/newthing/object.yaml").read_text())
    assert od["registered"]["demo_grip_max"] == "ceiling" and od["registered"]["demo"] is None
    before = (sandbox / "lib/objects/newthing/object.yaml").read_text()
    photo2 = sandbox / "shot2.png"
    cv2.imwrite(str(photo2), img)
    assert capture._process_photo(sc, "newthing", "start", photo2, None, None, None)["accepted"]       # 第二张：不重建 object.yaml
    assert (sandbox / "lib/objects/newthing/object.yaml").read_text() == before


def _photo_box(sandbox):
    """空桌面 + 一个往指定位置画一块（可带一小块碎块）再登记的函数。"""
    import cv2

    sc = library.scene("desk_v1")
    empty = np.full((360, 640, 3), 120, np.uint8)
    cv2.imwrite(str(sandbox / "lib/scenes/desk_v1/empty_start.png"), empty)
    library.record_empty_photo(sc, "start", None, by="test")
    seq = iter(range(100))

    def shoot(cx, cy, affine=None, fragment=None, oid="newthing"):
        img = empty.copy()
        cv2.rectangle(img, (cx - 30, cy - 12), (cx + 30, cy + 12), (30, 60, 200), -1)
        if fragment:
            cv2.rectangle(img, (cx + 30 + fragment, cy - 4), (cx + 30 + fragment + 8, cy + 4), (30, 60, 200), -1)
        photo = sandbox / f"shot{next(seq)}.png"
        cv2.imwrite(str(photo), img)
        return capture._process_photo(sc, oid, "start", photo, affine, None, ["新东西"])

    return sc, shoot


def test_new_objects_need_two_start_photos_in_different_rows_before_fit(sandbox, monkeypatch):
    """本人 2026-12-18 定（RT-New 冻结前）：新物体起点区的登记照片至少两张、不在同一行（基准画面差 40 行以上），fit 之前查。
    不满足时 fit 什么都不写（photo_rule_unmet），补拍一张就行，示范不用重录。只换左右不算；行按拍照时的相机对齐换回基准画面算。"""
    import yaml

    sc, shoot = _photo_box(sandbox)
    got = shoot(300, 232)
    assert got["accepted"] and got["photo_rule"]["ok"] is False and "1 张" in got["photo_rule"]["need"] and "换一行" in got["next"], got
    p = sandbox / "lib/objects/newthing/object.yaml"
    assert yaml.safe_load(p.read_text())["registered"]["photo_rule"] == "start_two_rows"
    (sandbox / "lib/objects/newthing/demo.json").write_text(json.dumps(dict(
        grasp_joints=[2000, 1600, 1500, 2100, 2065], release_joints=[1700, 1650, 2500, 2850, 1600], hold_reading=1800, hold_command=1830,
        recorded="2026-12-18T10:00:00", located_px=dict(x=300.0, y=232.0, yaw=0.0))))
    monkeypatch.setattr(capture, "P2Backend", type("B", (_FitBackend,), dict(K=0.4)))
    before = p.read_bytes()
    fit = capture.fit_demo(sc, "newthing")
    assert not fit["ok"] and fit["code"] == "photo_rule_unmet" and p.read_bytes() == before and "示范不用重录" in fit["next"], fit

    got = shoot(360, 240)                                         # 换了左右，行只差 8：还是不算
    assert got["photo_rule"]["ok"] is False and got["photo_rule"]["spread"] == 8.0 and "同一行" in got["photo_rule"]["need"], got
    assert capture.fit_demo(sc, "newthing")["code"] == "photo_rule_unmet" and p.read_bytes() == before
    st = capture.status(sc)["objects"]["newthing"]["photo_rule"]
    assert st["ok"] is False and st["rows"] == [232.0, 240.0]

    got = shoot(320, 170)                                         # 换到另一行（差 70）
    assert got["photo_rule"]["ok"] is True and got["photo_rule"]["spread"] == 70.0 and "换一行" not in got["next"], got
    fit = capture.fit_demo(sc, "newthing")
    assert fit["ok"] and yaml.safe_load(p.read_text())["grasp"]["k_up"] == 0.4, fit

    # 行按拍照时的相机对齐换回基准画面算：照片里差 70 行，对齐是 y → 0.5 y + 100，基准画面只差 35 行，不算；差 140 行的才算
    half = [[1.0, 0.0, 0.0], [0.0, 0.5, 100.0]]
    assert shoot(300, 150, affine=half, oid="squashed")["photo_rule"]["ok"] is False
    got = shoot(320, 220, affine=half, oid="squashed")
    assert got["photo_rule"]["rows"] == [175.0, 210.0] and got["photo_rule"]["ok"] is False, got
    got = shoot(310, 290, affine=half, oid="squashed")
    assert got["photo_rule"]["rows"] == [175.0, 210.0, 245.0] and got["photo_rule"]["ok"] is True, got


def test_old_objects_and_unknown_photo_rules(fitbox):
    """老物体（没有 registered.photo_rule）照旧：fit 不查照片。规矩写了不认识的值：不猜，fit 拒绝。"""
    got, od = fitbox.fit(0.4)
    assert got["ok"] and "photo_rule" not in od["registered"]
    fitbox.write(registered=dict(scene="desk_v1", date="2026-12-18", by="rt capture", demo=None, photo_rule="three_rows"))
    before = fitbox.path.read_bytes()
    got, _ = fitbox.fit(0.4)
    assert got["code"] == "photo_rule_unmet" and "只认 start_two_rows" in got["error"] and fitbox.path.read_bytes() == before


def test_registration_warns_about_fragments_next_to_the_object_but_accepts_the_photo(sandbox):
    """碎块提醒（本人 2026-12-18 定，只提醒、不拦）：选中的那一块旁边 12 像素以内还有变化块，照片照收，结果里带 warning、登记记录里记下碎块。"""
    sc, shoot = _photo_box(sandbox)
    got = shoot(300, 232, fragment=12)
    assert got["ok"] and got["accepted"] and len(got["fragments"]) == 1 and "黄圈" in got["warning"], got
    reg = json.loads((sandbox / "lib/objects/newthing/registration.json").read_text())
    assert reg["photos"][0]["fragments"] == got["fragments"] and got["fragments"][0]["area"] < 150
    clean = shoot(320, 170)
    assert clean["accepted"] and "fragments" not in clean and "warning" not in clean
    assert "fragments" not in json.loads((sandbox / "lib/objects/newthing/registration.json").read_text())["photos"][1]
    assert capture.status(sc)["objects"]["newthing"]["photo_fragments"] == {"photos/01.png": [got["fragments"][0]["area"]]}
    assert _log_rows("photo_accepted")[0]["fragments"] == got["fragments"] and _log_rows("photo_accepted")[1]["fragments"] == []


# ---- fit：悬停、夹爪上限、高度出范围（本人 2026-12-18 定）。不起启动器：rtdemofit 的结果直接给 ----
class _FitBackend(capture.P2Backend):
    K, CEILING = 0.4, 2601

    def __init__(self, run_dir, scene, fake=False):          # 不查项目二在不在：fit 只用 rtdemofit 的数和 machine.yaml 的上限
        self.out, self.grip_ceiling, self.fake = Path(run_dir) / "p2", self.CEILING, fake

    def _cmd(self, *words, **kw):
        assert words[0] == "rtdemofit"
        return dict(ok=True, grasp_k=self.K, grasp_residual=[1, -2, 3, 0], hover_k=0.81)


@pytest.fixture
def fitbox(sandbox, monkeypatch):
    """一个新物体 probecase（_process_photo 建的样子）和它的一条示范；fit(k) 按给的抓取高度跑一次 fit。"""
    import yaml

    d = sandbox / "lib/objects/probecase"
    d.mkdir()
    scene = library.scene("desk_v1")

    class Box:
        path = d / "object.yaml"

        def write(self, **extra):
            od = dict(schema_version=1, id="probecase", names=["测试件"], material="plastic",
                      registered=dict(scene="desk_v1", date="2026-12-18", by="rt capture", demo=None, demo_grip_max="ceiling"),
                      detect={"method": "register_diff"}, align={"mode": "none"}, grip={"mode": "force"})
            od.update(extra)
            self.path.write_text(yaml.safe_dump(od, allow_unicode=True, sort_keys=False))

        def demo(self, hold_reading=1800, hold_command=1830, demo_limit=2601, recorded="2026-12-18T10:00:00"):
            (d / "demo.json").write_text(json.dumps(dict(
                grasp_joints=[2000, 1600, 1500, 2100, 2065], release_joints=[1700, 1650, 2500, 2850, 1600], hold_reading=hold_reading,
                hold_command=hold_command, recorded=recorded, located_px=dict(x=300.0, y=200.0, yaw=0.0),
                grip_limit=dict(mode="force", lead=40, grip_max=demo_limit, grip_max_source="ceiling"))))

        def od(self):
            return yaml.safe_load(self.path.read_text())

        def fit(self, k, ceiling=2601, **kw):
            monkeypatch.setattr(capture, "P2Backend", type("B", (_FitBackend,), dict(K=k, CEILING=ceiling)))
            got = capture.fit_demo(scene, "probecase", **kw)
            return got, self.od()

    b = Box()
    b.write()
    b.demo()
    return b


def _log_rows(kind):
    p = capture.session() / "capture.jsonl"
    rows = [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
    return [r for r in rows if r["kind"] == kind]


@pytest.mark.parametrize("k,hover", [(0.7, None), (0.81, "high"), (1.054, "high")])
def test_fit_writes_hover_high_from_the_rule_only_for_tall_demos(fitbox, k, hover):
    """示范高度超过 NORMAL_K_MAX（0.8）→ 规则 tall_hover_high 给 high：fit 写 hover: high 和 hover_rule。写出来的物体库和规则一致（N01：1.054）。"""
    from nexarm_rt import strategy
    from nexarm_rt.backends.p2 import P2Backend

    got, od = fitbox.fit(k)
    assert got["ok"] and od.get("hover") == hover and got["hover"] == hover and "fit_decision" not in od, got
    assert od.get("hover_rule") == got["hover_rule"] == ("tall_hover_high@1" if hover else None)
    assert od["grasp"]["k_up"] == round(k, 2) and "fit_k_up" not in od["grasp"] and od["place"]["k_up"] == round(round(k, 2) + 0.1, 2)
    e = strategy.explain(od, None, None, P2Backend._variant_fields(od, {}, None))
    assert e["agrees"], (e["method"], e["pinned"])


def test_refit_removes_only_the_hover_that_fit_wrote(fitbox):
    got, od = fitbox.fit(1.054)
    assert od["hover"] == "high" and od["hover_rule"] == "tall_hover_high@1"
    got, od = fitbox.fit(0.4)                              # 重新录了一条不高的示范：fit 写的那个删掉
    assert got["ok"] and "hover" not in od and "hover_rule" not in od and any("hover" in n for n in got["notes"]), got

    fitbox.write(hover="high", hover_extra_k=0.5)          # 手写的（没有 hover_rule）：留着，说一声
    got, od = fitbox.fit(0.4)
    assert od["hover"] == "high" and "hover_rule" not in od and any("手写" in n for n in got["notes"]), got
    fitbox.write(hover_extra_k=0.5)
    got, od = fitbox.fit(0.4)                              # 不抬高悬停又写着 hover_extra_k：定位时会被拒绝，提前说
    assert "hover" not in od and any("hover_extra_k" in n for n in got["notes"]), got


@pytest.mark.parametrize("k,want", [(0.7, None), (0.81, "landing_field"), (1.054, "landing_field")])
def test_fit_turns_the_landing_correction_on_for_tall_new_objects(fitbox, sandbox, k, want):
    """本人 2026-12-18 定：新物体立着时落点修正默认开。没分摆法的物体靠"示范高"认（规则 tall_landing_correct）：fit 写 aim_correct 和 aim_correct_rule，
    适配器认这个值，写出来的物体库和规则一致（N01 当时是手写的，记了一次手改配置）。不高的不写。"""
    from nexarm_rt import strategy
    from nexarm_rt.backends.p2 import LANDING_FIELD_FILE, P2Backend

    assert (sandbox / "lib/scenes/desk_v1" / LANDING_FIELD_FILE).exists()            # 场在场景库里、进 git，测试的库拷了一份
    got, od = fitbox.fit(k)
    assert got["ok"] and od.get("aim_correct") == got["aim_correct"] == want, got
    assert od.get("aim_correct_rule") == got["aim_correct_rule"] == ("tall_landing_correct@1" if want else None)
    assert not any("landing_field" in n for n in got.get("notes", [])), got
    fields = P2Backend._variant_fields(od, {}, None)
    P2Backend.aim_correct_ok(fields["aim_correct"])
    assert fields["aim_correct"] == want and strategy.explain(od, None, None, fields)["agrees"]
    assert _log_rows("fit")[-1]["aim_correct"] == want


def test_fit_owns_only_the_landing_correction_it_wrote(fitbox, sandbox):
    """归属和悬停一样：fit 写的（带 aim_correct_rule）重新 fit 出不高的示范时删掉；手写的不动、不接管；分了摆法的不写，只提示写在哪。
    场景库里没有落点误差场时照写，但说一声定位时会被拒绝（不悄悄不写，也不悄悄不修）。"""
    (sandbox / "lib/scenes/desk_v1/landing_field.json").unlink()            # 例如 RT-New 的隔离库忘了拷场
    got, od = fitbox.fit(1.054)
    assert od["aim_correct"] == "landing_field" and any("landing_field_missing" in n for n in got["notes"]), got
    got, od = fitbox.fit(0.4)
    assert "aim_correct" not in od and "aim_correct_rule" not in od and any("aim_correct" in n for n in got["notes"]), got

    fitbox.write(aim_correct="landing_field")                              # 手写的：不高的示范也留着，说一声
    got, od = fitbox.fit(0.4)
    assert od["aim_correct"] == "landing_field" and "aim_correct_rule" not in od and any("手写" in n and "aim_correct" in n for n in got["notes"]), got
    got, od = fitbox.fit(1.054)                                            # 手写的和规则一致：不补 aim_correct_rule
    assert od["aim_correct"] == "landing_field" and "aim_correct_rule" not in od
    got, od = fitbox.fit(0.4)
    assert od["aim_correct"] == "landing_field"                           # 所以下一次不高的示范也不会删它

    fitbox.write(registered=dict(scene="desk_v1", date="2026-12-18", by="rt capture", demo=None, demo_pose="upright"),
                 poses=dict(upright=dict(hover="high"), lying=dict(grasp=dict(mode="guarded", start_k=0.35))))
    got, od = fitbox.fit(1.054)
    assert got["ok"] and "aim_correct" not in od and "poses.upright" in got["aim_hint"] and "aim_correct: landing_field" in got["aim_hint"], got
    fitbox.write(registered=dict(scene="desk_v1", date="2026-12-18", by="rt capture", demo=None, demo_pose="upright"),
                 poses=dict(upright=dict(hover="high", aim_correct="landing_field"), lying=dict(grasp=dict(mode="guarded", start_k=0.35))))
    got, od = fitbox.fit(1.054)
    assert got["ok"] and "aim_hint" not in got and "aim_correct" not in od


def test_fit_never_takes_over_a_hand_written_hover(fitbox):
    """审查 1：手写的 hover: high 碰上高示范，fit 不补 hover_rule（补了就成了 fit 写的，下一次不高的示范会把它删掉）。"""
    fitbox.write(hover="high", hover_extra_k=0.5)
    got, od = fitbox.fit(1.054)
    assert got["ok"] and od["hover"] == "high" and "hover_rule" not in od and got["hover_rule"] is None, got
    assert any("一致" in n and "手写" in n for n in got["notes"]) and od["grasp"]["k_up"] == 1.05
    got, od = fitbox.fit(0.4)                              # 重新 fit 出不高的：手写的照样留着
    assert got["ok"] and od["hover"] == "high" and od["hover_extra_k"] == 0.5 and "hover_rule" not in od, got
    assert not any("去掉了上一次 fit 写的 hover" in n for n in got["notes"])


def test_fit_keeps_a_hand_written_hover_that_disagrees_with_the_rule_and_says_how_to_change_it(fitbox):
    """手写的不是 high、规则要 high：留着手写的，范围按它算；出范围时问题和结果里说可以改成 high 再 fit。"""
    fitbox.write(hover="normal")
    before = fitbox.path.read_bytes()
    got, _ = fitbox.fit(1.054)
    assert got["code"] == "k_out_of_range" and got["range"] == [-0.3, 0.8] and fitbox.path.read_bytes() == before
    assert "hover: normal" in got["hover_hint"] and "改成 high" in got["hover_hint"] and got["hover_hint"] in got["next"]
    asked = []
    got, od = fitbox.fit(1.054, decide=lambda text, choices: (asked.append(text), "clamp")[1])
    assert got["ok"] and od["hover"] == "normal" and "hover_rule" not in od and od["grasp"]["k_up"] == 0.8, got
    assert got["hover_hint"] in asked[0]


def test_fit_leaves_the_hover_of_objects_with_poses_alone(fitbox):
    """分了摆法的物体（瓶子）：顶层的 hover 会合并到每个摆法上（躺着的往下探也会抬高），fit 不写；高度范围按示范那个摆法的悬停算。"""
    fitbox.write(registered=dict(scene="desk_v1", date="2026-12-06", by="rt capture", demo="2026-12-06T23:01:42", demo_pose="upright"),
                 poses=dict(upright=dict(hover="high"), lying=dict(grasp=dict(mode="guarded", start_k=0.35))))
    got, od = fitbox.fit(1.77)
    assert got["ok"] and "hover" not in od and "hover_rule" not in od and "poses" in got["hover_skipped"], got
    assert od["grasp"]["k_up"] == 1.77 and "fit_decision" not in od and "hover_hint" not in got


def test_fit_out_of_range_on_an_object_with_poses_says_the_rule_wanted_a_high_hover(fitbox):
    """审查 3：分了摆法、示范那个摆法没写 hover: high 的高示范：规则的抬高悬停被跳过，范围只到 0.8。
    除了夹到边界（比示范低约 5 cm），另一条路是在 poses.<示范的摆法> 写 hover: high 再 fit：问题和结果里都要说。"""
    fitbox.write(registered=dict(scene="desk_v1", date="2026-12-18", by="rt capture", demo=None, demo_pose="upright"),
                 poses=dict(upright=dict(), lying=dict(grasp=dict(mode="guarded", start_k=0.35))))
    before = fitbox.path.read_bytes()
    got, _ = fitbox.fit(1.054)
    assert got["code"] == "k_out_of_range" and got["range"] == [-0.3, 0.8] and fitbox.path.read_bytes() == before
    assert "poses" in got["hover_skipped"] and "poses.upright" in got["hover_hint"] and "hover: high" in got["hover_hint"], got
    asked = []
    got, od = fitbox.fit(1.054, decide=lambda text, choices: (asked.append(text), "give_up")[1])
    assert got["gave_up"] and "poses.upright" in got["hover_hint"] and "poses" in got["hover_skipped"] and "poses.upright" in asked[0]


def test_fit_widens_the_grip_limit_to_the_demo_command_only_above_2100(fitbox):
    """合到示范的指令、指令超过 2100：写 grip_max = 这个指令（N01：2281）。之后定位时 grip_cap_ok、grip_max_ok 都过。"""
    from nexarm_rt.backends.p2 import P2Backend

    fitbox.demo(hold_reading=2241, hold_command=2281)
    got, od = fitbox.fit(0.4)
    assert od["grip"] == dict(mode="width", cap=2281, judge="lead", source="demo") and od["grip_max"] == got["grip_max"] == 2281
    assert od["grip_max_source"] == dict(by="rt capture fit", demo_command=2281, demo_limit=2601, at_limit=False)
    f = P2Backend._variant_fields(od, {}, None)
    P2Backend.grip_cap_ok(f)
    P2Backend.grip_max_ok(f, 2601)

    fitbox.demo(hold_reading=2575, hold_command=2601)       # N02：示范被上限挡住
    got, od = fitbox.fit(0.4)
    assert od["grip_max"] == 2601 and od["grip_max_source"]["at_limit"] is True and any("上限" in n for n in got["notes"])

    fitbox.demo(hold_reading=2010, hold_command=2050)       # 重录以后 2100 以内：删掉 fit 写的
    got, od = fitbox.fit(0.4)
    assert "grip_max" not in od and "grip_max_source" not in od and od["grip"]["cap"] == 2050 and got["grip_max"] is None


def test_fit_handles_a_hand_written_grip_max(fitbox):
    fitbox.write(grip_max=2573)
    fitbox.demo(hold_command=2050)
    got, od = fitbox.fit(0.4)
    assert od["grip_max"] == 2573 and "grip_max_source" not in od and any("手写" in n for n in got["notes"])      # 用不上也不删
    fitbox.demo(hold_reading=2241, hold_command=2281)
    got, od = fitbox.fit(0.4)
    assert od["grip_max"] == 2281 and od["grip_max_source"]["by"] == "rt capture fit" and any("2573" in n for n in got["notes"])


@pytest.mark.parametrize("ceiling,hold,code", [(2601, 2700, "grip_above_ceiling"), (None, 2281, "grip_ceiling_invalid")])
def test_fit_refuses_a_demo_command_above_the_ceiling_and_writes_nothing(fitbox, ceiling, hold, code):
    fitbox.demo(hold_reading=hold - 40, hold_command=hold)
    before = fitbox.path.read_bytes()
    got, _ = fitbox.fit(0.4, ceiling=ceiling)
    assert not got["ok"] and got["code"] == code and str(hold) in got["error"] and fitbox.path.read_bytes() == before


def test_fit_soft_objects_never_get_a_grip_max_and_too_narrow_ones_stop(fitbox):
    """软的（合到底）：不写 grip_max（启动器不许 --grip-full 带 --grip-max），fit 写过的删掉。示范夹住时读数已经到合到底算夹空的门槛 → 停下等人。"""
    from nexarm_rt.backends import p2_launch

    assert capture._launcher_consts()[1] == p2_launch.FULL_EMPTY_MIN == 2091
    fitbox.write(material="soft", grip_max=2281, grip_max_source=dict(by="rt capture fit", demo_command=2281, demo_limit=2601, at_limit=False))
    fitbox.demo(hold_reading=2073, hold_command=2100)       # 挂件的示范
    got, od = fitbox.fit(0.01)
    assert got["ok"] and od["grip"]["mode"] == "full" and "grip_max" not in od and "grip_max_source" not in od, got
    fitbox.demo(hold_reading=2095, hold_command=2130)
    before = fitbox.path.read_bytes()
    got, _ = fitbox.fit(0.01)
    assert not got["ok"] and got["status"] == "needs_operator" and got["code"] == "soft_too_narrow_for_full_close" and fitbox.path.read_bytes() == before


def test_fit_out_of_range_without_a_decision_writes_nothing(fitbox):
    """N02（筷子）：抓取 −0.39、松手 −0.29，下限 −0.3。没有终端、没带 --out-of-range：什么都不写，告诉人两个选项和重跑的命令。"""
    before = fitbox.path.read_bytes()
    got, _ = fitbox.fit(-0.386)
    assert not got["ok"] and got["code"] == "k_out_of_range" and fitbox.path.read_bytes() == before
    assert got["grasp_k_fit"] == -0.39 and got["place_k_fit"] == -0.29 and got["range"] == [-0.3, 0.8] and got["hover_high"] is False
    assert set(got["options"]) == {"clamp", "give_up"} and "-0.3" in got["options"]["clamp"] and "-0.2" in got["options"]["clamp"]
    assert any("--out-of-range clamp" in c for c in got["rerun"]) and any("--out-of-range give_up" in c for c in got["rerun"])
    assert all("--object probecase" in c for c in got["rerun"]) and _log_rows("fit_decision") == []


def test_fit_rerun_commands_carry_the_library_and_backend_they_ran_with(fitbox, sandbox, monkeypatch):
    """审查 5：RT-New 试点各用各的库（RT_LIB_DIR）：打印的重跑命令要带上，照抄才读得到同一份库；默认的库和后端不带。"""
    import shlex

    got, _ = fitbox.fit(-0.386)
    for c in got["rerun"]:
        words = shlex.split(c)
        assert words[0] == f"RT_LIB_DIR={sandbox / 'lib'}" and words[1] == "RT_BACKEND=mock" and words[2] == ".venv/bin/rt", c
        assert "RT_ALLOW_HARDWARE" not in c
    monkeypatch.setenv("RT_LIB_DIR", str(capture.config.REPO / "libraries"))
    monkeypatch.delenv("RT_BACKEND")
    assert capture._rerun_prefix() == ""


def test_fit_clamp_reproduces_the_n02_numbers_and_records_the_decision(fitbox):
    got, od = fitbox.fit(-0.386, out_of_range="clamp", why="本人：筷子贴着桌面，夹到下限")
    assert got["ok"] and od["grasp"]["k_up"] == -0.3 and od["grasp"]["fit_k_up"] == -0.39
    assert od["place"]["k_up"] == -0.2 and od["place"]["fit_k_up"] == -0.29 and got["grasp_k"] == -0.3 and got["place_k"] == -0.2
    dec = od["fit_decision"]
    assert dec["code"] == "k_out_of_range" and dec["action"] == "clamp" and dec["by"] == "operator" and dec["via"] == "flag"
    assert dec["demo"] == "2026-12-18T10:00:00" and dec["range"] == [-0.3, 0.8] and dec["hover_high"] is False and dec["why"].startswith("本人")
    assert dec["grasp"] == dict(fit=-0.39, used=-0.3) and dec["place"] == dict(fit=-0.29, used=-0.2) and dec["at"]
    rows = _log_rows("fit_decision")
    assert len(rows) == 1 and rows[0]["object"] == "probecase" and rows[0]["action"] == "clamp"

    got, od = fitbox.fit(0.2, out_of_range="clamp")         # 重录以后在范围里：带了也不用，上一次的决定删掉
    assert got["ok"] and "fit_decision" not in od and od["grasp"]["k_up"] == 0.2 and "fit_k_up" not in od["grasp"]
    assert any("没用上" in n for n in got["notes"]) and any("fit_decision" in n for n in got["notes"])
    got, od = fitbox.fit(0.3, why="只给了理由")             # 审查 2：只带 --why、高度在范围里：也说一声没记下
    assert got["ok"] and "fit_decision" not in od and any("--why" in n and "没用上" in n for n in got["notes"]), got


@pytest.mark.parametrize("k,hover,grasp,place", [(2.45, "high", 2.4, 2.4), (0.75, None, 0.75, 0.8), (0.8, None, 0.8, 0.8)])
def test_fit_clamp_also_covers_the_place_height(fitbox, k, hover, grasp, place):
    """松手高度 = 抓取 + 0.1 也要在范围里：高的（2.45，抬高悬停上限 2.4）两个都夹到 2.4；不高的 0.75 / 0.8 松手 0.85 / 0.9 出了 0.8。"""
    before = fitbox.path.read_bytes()
    got, _ = fitbox.fit(k)
    assert got["code"] == "k_out_of_range" and fitbox.path.read_bytes() == before
    got, od = fitbox.fit(k, out_of_range="clamp")
    assert od.get("hover") == hover and od["grasp"]["k_up"] == grasp and od["place"]["k_up"] == place, od
    assert od["fit_decision"]["range"] == [-0.3, 2.4 if hover else 0.8]
    lost = place - grasp < capture.PLACE_CLEARANCE_K          # 审查 4：松手也被夹住、余量没了要说
    assert any("余量" in n for n in got.get("notes", [])) == lost, got


def test_fit_says_when_clamping_eats_the_release_clearance(fitbox):
    """审查 4：抓取 0.8、松手 0.9 → 夹到边界后松手 = 抓取：选之前（问题、选项）就说余量没了。"""
    got, _ = fitbox.fit(0.8)
    assert "余量" in got["options"]["clamp"] and "0.00" in got["options"]["clamp"], got
    asked = []
    got, od = fitbox.fit(0.8, decide=lambda text, choices: (asked.append(text), "clamp")[1])
    assert "注意" in asked[0] and "0.00 UP" in asked[0] and od["place"]["k_up"] == od["grasp"]["k_up"] == 0.8
    asked.clear()
    fitbox.fit(-0.386, decide=lambda text, choices: (asked.append(text), "clamp")[1])     # N02：松手照样比抓取高 0.1，不说
    assert "注意" not in asked[0]


def test_fit_give_up_marks_the_object_unusable_without_heights(fitbox):
    got, od = fitbox.fit(-0.386, out_of_range="give_up", why="放弃")
    assert got["ok"] and got["gave_up"] and "grasp" not in od and "place" not in od
    assert od["unusable"]["reason"] == "k_out_of_range" and od["unusable"]["decided"]["action"] == "give_up"
    assert od["fit_decision"]["grasp"] == dict(fit=-0.39, used=None) and od["registered"]["demo"] is None
    got, od = fitbox.fit(0.3)                               # 重录、重新 fit 在范围里：放弃时写的 unusable 去掉
    assert got["ok"] and "unusable" not in od and "fit_decision" not in od and od["grasp"]["k_up"] == 0.3


@has_p2
def test_an_object_given_up_at_fit_is_refused_when_located(fitbox, fake):
    from nexarm_rt.backends.p2 import P2Backend

    fitbox.fit(-0.386, out_of_range="give_up")
    be = P2Backend(capture.session(), fake, fake=True)
    ob = be.observe("start", ["probecase"])
    assert not ob.ok and ob.error == "unsupported_object" and ob.detail["code"] == "object_unusable", ob
    assert not (be.out / "commands.jsonl").exists()          # 一条命令都没发（连定位的照片都没拍）


def test_fit_asks_the_operator_with_both_options_when_there_is_a_terminal(fitbox):
    asked = []

    def decide(text, choices):
        asked.append((text, choices))
        return "clamp"

    got, od = fitbox.fit(-0.386, decide=decide)
    assert got["ok"] and od["fit_decision"]["via"] == "terminal" and od["fit_decision"]["action"] == "clamp"
    (text, choices), = asked
    assert choices == capture.FIT_RANGE_CHOICES == ("clamp", "give_up")
    assert all(w in text for w in ("-0.39", "-0.29", "[-0.3, 0.8]", "clamp", "give_up", "+0.09", "照常悬停"))
    before = fitbox.path.read_bytes()
    got, _ = fitbox.fit(-0.386, decide=lambda text, choices: None)          # 没答（Ctrl-C）：什么都不写
    assert got["code"] == "k_out_of_range" and fitbox.path.read_bytes() == before
    got, od = fitbox.fit(-0.386, decide=lambda *_: pytest.fail("带了 --out-of-range 还问"), out_of_range="give_up")
    assert od["fit_decision"]["via"] == "flag"


@has_p2
def test_launcher_accepts_the_clamped_heights_and_refuses_the_fitted_ones(tmp_path):
    """fit 算范围和启动器同一个算法：夹到边界以后的数它收，夹之前的数它拒绝。"""
    def launch(i, *flags):
        done = subprocess.run([str(PY), str(LAUNCHER), "--p2-root", str(ROOT), "--out", str(tmp_path / f"o{i}"), "--fake", *flags, "--", "rtstate"],
                              capture_output=True, text=True, timeout=60)
        return json.loads(done.stdout.strip().splitlines()[-1])

    for i, flags in enumerate([("--grasp-k", "-0.3", "--place-k", "-0.2"), ("--grasp-k", "2.4", "--place-k", "2.4", "--hover-high"),
                               ("--grasp-k", "0.75", "--place-k", "0.8")]):
        assert launch(i, *flags)["ok"], flags
    for i, flags in enumerate([("--grasp-k", "-0.39", "--place-k", "-0.29"), ("--grasp-k", "0.75", "--place-k", "0.85"),
                               ("--grasp-k", "2.45", "--place-k", "2.4", "--hover-high")], 10):
        assert "范围" in launch(i, *flags)["error"], flags


@pytest.mark.parametrize("choice", capture.FIT_RANGE_CHOICES)
def test_fit_cli_passes_the_operators_choice(rt, monkeypatch, choice):
    from unittest.mock import call

    fit = create_autospec(capture.fit_demo, return_value={"ok": True})
    monkeypatch.setattr(capture, "fit_demo", fit)
    scene = library.scene("desk_v1")
    assert rt("capture", "fit", "--object", "cup", "--out-of-range", choice, "--why", "本人选的")["ok"]
    fit.assert_called_once_with(scene, "cup", out_of_range=choice, why="本人选的", decide=None)
    rt("capture", "fit", "--object", "cup")                  # 没有终端、没带开关：不问（fit 自己什么都不写）
    assert fit.call_args == call(scene, "cup", out_of_range=None, why=None, decide=None)
    with pytest.raises(SystemExit, match="只用于 rt capture fit"):
        rt("capture", "status", "--out-of-range", choice)


def test_fit_cli_asks_in_the_terminal_with_typed_answers(rt, monkeypatch):
    """终端里：用试验那一套问法（trial.Human：先丢掉已经敲进去的键，直接回车不算，答错再问）；Ctrl-C 当没选。"""
    import sys

    from nexarm_rt import trial

    fit = create_autospec(capture.fit_demo, return_value={"ok": True})
    monkeypatch.setattr(capture, "fit_demo", fit)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    asked = []
    monkeypatch.setattr(trial.Human, "ask", lambda self, kind, text, choices=None, **info: asked.append((kind, text, choices, info)) or "give_up")
    rt("capture", "fit", "--object", "cup")
    decide = fit.call_args.kwargs["decide"]
    assert decide("高度出了范围", capture.FIT_RANGE_CHOICES) == "give_up"
    assert asked == [("fit_k_out_of_range", "高度出了范围", capture.FIT_RANGE_CHOICES, {"object": "cup"})]

    def interrupted(self, *a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(trial.Human, "ask", interrupted)
    assert decide("高度出了范围", capture.FIT_RANGE_CHOICES) is None
    rt("capture", "fit", "--object", "cup", "--out-of-range", "clamp")      # 带了开关：不问
    assert fit.call_args.kwargs["decide"] is None


# ---- 登记质量评价（2026-12-18，从 _process_photo 里拆出来的只读函数） ----
def test_registration_quality_is_read_only_and_feeds_the_capture_result(sandbox):
    """assess_registration 只读库：两张好照片 → ok；它的三个"找回"数和 _process_photo 报的自查是同一套；status 里带每个物体的结论。库里的文件一个字节不变。"""
    sc, shoot = _photo_box(sandbox)
    one = shoot(300, 232)
    assert one["quality"]["recommendation"] == "recapture" and one["quality"]["problems"] == ["photo_rule_unmet"], one["quality"]
    two = shoot(320, 170)
    assert two["quality"] == dict(recommendation="ok", problems=[], found_back_rivals=dict(n=2, of=2, misses=[])), two["quality"]
    assert _log_rows("photo_accepted")[1]["quality"] == two["quality"]
    lib = sandbox / "lib"
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in sorted(lib.rglob("*")) if p.is_file()}
    q = capture.assess_registration(sc, "newthing")
    assert {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in sorted(lib.rglob("*")) if p.is_file()} == before
    assert q["recommendation"] == "ok" and q["photos"] == 2 and q["by_region"] == {"start": 2} and q["photo_rule"]["ok"] is True
    assert q["found_back"] == q["found_back_rivals"] == q["found_back_current_empty"] == dict(n=2, of=2, misses=[])
    assert q["confusable"] == {} and "empty_as_of_photo" not in q and "missing" not in q
    st = capture.status(sc)
    assert st["registration_quality"]["newthing"] == dict(recommendation="ok", problems=[])
    assert "medbox_a" not in st["registration_quality"]                                     # 没有登记照片的物体不列
    assert capture.assess_registration(sc, "medbox_a")["recommendation"] == "not_applicable"   # 药盒不靠登记照片
    assert st["object_warnings"] == {}


def test_registration_quality_names_what_is_wrong(sandbox):
    """碎块 → review；外观对不上登记的那一块 → recapture；照片或外观读不到 → cannot_assess，并说缺哪个。都不抛异常。"""
    import cv2

    sc, shoot = _photo_box(sandbox)
    shoot(300, 232, fragment=12)
    shoot(320, 170)
    q = capture.assess_registration(sc, "newthing")
    assert q["problems"] == ["fragments"] and q["recommendation"] == "review" and list(q["fragments"]) == ["photos/01.png"], q

    odir = sandbox / "lib/objects/newthing"
    reg = json.loads((odir / "registration.json").read_text())
    reg["photos"][1]["center"] = [reg["photos"][1]["center"][0] + 40, reg["photos"][1]["center"][1]]      # 登记记下的位置和照片里的对不上了
    (odir / "registration.json").write_text(json.dumps(reg))
    q = capture.assess_registration(sc, "newthing")
    assert q["found_back"] == dict(n=1, of=2, misses=["photos/02.png"]) and "not_found_back" in q["problems"] and q["recommendation"] == "recapture", q

    (odir / "photos/02.png").unlink()
    q = capture.assess_registration(sc, "newthing")
    assert q["recommendation"] == "cannot_assess" and q["missing"] == ["photos/02.png"], q
    cv2.imwrite(str(odir / "photos/02.png"), np.zeros((360, 640, 3), np.uint8))
    (odir / "appearance.npz").unlink()
    q = capture.assess_registration(sc, "newthing")
    assert q["recommendation"] == "cannot_assess" and q["missing"] == ["appearance.npz"], q
    assert capture.assess_registration(sc, "nobody")["problems"] == ["no_photos"]


def test_registration_quality_compares_each_photo_with_the_empty_table_of_its_day(sandbox):
    """空桌面重拍过以后（旧的改名留着），老登记照片要和**拍它那时候**的空桌面比：不然桌面上多出来的东西会被当成"找不回"。
    和现在的空桌面比的结果单独报（found_back_current_empty），不算登记质量的问题。2026-12-18 在真库上：按当时的 33/33，按现在的 23/33。"""
    import cv2

    sc, shoot = _photo_box(sandbox)
    shoot(300, 232)
    shoot(320, 170)
    sdir = sandbox / "lib/scenes/desk_v1"
    reg_p = sandbox / "lib/objects/newthing/registration.json"
    reg = json.loads(reg_p.read_text())
    for ph in reg["photos"]:
        ph["time"] = "2026-12-10T12:00:00"
    reg_p.write_text(json.dumps(reg))
    rec = json.loads((sdir / "empty_start.json").read_text())
    (sdir / "empty_start.json").write_text(json.dumps(dict(rec, recorded="2026-12-09T08:00:00")))
    assert capture._empty_as_of(sc, "start", "2026-12-10T12:00:00") == sdir / "empty_start.png"

    # 12-12 重拍：旧的按它自己的拍摄时间改名留着；新的空桌面上多了一大块东西，正好盖住第一张照片里物体的位置
    (sdir / "empty_start.png").rename(sdir / "empty_start.20261209_080000.png")
    new = np.full((360, 640, 3), 120, np.uint8)
    cv2.rectangle(new, (250, 200), (350, 260), (200, 200, 40), -1)
    cv2.imwrite(str(sdir / "empty_start.png"), new)
    (sdir / "empty_start.json").write_text(json.dumps(dict(rec, recorded="2026-12-12T09:00:00")))
    assert capture._empty_as_of(sc, "start", "2026-12-10T12:00:00").name == "empty_start.20261209_080000.png"
    assert capture._empty_as_of(sc, "start", "2026-12-13T00:00:00").name == "empty_start.png"
    assert capture._empty_as_of(sc, "start", "2026-12-01T00:00:00").name == "empty_start.png"      # 没有更早的：用现在这张
    assert capture._empty_as_of(sc, "start", None).name == "empty_start.png"                       # 照片没记时间：用现在这张

    q = capture.assess_registration(sc, "newthing")
    assert q["found_back"]["n"] == 2 and q["recommendation"] == "ok", q
    assert q["found_back_current_empty"]["n"] < 2 and "photos/01.png" in q["found_back_current_empty"]["misses"], q
    assert q["empty_as_of_photo"] == {"photos/01.png": "empty_start.20261209_080000.png", "photos/02.png": "empty_start.20261209_080000.png"}
