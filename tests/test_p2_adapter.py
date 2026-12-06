"""项目二适配器，假模式：串口和相机都是假的，跑的是项目二真实的命令代码和它存档的照片。

测两件事：命令通路对不对；项目二的目录是不是一个字节都没被写。测不了的：抓取在真机上成不成。
机器上没有项目二或它的解释器时整个文件跳过。
"""

import hashlib
import json
import os
import subprocess
from pathlib import Path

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


def launch(out: Path, *words, fake=True, flipped="null", env=None):
    argv = [str(PY), str(LAUNCHER), "--p2-root", str(ROOT), "--out", str(out), "--shoulder-flipped", flipped]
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
    assert sent[:3] == ["park", "look", "hover"] and sent[3] == "wrist" and sent[4].startswith("align --strict ")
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
    assert sent == ["park", "rtlocate", "hover", "pick", "carry"]                 # 没有 wrist / align：直接下降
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
