"""开发用的两样东西自己的测试：原始数据清单（scripts/data_manifest.py）和慢测试标记（conftest.py）。都不碰硬件。"""
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from nexarm_rt import config

_spec = importlib.util.spec_from_file_location("data_manifest", config.REPO / "scripts" / "data_manifest.py")
dm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dm)


def _repo(tmp_path: Path) -> tuple[Path, Path]:
    """一个小的假仓库：runs/ 里两次运行、一条试验记录；libraries/ 里一个进 git 的文件和一张被忽略的照片。"""
    repo, runs = tmp_path / "repo", tmp_path / "repo" / "runs"
    for rid, body in (("r_20261213_010203_abcd", "a"), ("r_20261213_020304_ef01", "b")):
        (runs / rid / "p2").mkdir(parents=True)
        (runs / rid / "run.yaml").write_text(f"run_id: {rid}\n")
        (runs / rid / "p2" / "locate_raw.jpg").write_text(body)
    (runs / "trials" / "tiny").mkdir(parents=True)
    (runs / "trials" / "tiny" / "t01_1.json").write_text(json.dumps(dict(
        trial="t01", items=[dict(run_id="r_20261213_010203_abcd", photo=f"/somewhere/else/runs/r_20261213_010203_abcd/p2/locate_raw.jpg"),
                            dict(run_id="r_20261213_020304_ef01")])))
    (repo / "libraries" / "objects" / "cup" / "photos").mkdir(parents=True)
    (repo / "libraries" / "objects" / "cup" / "object.yaml").write_text("id: cup\n")
    (repo / "libraries" / "objects" / "cup" / "photos" / "01.png").write_text("png")
    (repo / ".gitignore").write_text("runs/\n*.png\n")
    (repo / "evals" / "tiny").mkdir(parents=True)
    (repo / "evals" / "tiny" / "spec.json").write_text(json.dumps(dict(id="tiny", trials=[dict(id="t01"), dict(id="t02")])))
    (repo / "evals" / "tiny" / "inputs.sha256").write_text(
        f"{hashlib.sha256(b'id: cup\n').hexdigest()}  libraries/objects/cup/object.yaml\n{'0' * 64}  evals/tiny/spec.json\n{'1' * 64}  gone.txt\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo, runs


def test_manifest_lists_raw_data_with_hashes_that_sha256sum_accepts(tmp_path):
    """清单 = runs/ 下面全部 + libraries/ 里被 git 忽略的（照片）；进 git 的文件不算（git 自己管）。格式是 sha256sum 能直接核的。"""
    repo, runs = _repo(tmp_path)
    rows = dm.build(repo, runs)
    paths = [r["path"] for r in rows]
    assert "libraries/objects/cup/photos/01.png" in paths and "libraries/objects/cup/object.yaml" not in paths
    assert sum(p.startswith("runs/") for p in paths) == 5 and all(r["sha256"] and r["bytes"] > 0 for r in rows)
    (repo / "data.sha256").write_text(dm.manifest_text(rows))
    assert subprocess.run(["sha256sum", "--quiet", "-c", "data.sha256"], cwd=repo, capture_output=True).returncode == 0
    s = dm.summarize(rows)
    assert s["files"] == 6 and s["unreadable"] == [] and s["groups"]["runs/r_20261213"]["files"] == 4, s["groups"]
    before = s["groups"]["runs/r_20261213"]["digest"]
    (runs / "r_20261213_020304_ef01" / "p2" / "locate_raw.jpg").write_text("changed")
    after = dm.summarize(dm.build(repo, runs))
    assert after["groups"]["runs/r_20261213"]["digest"] != before and after["groups"]["runs/trials"] == s["groups"]["runs/trials"]
    assert subprocess.run(["sha256sum", "--quiet", "-c", "data.sha256"], cwd=repo, capture_output=True).returncode != 0


def test_trial_check_reports_what_is_missing(tmp_path):
    """评测规格的完整性：没有记录的试验、缺的运行目录、记录里写到但不在了的文件、当时登记的哈希现在对不对得上。记录里的绝对路径按 runs/ 之后的部分查。"""
    repo, runs = _repo(tmp_path)
    c = dm.trial_check(repo, runs, repo / "evals" / "tiny" / "spec.json")
    assert (c["records"], c["trials_without_record"], c["run_dirs"], c["missing_run_dirs"]) == (1, ["t02"], 2, [])
    assert c["referenced_files"] == 1 and c["missing_referenced"] == []
    h = c["recorded_hashes"]["inputs.sha256"]
    assert (h["ok"], h["changed"], h["missing"]) == (1, ["evals/tiny/spec.json"], ["gone.txt"])
    (runs / "r_20261213_010203_abcd" / "p2" / "locate_raw.jpg").unlink()
    (runs / "r_20261213_020304_ef01" / "run.yaml").unlink()
    (runs / "trials" / "tiny" / "t09_bad.json").write_text("{not json")
    c = dm.trial_check(repo, runs, repo / "evals" / "tiny" / "spec.json")
    assert c["missing_run_dirs"] == ["r_20261213_020304_ef01"] and len(c["missing_referenced"]) == 1 and c["unreadable"] == ["t09_bad.json"]


def test_the_manifest_script_never_writes_into_runs_unless_asked(tmp_path, monkeypatch, capsys):
    repo, runs = _repo(tmp_path)
    before = sorted(p for p in repo.rglob("*") if ".git" not in p.parts)
    monkeypatch.setattr(dm.config, "REPO", repo)
    monkeypatch.setattr("sys.argv", ["data_manifest.py", "--runs", str(runs), "--spec", str(repo / "evals/tiny/spec.json")])
    dm.main()
    assert sorted(p for p in repo.rglob("*") if ".git" not in p.parts) == before and "没有记录的试验" in capsys.readouterr().out


@pytest.fixture
def _fake_arm(monkeypatch):
    monkeypatch.setenv("RT_BACKEND", "p2fake")


def test_plain_tests_stay_in_the_fast_loop(request):
    assert request.node.get_closest_marker("slow") is None


def test_tests_whose_fixtures_use_the_fake_arm_are_marked_slow(request, _fake_arm):
    """`pytest -m "not slow"` 要真的把走假硬件的测试筛掉：标记是 conftest 按源码自动打的，这里看它打上了（所以这一条自己也是慢测试）。"""
    assert request.node.get_closest_marker("slow") is not None
    names = {Path(str(i.fspath)).name for i in request.session.items if i.get_closest_marker("slow") is None}
    assert not names & {"test_p2_adapter.py", "test_trial_external.py"}
