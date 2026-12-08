import json
import shutil

import pytest

from nexarm_rt import cli, config


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    """每个测试用自己的 runs/ 和一份库的拷贝；后端固定 mock，硬件开关清掉。"""
    # 只拷库里的定义文件：真机上采集到的东西（空桌面照片、物体照片、外观、差量、示范）不带进测试
    shutil.copytree(config.REPO / "libraries", tmp_path / "lib", ignore=shutil.ignore_patterns(
        "*.status.json", "*.png", "*.jpg", "*.npz", "photos", "demos", "registration.json", "demo.json", "demo.joints.txt", "table_touch.jsonl", "pad_slots.jsonl", "wrist_ref", "empty_*.json"))
    monkeypatch.setenv("RT_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("RT_LIB_DIR", str(tmp_path / "lib"))
    monkeypatch.setenv("RT_RECORDS_DIR", str(tmp_path / "records"))
    monkeypatch.setenv("RT_BACKEND", "mock")
    monkeypatch.delenv("RT_ALLOW_HARDWARE", raising=False)
    monkeypatch.delenv("RT_MOCK_SCENARIO", raising=False)
    return tmp_path


@pytest.fixture
def rt(capsys):
    """跑一条 rt 命令，返回它打印的 JSON。"""

    def run(*argv):
        capsys.readouterr()
        cli.main(list(argv))
        return json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    return run
