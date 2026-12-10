import json
import shutil
from pathlib import Path

import pytest

from nexarm_rt import cli, config


def pytest_sessionstart(session):
    """测的必须是这份检出里的代码。.venv 是按主工作区的 src 装的（可编辑安装），在另一个 git 工作树里直接跑 pytest，
    import 到的是主工作区的代码：测试全过，测的却不是眼前这份。工作树里要这样跑：PYTHONPATH=src <主工作区>/.venv/bin/python -m pytest"""
    here = Path(__file__).resolve().parents[1] / "src"
    got = Path(config.__file__).resolve()
    if not got.is_relative_to(here):
        raise pytest.UsageError(f"import 到的 nexarm_rt 在 {got.parents[1]}，不是这份检出的 {here}。在这个目录里用 PYTHONPATH=src 跑")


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
