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


SLOW_FILES = ("test_p2_adapter.py", "test_trial_external.py")     # 整个文件都慢：前一个每条命令起一次项目二的解释器，后一个真的等脚本超时


def pytest_collection_modifyitems(config, items):
    """给慢测试打 slow 标记，不用逐个文件改：`pytest -m "not slow"` 是快循环，不带 -m 是全量（提交前跑全量）。

    慢的判据（2026-12-18 `--durations` 实测：全量约 7 分钟，最慢的 60 条里 36 条、229 秒在 test_p2_adapter.py）：
    SLOW_FILES 里的文件，以及测试函数或它用的夹具的源码里出现 "p2fake" 的（走假硬件 = 每条命令起一个启动器子进程）。
    """
    import inspect

    def mentions_fake(fn) -> bool:
        try:
            return "p2fake" in inspect.getsource(fn)
        except (OSError, TypeError):
            return False

    for item in items:
        fn = getattr(item, "function", None)
        defs = getattr(getattr(item, "_fixtureinfo", None), "name2fixturedefs", {}) or {}
        if (Path(str(item.fspath)).name in SLOW_FILES or (fn is not None and mentions_fake(fn))
                or any(mentions_fake(d[-1].func) for d in defs.values() if d)):
            item.add_marker(pytest.mark.slow)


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
