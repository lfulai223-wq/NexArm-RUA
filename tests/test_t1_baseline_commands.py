"""T1 基线的对拍测试：四种抓放流程在假硬件上发给项目二的命令序列，和存下来的那一份逐条相同。

为什么要有（2026-12-18，架构审计 3.8）：以后往 `backends/p2.py`、物体库读法、抓法规则里加东西，都要能证明 T1 评测用的那套流程没被动到。
T1（`evals/t1_1212/`）是三件物体：药盒（项目二原生流程）、立着的杯子、爽肤水瓶（立着的按示范高度一次下去，躺着的往下探）。这里用**库里这三件物体现在的 object.yaml**
（杯子、瓶子的配置原样搬到测试盒上，外观用测试盒自己的照片），跑"定位 → 抓 → 放"，记下适配器发出的每条命令（参数、开关都算）和最后的 adapter.json。

它保的是：命令的顺序、每条命令的参数、适配器按物体库算出来的开关。它保不了的：真机上抓不抓得住；启动器内部怎么走（那是项目二的代码和 p2_launch 的事）。
对拍的那一份在 `tests/golden/t1_commands.json`。**流程是有意改的**才重新生成：`RT_WRITE_GOLDEN=1 .venv/bin/pytest tests/test_t1_baseline_commands.py`，
然后看 git diff 里变了什么、在提交说明里写清为什么。物体库里杯子、瓶子的抓法一改，这个测试也会不过：那正是要人看一眼的时候。
机器上没有项目二时跳过（和 test_p2_adapter.py 一样）。
"""
import importlib.util
import json
import os
import re
from pathlib import Path

import pytest
import yaml

from nexarm_rt import config
from nexarm_rt.runlog import RunLog

_spec = importlib.util.spec_from_file_location("p2_adapter_helpers", Path(__file__).with_name("test_p2_adapter.py"))
tp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tp)
pytestmark = [tp.pytestmark, pytest.mark.slow]
testbox = tp.testbox                                    # 夹具：把药盒的存档照片登记成一个"新物体"

GOLDEN = Path(__file__).with_name("golden") / "t1_commands.json"
SKIP_WORDS = ("rtstate", "rtsay")                       # 读状态有 10 秒的缓存，发几次看快慢；说话不算流程
METHOD_KEYS = ("grip", "grasp", "place", "shape", "align", "hover", "hover_extra_k", "aim", "aim_correct")


def _norm(tok, roots):
    """一条命令里的一个参数：临时目录、仓库、项目二的路径换成记号；数字留一位小数（定位出来的像素最后几位看 OpenCV 版本）。"""
    s = str(tok)
    for path, name in roots:
        s = s.replace(str(path), name)
    try:
        v = json.loads(s)
    except ValueError:
        return s

    def r(x):
        if isinstance(x, bool) or x is None:
            return x
        if isinstance(x, float):
            return round(x, 1)
        if isinstance(x, list):
            return [r(i) for i in x]
        if isinstance(x, dict):
            return {k: r(i) for k, i in x.items()}
        return x

    return json.dumps(r(v), ensure_ascii=False) if isinstance(v, (float, list, dict)) else s


def _trace(sandbox) -> dict:
    run_dir = RunLog.current().dir
    roots = [(sandbox, "<tmp>"), (config.REPO, "<repo>"), (tp.ROOT, "<p2>")]
    rows = [json.loads(line) for line in (run_dir / "p2" / "commands.jsonl").read_text().splitlines()]
    def tidy(w):                                        # 运行号、文件名里的时刻每次不一样
        return re.sub(r"_\d{6}_(\d+\.png)", r"_<t>_\1", re.sub(r"runs/r_\d{8}_\d{6}_[0-9a-f]{4}", "runs/<run>", _norm(w, roots)))

    cmds = [[tidy(w) for w in r["words"]] for r in rows if r["words"][0] not in SKIP_WORDS]
    ad = json.loads((run_dir / "p2" / "adapter.json").read_text()) if (run_dir / "p2" / "adapter.json").exists() else {}
    # adapter.json 里是适配器按物体库算出来、每条命令带给启动器的开关。跟着图像变的量（瞄点、深度、读出来的姿态细节）不比
    keep = {k: ad[k] for k in sorted(ad) if k not in ("aim_used", "depth", "strategy", "look_seq", "wrist_ref")}
    return dict(commands=cmds, adapter=keep, rules=sorted((ad.get("strategy") or {}).get("rules") or []))


def _as(sandbox, testbox_fixture, oid: str) -> None:
    """把库里 oid 现在的抓法（顶层和立着的摆法）原样搬到测试盒上，测试盒只留"立着"一种摆法。"""
    real = yaml.safe_load((config.REPO / "libraries" / "objects" / oid / "object.yaml").read_text())
    tp._opt_in_box(sandbox, testbox_fixture, dict(real["poses"]["upright"]))
    od = next(sandbox.rglob("objects/testbox/object.yaml"))
    y = yaml.safe_load(od.read_text())
    for k in METHOD_KEYS:
        if k in real:
            y[k] = real[k]
        else:
            y.pop(k, None)
    y["registered"] = dict(real["registered"], scene="desk_v1")
    od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))


def _check(name: str, got: dict) -> None:
    if os.environ.get("RT_WRITE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(exist_ok=True)
        all_ = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
        all_[name] = got
        GOLDEN.write_text(json.dumps(all_, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
        return
    want = json.loads(GOLDEN.read_text())[name]
    assert [c[0] for c in got["commands"]] == [c[0] for c in want["commands"]], "命令的顺序变了"
    for g, w in zip(got["commands"], want["commands"]):
        assert g == w, f"{w[0]} 的参数变了"
    assert got["adapter"] == want["adapter"], "适配器给启动器带的开关变了"
    assert got["rules"] == want["rules"], "这次抓取套用的规则变了"


def test_medbox_native_flow_sends_the_same_commands(rt, monkeypatch, sandbox):
    monkeypatch.setenv("RT_BACKEND", "p2fake")
    monkeypatch.setenv("RT_P2_FAKE_FRONT", str(tp.FRONT))
    monkeypatch.setenv("RT_P2_FAKE_WRIST", str(tp.WRIST))
    tp._pad_empty(sandbox, tp.FRONT)
    rt("run", "start", "--recipe", "medbox_to_pad", "--instruction", "把药盒放到垫子上")
    outs = [rt("run", "next") for _ in range(6)]
    assert [o["result"]["status"] for o in outs[:5]] == ["succeeded"] * 5
    _check("medbox", _trace(sandbox))


@pytest.mark.parametrize("oid", ["cup", "toner"])
def test_upright_object_flow_sends_the_same_commands(rt, monkeypatch, testbox, sandbox, oid):
    _as(sandbox, testbox, oid)
    real = yaml.safe_load((config.REPO / "libraries" / "objects" / oid / "object.yaml").read_text())
    hold = ({**real, **real["poses"]["upright"]}.get("grasp") or {})["hold_reading"]
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", str(hold))       # 假夹爪合到示范夹住时的读数被"物体"顶住：走完抓和放
    outs = tp._pick_run(rt, steps=5)[0]
    assert [(o.get("result") or {}).get("status") for o in outs[:4]] == ["succeeded"] * 4, outs
    _check(f"{oid}_upright", _trace(sandbox))


def test_lying_bottle_guarded_flow_sends_the_same_commands(rt, monkeypatch, testbox, sandbox):
    """T1 里瓶子有两次是躺着的（t05、t06）：没有示范，往下探到碰到再合爪。测试盒的三张登记照片都标成躺着，抓法用库里瓶子"躺着"的那一份。"""
    import numpy as np

    real = yaml.safe_load((config.REPO / "libraries" / "objects" / "toner" / "object.yaml").read_text())
    od = next(sandbox.rglob("objects/testbox/object.yaml"))
    app = dict(np.load(od.with_name("appearance.npz")))
    app["poses"] = np.array(["lying"] * len(app["poses"]))
    np.savez(od.with_name("appearance.npz"), **app)
    y = yaml.safe_load(od.read_text())
    y.update({k: real[k] for k in METHOD_KEYS if k in real}, poses={"lying": real["poses"]["lying"]}, registered=dict(real["registered"], scene="desk_v1"))
    od.write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False))
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1800")
    out = tp._pick_run(rt, steps=3)                     # 第一遍只为了知道从哪个高度开始往下探（假桌面要放在它下面）
    start = next(r["result"]["joints"] for r in out[1] if r["words"][0] == "descend")
    rt("run", "stop")
    monkeypatch.setenv("RT_P2_FAKE_SHOULDER_FLOOR", f"{start[1] - 40}@{start[0]}")
    outs = tp._pick_run(rt, steps=5)[0]
    assert [(o.get("result") or {}).get("status") for o in outs[:4]] == ["succeeded"] * 4, outs
    _check("toner_lying", _trace(sandbox))
