"""外部运行器的试验（A 组）：一条冻结的命令代替任务层和队列，记录和判定跟 B 组走同一段代码。脚本是测试里现写的，不碰硬件。"""

import json
import time

import pytest

from nexarm_rt import bridge, cli, config, trial

LINE = "python3 -c \"import json,time,sys; open(sys.argv[1],'a').write(json.dumps(dict(t=time.time(), cmd=sys.argv[2], result=json.loads(sys.argv[3])))+chr(10))\""


def spec_for(work, body: str, timeout=20.0, **over):
    """一份单件、不干扰的规格，命令是 work 里的 run_task.sh（内容是 body）。"""
    work.mkdir(exist_ok=True)
    (work / "run_task.sh").write_text("#!/bin/sh\n" + body + "\n")
    (work / "run_task.sh").chmod(0o755)
    runner = dict(kind="external", command=["./run_task.sh"], cwd=str(work), timeout_s=timeout)
    return dict(trial.make_spec("ext", 5, ["medbox_a"], list("ABCD"), ["D0"] * 2, task="T0", runner=runner), **over)


class Judge:
    """测试里的人：开始、打标、结尾三问。"""

    def __init__(self, label="1", left="", start="y", void=""):
        self.label, self.left, self.start, self.void, self.asked = label, left, start, void, []

    def __call__(self, kind, text, info):
        self.asked.append(kind)
        return {"start": self.start, "label": self.label, "leftover": self.left, "void": self.void}.get(kind, "")


def go(spec, judge, tid="t01"):
    return trial.run_trial(spec, tid, "mock", None, trial.Human(reader=judge), None, allow_dirty=True)


def test_spec_with_an_external_runner_is_single_object_and_undisturbed(tmp_path):
    spec = spec_for(tmp_path / "a", "echo hi")
    assert trial.check_spec(spec) == [] and spec["runner"]["command"] == ["./run_task.sh"]
    assert "runner" not in trial.make_spec("ext", 5, ["medbox_a"], list("ABCD"), ["D0"] * 2, task="T0")        # 不给就没有这一项：B 组的规格不变
    assert spec["trials"] == trial.make_spec("ext", 5, ["medbox_a"], list("ABCD"), ["D0"] * 2, task="T0")["trials"]    # 同一个种子：A、B 的起点一样
    bad = dict(trial.make_spec("x", 1, ["medbox_a", "cup"], list("ABCD"), ["D0", "D4"]), runner=spec["runner"])
    assert any("单件" in e for e in trial.check_spec(bad))
    assert any("timeout_s" in e for e in trial.check_spec(dict(spec, runner=dict(spec["runner"], timeout_s=5000))))
    assert any("external" in e for e in trial.check_spec(dict(spec, runner=dict(kind="magic"))))


def test_claim_and_label_agree_is_a_strict_success_and_the_label_is_asked_after_the_script(tmp_path):
    spec = spec_for(tmp_path / "a", 'echo working; echo \'{"placed": true}\'')
    who = Judge()
    rec = go(spec, who)
    sm = rec["summary"]
    assert sm["strict"] and sm["placed"] == 1 and rec["stopped"] is None and rec["closed"] is True and rec["exit_code"] == 0
    assert who.asked == ["setup", "start", "label", "clear_pad", "leftover", "interventions", "void"]
    assert rec["plan"]["planner"] == "external" and sm["model_calls"] == 0 and rec["runner"]["script_sha256"]       # 冻结的脚本是哪一版，记哈希
    assert "working" in open(rec["output"]).read() and rec["seconds"]["machine"] <= rec["seconds"]["total"]
    assert json.loads(open(rec["file"]).read())["items"][0]["phase"] == "succeeded"


def test_what_the_script_claims_is_checked_against_the_human_label(tmp_path):
    said_yes = go(spec_for(tmp_path / "a", 'echo \'{"placed": true}\''), Judge(label="3", left="1"))               # 说放好了，其实还在起点区
    assert said_yes["summary"]["false_completions"] == ["medbox_a"] and not said_yes["summary"]["strict"]
    said_no = go(spec_for(tmp_path / "b", 'echo \'{"placed": false, "why": "没找到药盒"}\''), Judge(label="3", left="1"))
    sm = said_no["summary"]
    assert not sm["strict"] and sm["self_report_correct"] and not sm["checks"]["outcomes"] and not sm["false_completions"]      # 照实说没放好：不算成功，也不算虚报
    assert said_no["items"][0]["reason"] == "没找到药盒" and set(sm["checks"]) == {"outcomes", "not_stopped", "in_time", "no_intervention"}
    # 预先登记 4.1：成功看人打的标，脚本自己的说法只记下来。没打印结论、说"没放好"（不确定时就该这么说），药盒实际放好了：算成功
    silent = go(spec_for(tmp_path / "c", "echo done"), Judge(label="1"))
    assert silent["items"][0]["reason"] == "no_claim" and silent["summary"]["strict"] and silent["summary"]["self_report_correct"] is False
    unsure = go(spec_for(tmp_path / "c2", 'echo \'{"placed": false, "why": "not sure"}\''), Judge(label="1"))
    assert unsure["summary"]["strict"] and unsure["summary"]["placed"] == 1 and unsure["summary"]["self_report_correct"] is False
    crashed = go(spec_for(tmp_path / "d", 'echo \'{"placed": true}\'; exit 3'), Judge(label="1"))
    assert crashed["exit_code"] == 3 and crashed["summary"]["strict"] and crashed["summary"]["self_report_correct"]   # 退出码只记录
    not_started = go(spec_for(tmp_path / "e", "echo x"), Judge(start=""))
    assert not_started["summary"]["started"] is False and not (tmp_path / "e" / "ran").exists()


def test_a_script_that_runs_over_time_is_stopped_with_everything_it_started(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "EXT_GRACE_S", 1.0)
    work = tmp_path / "a"
    # 后台那一支在不带作业控制的 shell 里不理 SIGINT：要等宽限（这里 1 秒）过了被 SIGKILL，所以它的 sleep 要比"超时 + 宽限"长
    spec = spec_for(work, "(sleep 4; touch late) &\nsleep 30\necho '{\"placed\": true}'", timeout=1.0)
    t0 = time.monotonic()
    rec = go(spec, Judge(label="3", left="1"))
    assert rec["stopped"] == "timeout" and time.monotonic() - t0 < 6 and not rec["summary"]["strict"]
    assert rec["items"][0]["phase"] == "aborted" and rec["summary"]["checks"]["not_stopped"] is False
    time.sleep(3.5)
    assert not (work / "late").exists()                           # 它留在后台的进程也被清掉了：超时以后不会再有东西去动机械臂


def test_commands_wrapped_in_timeout_do_not_escape_the_stop(tmp_path, monkeypatch):
    """coreutils 的 timeout 给自己另开一个进程组：按进程组杀到不了它。第二轮审查复现过：到点以后正在跑的那条照样跑完，
    脚本还接着起下一条，那时这边已经在请人打标、伸手拿东西了。现在按会话停，并且从停下到问完一直放着桥接的停止文件。"""
    monkeypatch.setattr(trial, "EXT_GRACE_S", 1.0)
    work = tmp_path / "a"
    body = "timeout 60 sh -c 'sleep 2; touch late1'\ntimeout 60 sh -c 'sleep 1; touch late2'\ntimeout 60 sh -c 'sleep 1; touch late3'"
    spec = spec_for(work, body, timeout=1.0)

    class Watching(Judge):
        held = []

        def __call__(self, kind, text, info):
            if kind in ("label", "clear_pad"):
                self.held.append(bridge.stop_file().exists())           # 人伸手的时候停止文件在
            return super().__call__(kind, text, info)

    t0 = time.monotonic()
    rec = go(spec, Watching(label="3", left="1"))
    assert rec["stopped"] == "timeout" and time.monotonic() - t0 < 8 and Watching.held == [True, True]
    assert not bridge.stop_file().exists()                              # 问完撤掉自己放的那一个
    time.sleep(3.0)
    assert not [n for n in ("late1", "late2", "late3") if (work / n).exists()]
    # 本人自己放的停止文件：不碰
    bridge.stop_file().write_text("mine")
    rec = go(spec_for(tmp_path / "b", "echo '{\"placed\": true}'"), Judge(), tid="t02")
    assert rec["summary"]["strict"] and bridge.stop_file().read_text() == "mine"
    bridge.stop_file().unlink()


def test_the_runner_being_told_to_quit_stops_the_script_and_leaves_a_record(tmp_path, monkeypatch):
    """终端关了（SIGHUP）、被 kill（SIGTERM）：脚本是另起的会话，自己收不到。第二轮审查复现过：跑试验的进程一死，脚本没人管地接着发命令。"""
    import os
    import signal
    import threading

    monkeypatch.setattr(trial, "EXT_GRACE_S", 1.0)
    work = tmp_path / "a"
    spec = spec_for(work, "sleep 3\ntouch late\necho '{\"placed\": true}'", timeout=20.0)
    before = signal.getsignal(signal.SIGTERM)
    threading.Timer(0.8, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
    t0 = time.monotonic()
    rec = go(spec, Judge(label="3", left="1"))
    assert rec["stopped"] == "interrupted" and time.monotonic() - t0 < 6 and not rec["summary"]["strict"]
    assert signal.getsignal(signal.SIGTERM) == before                   # 问完把信号处理还原
    time.sleep(3.0)
    assert not (work / "late").exists()


def test_bridge_faults_and_refusals_during_the_script_go_into_the_record(tmp_path):
    log = bridge.bridge_dir() / "commands.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text(json.dumps(dict(t=time.time() - 100, cmd="move", result=dict(ok=False, fault="tracking"))) + "\n")      # 试验之前的：不算
    body = "\n".join([f"{LINE} {log} move '{{\"ok\": true}}'", f"{LINE} {log} move '{{\"ok\": false, \"refused\": \"delta_too_large\"}}'",
                      f"{LINE} {log} grip_close '{{\"ok\": true}}'", "echo '{\"placed\": true}'"])
    rec = go(spec_for(tmp_path / "a", body), Judge())
    assert rec["summary"]["strict"] and rec["skill_calls"] == 3 and rec["bridge"] == dict(commands=3, moves=2)
    assert rec["items"][0]["safety"] == dict(faults=0, refusals=[dict(reason="delta_too_large", cmd="move")])
    body = f"{LINE} {log} move '{{\"ok\": false, \"fault\": \"tracking\"}}'\necho '{{\"placed\": true}}'"
    rec = go(spec_for(tmp_path / "b", body), Judge(), tid="t02")
    assert rec["stopped"] == "needs_operator" and rec["summary"]["faults"] == 1 and not rec["summary"]["strict"]     # 出过运动故障：它说放好了也不算
    # 它自己的说法照它说的记（第二轮审查：原来中途停下的试验里，它说放好了也被记成"它说没放好"）：这里它说放好了、也确实放好了
    assert rec["items"][0]["phase"] == "succeeded" and rec["claim"] == dict(placed=True, why=None) and rec["summary"]["self_report_correct"]
    rec = go(spec_for(tmp_path / "c", body), Judge(label="3", left="1"), tid="t02")
    assert rec["stopped"] == "needs_operator" and rec["summary"]["false_completions"] == ["medbox_a"] and rec["summary"]["self_report_correct"] is False


def test_a_script_that_cannot_start_is_refused_before_the_trial_begins(tmp_path):
    """没有执行权限、没有 #! 行、文件不在：摆物体之前就说，不留一条"开始了"的失败记录（那条会算数，还不能作废）。"""
    for name, breakage, word in (("a", lambda f: f.chmod(0o644), "执行权限"), ("b", lambda f: f.write_text("echo hi\n"), "#!"), ("c", lambda f: f.unlink(), "不在")):
        spec = spec_for(tmp_path / name, "echo x")
        breakage(tmp_path / name / "run_task.sh")
        who = Judge()
        with pytest.raises(SystemExit, match=word):
            go(spec, who)
        assert who.asked == [] and not list(trial.record_dir("ext").glob("t01_*.json"))
    bad = spec_for(tmp_path / "d", "echo x")
    bad["runner"]["command"] = ["no-such-command-xyz"]
    with pytest.raises(SystemExit, match="找不到命令"):
        go(bad, Judge())
    bad["runner"]["command"] = ["bash", "not_here.sh"]                  # 第一个词是解释器：后面点到的脚本也要在
    with pytest.raises(SystemExit, match="not_here.sh"):
        go(bad, Judge())
    bad["runner"]["command"] = ["sh", "run_task.sh"]
    assert go(bad, Judge())["runner"]["script_sha256"]                  # 在就能跑，哈希记的是脚本，不是解释器


def test_the_frozen_code_is_the_script_and_the_files_beside_it(tmp_path):
    work = tmp_path / "a"
    spec = spec_for(work, "echo x")
    (work / "main.py").write_text("print(1)\n")
    for d in ("data", ".venv", "photos"):
        (work / d).mkdir()
    (work / "data" / "teach.py").write_text("x = 1\n")
    (work / "photos" / "p.jpg").write_text("jpg")
    a = trial._code_hash(work, spec["runner"]["command"])
    assert a["code_files"] == ["main.py", "run_task.sh"] and a["script_sha256"] and a["code_sha256"]
    (work / "photos" / "q.jpg").write_text("jpg")                       # 照片、数据、环境不算
    (work / "data" / "teach.py").write_text("x = 2\n")
    assert trial._code_hash(work, spec["runner"]["command"]) == a
    (work / "main.py").write_text("print(2)\n")                        # 脚本用到的文件改了：入口没变，整批的哈希变了
    b = trial._code_hash(work, spec["runner"]["command"])
    assert b["script_sha256"] == a["script_sha256"] and b["code_sha256"] != a["code_sha256"]


def test_the_summary_calls_a_script_s_own_claim_what_it_is(tmp_path):
    import importlib.util

    sp = importlib.util.spec_from_file_location("analyze_trials", config.REPO / "scripts" / "analyze_trials.py")
    at = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(at)
    spec = spec_for(tmp_path / "a", 'echo \'{"placed": false}\'')
    go(spec, Judge(label="1"))                                    # 放好了，它说没放好：算成功，说法不对另记
    go(spec, Judge(label="3", left="1"), tid="t02")               # 没放好，它也说没放好
    res = at.analyze(spec, "mock")
    assert res["strict_success"]["k"] == 1 and res["external"] and res["verifier"]["kind"] == "self_report" and len(res["scripts"]) == 1
    assert [r["self_report_correct"] for r in res["trials"]] == [False, True]
    assert "脚本自己的说法对人工标注" in at.text(res) and "验证器对人工标注" not in at.text(res)
    (tmp_path / "a" / "run_task.sh").write_text("#!/bin/sh\necho changed\n")          # 冻结以后改了脚本：汇总要说出来
    spec2 = dict(spec, trials=[*spec["trials"]])
    trial.run_trial(dict(spec2), "t02", "mock", None, trial.Human(reader=Judge()), None, allow_dirty=True)
    sorted(trial.record_dir("ext").glob("t02_*.json"))[0].unlink()   # 让改过脚本之后的那条成为 t02 算数的记录
    assert any("改过" in w for w in at.analyze(spec, "mock")["warnings"])


def test_on_the_real_arm_the_session_must_be_open_long_enough_before_a_trial_counts(tmp_path):
    spec = spec_for(tmp_path / "a", "echo x", timeout=300.0)
    with pytest.raises(SystemExit, match="rt bridge open"):
        trial._external_ready(spec, "p2")
    bridge.open_session(5)                                        # 只剩 5 分钟，跑一次要 300 秒 + 60 秒余量
    with pytest.raises(SystemExit, match="剩下不到"):
        trial._external_ready(spec, "p2")
    bridge.open_session(30)
    trial._external_ready(spec, "p2")
    bridge.stop_file().write_text("x")
    with pytest.raises(SystemExit, match="rt bridge clear"):
        trial._external_ready(spec, "p2")
    trial._external_ready(spec, "mock")                           # 模拟后端不管这些


def test_cli_makes_an_external_spec_and_it_must_match_group_b_layouts(rt, sandbox, tmp_path):
    f = sandbox / "a_spec.json"
    made = rt("trial", "make", "--id", "t0a", "--seed", "20261213", "--objects", "medbox_a", "--cells", "A", "B", "C", "D", "--types", "D0", "--per-type", "10",
              "--task", "T0", "--external", "./run_task.sh", "--external-cwd", str(tmp_path), "--out", str(f))
    assert len(made["trials"]) == 10
    a_spec, b_spec = json.loads(f.read_text()), trial.load_spec(config.REPO / "evals/t0_1212/b_spec.json")
    assert a_spec["runner"] == dict(kind="external", command=["./run_task.sh"], cwd=str(tmp_path), timeout_s=300.0)
    assert [(t["id"], t["start"]) for t in a_spec["trials"]] == [(t["id"], t["start"]) for t in b_spec["trials"]]      # 同一串起点
    with pytest.raises(SystemExit, match="一起给"):
        cli.main(["trial", "make", "--id", "x", "--seed", "1", "--objects", "medbox_a", "--cells", "A", "--types", "D0", "--external", "./x.sh", "--out", str(sandbox / "x.json")])
