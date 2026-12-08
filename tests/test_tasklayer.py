"""任务层（rt ask）：模型只出名字、出了库外的东西或格式不对就一件不做、每次调用都记下来；失败时只能在配方允许的选项里选。

全部在模拟后端上；claude 规划器用一个假的客户端（不联网），只测请求的样子和对回复的处理。
"""
import json
from types import SimpleNamespace

import pytest

from nexarm_rt import cli, config, tasklayer
from nexarm_rt.runlog import RunLog


def events(run_id):
    return RunLog(config.runs_dir() / run_id).read_events()


def runs():
    return set(config.runs_dir().glob("r_*")) if config.runs_dir().exists() else set()


def use(monkeypatch, planner):
    monkeypatch.setattr(tasklayer, "get_planner", lambda name: planner)


def _numbers(x):
    if isinstance(x, bool):
        return []
    if isinstance(x, (int, float)):
        return [x]
    if isinstance(x, dict):
        return [n for v in x.values() for n in _numbers(v)]
    if isinstance(x, list):
        return [n for v in x for n in _numbers(v)]
    return []


def test_the_model_sees_names_only_never_numbers():
    cat = tasklayer.catalog()
    assert _numbers(cat) == []                                         # 没有坐标、像素、关节、容差
    assert {r["id"] for r in cat["recipes"]} >= {"medbox_to_pad", "medbox_to_start"}
    assert tasklayer.plan_schema(cat)["properties"]["recipes"]["items"]["enum"] == [r["id"] for r in cat["recipes"]]


def test_output_outside_the_library_or_malformed_is_not_executed():
    cat = tasklayer.catalog()
    ok = dict(recipes=["medbox_to_pad"], unsupported=[], clarify="")
    assert tasklayer.check_plan(ok, cat) == [] and tasklayer.verdict(ok, [])[0]
    assert tasklayer.check_plan(dict(ok, recipes=["medbox_to_moon"]), cat)
    assert tasklayer.check_plan(dict(ok, x=1), cat)
    assert tasklayer.check_plan(dict(ok, recipes=["medbox_to_pad"] * (tasklayer.MAX_ITEMS + 1)), cat)
    assert tasklayer.check_plan(dict(ok, recipes=[{"x": 120, "y": 80}]), cat)
    assert tasklayer.check_plan("medbox_to_pad", cat)
    assert not tasklayer.verdict(dict(ok, unsupported=["剪刀"]), [])[0]           # 一部分做不了：整句不做
    assert not tasklayer.verdict(dict(ok, clarify="哪一个？"), [])[0]
    assert not tasklayer.verdict(dict(ok, recipes=[]), [])[0]


def test_keyword_baseline_orders_by_mention_and_knows_the_way_back():
    kw = tasklayer.KeywordPlanner()
    p = lambda s: tasklayer.plan(s, kw, save=False)                    # noqa: E731
    assert p("先放毛绒挂件，再放药盒")["out"]["recipes"] == ["plush_to_pad", "medbox_to_pad"]
    assert p("把白色药盒放过去")["out"]["recipes"] == ["medbox_to_pad"]           # 长叫法先占位，不会再数一次"药盒"
    assert p("把药盒放回起点区")["out"]["recipes"] == ["medbox_to_start"]
    assert not p("把杯子放回起点区")["executable"] and not p("把剪刀放过去")["executable"]


def test_plan_only_writes_the_record_and_starts_nothing(rt):
    out = rt("ask", "把药盒放到垫子上", "--planner", "keyword", "--plan-only")
    assert out["ok"] and not out["started"] and out["plan"]["out"]["recipes"] == ["medbox_to_pad"]
    assert json.loads(open(out["plan"]["file"]).read())["call"]["model"] == tasklayer.KEYWORD_VERSION
    assert runs() == set() and not (config.runs_dir() / "current").exists()


def test_ask_runs_the_plan_in_order_and_logs_the_model_on_every_run(rt, monkeypatch):
    say = "先把药盒放过去，再放一次药盒"
    use(monkeypatch, tasklayer.ScriptedPlanner({say: {"recipes": ["medbox_to_pad", "medbox_to_pad"], "unsupported": [], "clarify": ""}}))
    out = rt("ask", say, "--yes")
    assert out["ok"] and out["counts"] == {"done_unverified": 2} and out["plan"]["planner"] == "scripted"
    for pos, item in enumerate(out["items"], 1):
        llm = [e["payload"] for e in events(item["run_id"]) if e["kind"] == "llm_call"]
        assert llm == [dict(purpose="choose_recipe", choice="medbox_to_pad", position=pos, plan=["medbox_to_pad", "medbox_to_pad"],
                            planner="scripted", model="scripted", served_model=None, plan_file=out["plan"]["file"])]
        assert RunLog(config.runs_dir() / item["run_id"]).meta()["instruction"] == say


@pytest.mark.parametrize("reply", [
    "这不是 JSON",
    {"recipes": ["medbox_to_pad"], "unsupported": ["剪刀"], "clarify": ""},
    {"recipes": ["medbox_to_moon"], "unsupported": [], "clarify": ""},
    {"recipes": ["medbox_to_pad"], "unsupported": [], "clarify": "放哪个？"},
])
def test_nothing_runs_when_the_plan_is_not_clean(rt, monkeypatch, reply):
    use(monkeypatch, tasklayer.ScriptedPlanner({"放药盒": reply}))
    out = rt("ask", "放药盒", "--yes")
    assert out["ok"] is False and out["started"] is False and runs() == set()


def test_real_backend_guards_come_before_the_model_is_asked(monkeypatch):
    class Boom:
        name = "boom"

        def plan(self, *a):
            raise AssertionError("真机开关没过就不该问模型")

    use(monkeypatch, Boom())
    monkeypatch.setenv("RT_BACKEND", "p2")
    with pytest.raises(SystemExit, match="--allow-motion"):
        cli.main(["ask", "放药盒"])
    with pytest.raises(SystemExit, match="不接受 --yes"):
        cli.main(["ask", "放药盒", "--yes", "--allow-motion"])


def test_model_recovery_chooses_within_the_options_and_is_logged(rt, monkeypatch):
    say = "放杯子"                                                     # 模拟桌面上没有杯子：locate 报 not_found，配方交给任务层
    use(monkeypatch, tasklayer.ScriptedPlanner({say: {"recipes": ["cup_to_pad"], "unsupported": [], "clarify": ""}},
                                               {"not_found": {"option": "abort", "why": "桌上没有杯子"}}))
    out = rt("ask", say, "--yes", "--recovery", "model")
    item = out["items"][0]
    assert out["recovery"] == "task_layer" and (item["phase"], item["attempts"], item["reason"]) == ("aborted", 1, "not_found")
    evs = events(item["run_id"])
    rec = [e["payload"] for e in evs if e["kind"] == "llm_call" and e["payload"]["purpose"] == "choose_recovery"]
    assert len(rec) == 1 and rec[0]["choice"] == "abort" and rec[0]["why"] == "桌上没有杯子" and rec[0]["model"] == "scripted"
    sit = rec[0]["call"]["input"]
    assert sit["failure"]["reason"] == "not_found" and sit["attempt"] == 1 and sit["max_attempts"] == 2 and _numbers(sit["recipe"]) == []
    assert [e["payload"]["by"] for e in evs if e["kind"] == "executor" and e["payload"]["event"] == "abort"] == ["task_layer"]


def test_a_bad_recovery_answer_falls_back_to_the_rule_and_says_so(rt, monkeypatch):
    say = "放杯子"
    use(monkeypatch, tasklayer.ScriptedPlanner({say: {"recipes": ["cup_to_pad"], "unsupported": [], "clarify": ""}},
                                               {"not_found": {"option": "jump_to_pad", "why": "?"}}))
    out = rt("ask", say, "--yes", "--recovery", "model")
    item = out["items"][0]
    assert (item["phase"], item["attempts"]) == ("aborted", 2)          # 规矩：还有次数重来一次，再不行放弃
    evs = events(item["run_id"])
    bad = [e["payload"] for e in evs if e["kind"] == "llm_call" and e["payload"]["purpose"] == "choose_recovery"]
    assert len(bad) == 2 and all(b["choice"] is None and b["problems"] for b in bad)
    assert [e["payload"]["by"] for e in evs if e["kind"] == "executor" and e["payload"]["event"] in ("restart", "abort")] == ["policy", "policy"]


def test_situation_with_and_without_verify_feedback():
    ex = dict(recipe="medbox_to_pad", attempt=1, max_attempts=2, last=dict(reason="placement_off", source="verify", status="fail"))
    out = dict(verify=dict(verdict="fail", reason="placement_off", measured=dict(along_mm=-59.0, across_mm=-32.0, angle_deg=4.0, along_px=-1),
                           tolerance=dict(across_mm=10, along_mm=35, angle_deg=10)))
    evs = [dict(kind="executor", payload=dict(event="restart", reason="empty_grasp")),
           dict(kind="executor", payload=dict(event="needs_decision", reason="placement_off"))]
    sit = tasklayer.situation(ex, out, evs)
    assert sit["earlier"] == ["restart: empty_grasp"] and sit["verify"]["measured"] == dict(along_mm=-59.0, across_mm=-32.0, angle_deg=4.0)
    assert "verify" not in tasklayer.situation(ex, out, evs, with_verify=False)


# ---------- claude 规划器：假客户端，不联网 ----------

class FakeClient:
    def __init__(self, reply):
        self.sent, self.reply = [], reply
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.sent.append(kw)
        return self.reply(kw) if callable(self.reply) else self.reply


def resp(text="", stop="end_turn", model="claude-opus-5-5", iterations=None, category=None):
    return SimpleNamespace(model=model, stop_reason=stop, stop_details=SimpleNamespace(category=category) if category else None,
                           usage=SimpleNamespace(input_tokens=900, output_tokens=120, iterations=iterations),
                           content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)], _request_id="req_1")


def test_claude_planner_request_and_logging(monkeypatch):
    pytest.importorskip("anthropic")
    monkeypatch.delenv("RT_TASK_MODEL", raising=False)
    monkeypatch.delenv("RT_TASK_EFFORT", raising=False)
    fake = FakeClient(resp(json.dumps({"recipes": ["plush_to_pad", "cup_to_pad"], "unsupported": [], "clarify": ""})))
    rec = tasklayer.plan("先挂件后杯子", tasklayer.ClaudePlanner(client=fake), save=False)
    assert rec["executable"] and rec["out"]["recipes"] == ["plush_to_pad", "cup_to_pad"]
    kw = fake.sent[0]
    assert kw["model"] == "claude-opus-5-5" and kw["messages"] == [{"role": "user", "content": "先挂件后杯子"}]
    assert kw["output_config"]["effort"] == "medium" and kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["output_config"]["format"]["schema"]["properties"]["recipes"]["items"]["enum"] == [r["id"] for r in tasklayer.catalog()["recipes"]]
    assert kw["fallbacks"] == "default" and kw["betas"] == [tasklayer.FALLBACK_BETA] and "medbox_to_start" in kw["system"]
    c = rec["call"]
    assert (c["served_model"], c["input_tokens"], c["output_tokens"], c["request_id"], c["fallback"]) == ("claude-opus-5-5", 900, 120, "req_1", False)


@pytest.mark.parametrize("reply,error", [
    (resp(stop="refusal", category="cyber"), "refusal (cyber)"),
    (resp(stop="max_tokens"), "max_tokens"),
    (resp(text="{not json"), "bad_json"),
])
def test_claude_planner_failures_mean_nothing_runs(reply, error):
    pytest.importorskip("anthropic")
    rec = tasklayer.plan("放药盒", tasklayer.ClaudePlanner(client=FakeClient(reply)), save=False)
    assert not rec["executable"] and rec["call"]["error"] == error


def test_claude_recovery_is_limited_to_the_recipe_options():
    pytest.importorskip("anthropic")
    fake = FakeClient(resp(json.dumps({"option": "abort", "why": "已经在垫子上了"}),
                           iterations=[SimpleNamespace(type="message"), SimpleNamespace(type="fallback_message")], model="claude-opus-4-8"))
    sit = dict(recipe=dict(id="plush_to_pad", what="…"), attempt=1, max_attempts=2, failure=dict(reason="placement_off"), earlier=[])
    d = tasklayer.recover(tasklayer.ClaudePlanner(client=fake), sit, ["restart", "abort"])
    assert (d["option"], d["by"], d["call"]["fallback"], d["call"]["served_model"]) == ("abort", "task_layer", True, "claude-opus-4-8")
    assert fake.sent[0]["output_config"]["format"]["schema"]["properties"]["option"]["enum"] == ["restart", "abort"]
