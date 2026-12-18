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


def fake_anthropic(monkeypatch, **auth):
    """假的 anthropic 包：客户端带着给定的凭据属性（api_key / auth_token / credentials / default_headers），记下每条请求。"""
    made, sent = [], []

    class Anthropic:
        def __init__(self, **kw):
            assert kw == {}                                             # 不替 SDK 传钥匙：它自己从环境找
            made.append(self)
            self.api_key, self.auth_token, self.credentials = auth.get("api_key"), auth.get("auth_token"), auth.get("credentials")
            self.default_headers = auth.get("headers", {})
            self.beta = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: sent.append(kw) or resp(
                json.dumps({"recipes": ["medbox_to_pad"], "unsupported": [], "clarify": ""}))))

    class APIStatusError(Exception):
        pass

    class APIConnectionError(Exception):
        pass

    monkeypatch.setitem(__import__("sys").modules, "anthropic",
                        SimpleNamespace(Anthropic=Anthropic, APIStatusError=APIStatusError, APIConnectionError=APIConnectionError))
    return made, sent


def test_claude_without_credentials_stops_before_any_request(monkeypatch):
    """审查时复现：没凭据时 SDK 到发请求才抛 TypeError，评测脚本把 47 条全记成 eval_error、照样写结果文件、返回 0。"""
    made, sent = fake_anthropic(monkeypatch)
    p = tasklayer.ClaudePlanner()
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY.*自己的终端"):
        p.ready()
    with pytest.raises(SystemExit, match="凭据"):
        tasklayer.plan("放药盒", p, save=False)                       # rt ask 也一样：在问模型之前停，不是 TypeError
    assert sent == [] and p._client is None


@pytest.mark.parametrize("auth", [dict(api_key="sk-ant-x"), dict(auth_token="tok"), dict(credentials=object()),
                                  dict(headers={"X-Api-Key": "k"}), dict(headers={"Authorization": "Bearer t"})])
def test_claude_with_any_kind_of_credentials_is_ready_once(monkeypatch, auth):
    made, sent = fake_anthropic(monkeypatch, **auth)
    p = tasklayer.ClaudePlanner()
    client = p.ready()
    assert p.ready() is client and len(made) == 1
    rec = tasklayer.plan("放药盒", p, save=False)
    tasklayer.plan("放药盒", p, save=False)
    assert rec["executable"] and len(sent) == 2 and len(made) == 1      # 客户端建一次，之后复用


def test_claude_ready_with_an_injected_client_does_not_import_the_sdk(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "anthropic", None)
    fake = FakeClient(resp("{}"))
    assert tasklayer.ClaudePlanner(client=fake).ready() is fake


def test_claude_ready_against_the_real_sdk_offline(monkeypatch, tmp_path):
    """真的 anthropic 包（没装就跳过）：属性名对得上；建客户端不联网。"""
    pytest.importorskip("anthropic")
    import socket

    def no_net(*a, **k):
        raise AssertionError("建客户端不该联网")

    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, no_net)
    monkeypatch.setattr(socket, "create_connection", no_net)
    monkeypatch.setattr(socket, "getaddrinfo", no_net)
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ANTHROPIC_CONFIG_DIR", "ANTHROPIC_CUSTOM_HEADERS",
              "ANTHROPIC_FEDERATION_RULE_ID", "ANTHROPIC_ORGANIZATION_ID", "ANTHROPIC_IDENTITY_TOKEN", "ANTHROPIC_IDENTITY_TOKEN_FILE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))                          # 本机的 anthropic 配置目录也指到空处
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        tasklayer.ClaudePlanner().ready()
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "nowhere"))
    with pytest.raises(SystemExit, match="凭据配置有问题"):               # 指的配置文件不在：SDK 建客户端时就抛
        tasklayer.ClaudePlanner().ready()
    monkeypatch.delenv("ANTHROPIC_CONFIG_DIR")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-a-key")
    p = tasklayer.ClaudePlanner()
    assert p.ready() is p._client is not None


# ---------- 系统提示：重构后 claude 发的字节不变；模板改了要过金哈希 ----------

FIXED_CAT = {"objects": [{"id": "box", "names": ["盒子", "box"], "material": "纸盒"}],
             "recipes": [{"id": "box_to_pad", "object": "box", "from_region": "start", "to_region": "pad",
                          "what": "从起点区拿 box，放到放置垫", "says": ["把盒子放过去"]}]}
# 2026-12-18 重构之前（提交 71bb24a 的 ClaudePlanner.plan / recover 里内联的 .format）对 FIXED_CAT 和 [restart, abort] 发的系统提示
CLAUDE_PLAN_SYSTEM_SHA256 = "3d8bfa32072961c509938baa23bab84ced2fadd32fc3da07532153e2b4a0357f"
CLAUDE_RECOVERY_SYSTEM_SHA256 = "5aeaa4152631130e3d1a883f83341e13b1eed6bfcd71c956f53eba2216866fbd"
PLAN_SYSTEM_SHA256 = "e4f1370a69707a200cfe16bda0d6dac5b77ae638be08d1b1fb35093394afebcb"
RECOVERY_SYSTEM_SHA256 = "5898c0e75c9472a8f1990849c5ad03f010875f06b227471a56981856e8f5780e"
# deepseek 对 FIXED_CAT 和 [restart, abort] 实际发的系统提示（含 schema 写成的文字、示例、拼接顺序）；2026-12-18 第一版，没发过真请求
DEEPSEEK_PLAN_SYSTEM_SHA256 = "79e85f274a6f9080bcc0af89e084ff2c2530f8c409672cea91119fd59131d95f"
DEEPSEEK_RECOVERY_SYSTEM_SHA256 = "2b816ebfdadc8e738b268dab4114654dd1b38bb8b64ac618aec6a2972caf3223"
PROMPT_TEMPLATE_SHA = "2e76d56e03ec"


def sha256(s):
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest()


def test_claude_system_prompt_bytes_are_unchanged_by_the_refactor():
    pytest.importorskip("anthropic")
    fake = FakeClient(resp(json.dumps({"recipes": ["box_to_pad"], "unsupported": [], "clarify": ""})))
    p = tasklayer.ClaudePlanner(client=fake)
    p.plan("把盒子放过去", FIXED_CAT)
    p.recover({"failure": {"reason": "not_found"}}, ["restart", "abort"])
    plan_sys, rec_sys = fake.sent[0]["system"], fake.sent[1]["system"]
    assert sha256(plan_sys) == CLAUDE_PLAN_SYSTEM_SHA256 and plan_sys == tasklayer.plan_system(FIXED_CAT)
    assert sha256(rec_sys) == CLAUDE_RECOVERY_SYSTEM_SHA256 and rec_sys == tasklayer.recovery_system(["restart", "abort"])
    cat = tasklayer.catalog()
    rec = tasklayer.plan("放药盒", tasklayer.ClaudePlanner(client=fake), save=False)
    assert fake.sent[-1]["system"] == tasklayer.plan_system(cat)                 # 用真库时也就是 plan_system，后面不接东西
    assert rec["call"]["system_sha"] == tasklayer.prompt_sha(tasklayer.plan_system(cat))


def test_prompt_templates_are_frozen(monkeypatch):
    """改了任何一段提示（含 deepseek 的 JSON 说明、原因码解释），这里就不过：故意改的，同时更新金值，并重跑一批评测（结果文件里记着 prompt_template_sha）。"""
    monkeypatch.delenv("RT_DEEPSEEK_THINKING", raising=False)
    assert sha256(tasklayer.PLAN_SYSTEM) == PLAN_SYSTEM_SHA256
    assert sha256(tasklayer.RECOVERY_SYSTEM) == RECOVERY_SYSTEM_SHA256
    assert tasklayer.prompt_template_sha() == PROMPT_TEMPLATE_SHA
    ds = tasklayer.DeepSeekPlanner(client=object())                     # 金值对的是真发出去的整段，不是拿代码比代码
    assert sha256(ds.plan_prompt(FIXED_CAT)) == DEEPSEEK_PLAN_SYSTEM_SHA256
    assert sha256(ds.recovery_prompt(["restart", "abort"])) == DEEPSEEK_RECOVERY_SYSTEM_SHA256


@pytest.mark.parametrize("change", ["schema_field", "block_order", "catalog_indent", "option_bullets"])
def test_prompt_template_sha_sees_schema_and_assembly_changes(monkeypatch, change):
    """schema 多一个字段、JSON 说明里 schema 和示例换个顺序、库的缩进、选项的写法：结果文件里的 prompt_template_sha 都要跟着变。
    （claude 的 schema 走 output_config，不在系统提示里，per-run 的 prompt_sha 看不到它，只能靠这个值。）"""
    before = tasklayer.prompt_template_sha()
    if change == "schema_field":
        orig = tasklayer.plan_schema

        def plan_schema(cat):
            s = orig(cat)
            s["properties"]["clarify"]["description"] = "要问操作者的话"
            return s
        monkeypatch.setattr(tasklayer, "plan_schema", plan_schema)
    elif change == "block_order":
        monkeypatch.setattr(tasklayer, "deepseek_json_block", lambda schema, example: (
            tasklayer.DEEPSEEK_JSON_EXAMPLE + json.dumps(example, ensure_ascii=False) + tasklayer.DEEPSEEK_JSON_HEAD + json.dumps(schema, ensure_ascii=False)))
    elif change == "catalog_indent":
        monkeypatch.setattr(tasklayer, "plan_system", lambda cat: tasklayer.PLAN_SYSTEM.format(catalog=json.dumps(cat, ensure_ascii=False, indent=2)))
    else:
        monkeypatch.setattr(tasklayer, "recovery_system", lambda options: tasklayer.RECOVERY_SYSTEM.format(
            options="\n".join(f"* {o}：{tasklayer.RECOVERY_TEXT.get(o, o)}" for o in options)))
    assert tasklayer.prompt_template_sha() != before


# ---------- deepseek 规划器：假客户端，不联网，不要 openai 包 ----------

class DSClient:
    def __init__(self, reply):
        self.sent, self.reply = [], reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.sent.append(kw)
        r = self.reply(kw) if callable(self.reply) else self.reply
        if isinstance(r, BaseException):
            raise r
        return r


def ds_resp(content="", finish="stop", reasoning="先想一想", usage=True, model="deepseek-flash"):
    u = SimpleNamespace(prompt_tokens=1000, completion_tokens=300, total_tokens=1300, prompt_cache_hit_tokens=896, prompt_cache_miss_tokens=104,
                        completion_tokens_details=SimpleNamespace(reasoning_tokens=260)) if usage else None
    return SimpleNamespace(id="resp-1", object="chat.completion", model=model, system_fingerprint="fp_1", _request_id=None, usage=u,
                           choices=[SimpleNamespace(index=0, finish_reason=finish, message=SimpleNamespace(role="assistant", content=content,
                                                                                                          reasoning_content=reasoning))])


class StatusError(Exception):                     # 形状和 openai.APIStatusError 一样：有 status_code 和 message
    def __init__(self, name, status_code, message):
        super().__init__(message)
        self.status_code, self.message = status_code, message
        self.__class__ = type(name, (StatusError,), {})


class APIConnectionError(Exception):
    pass


PLAN_OK = {"recipes": ["plush_to_pad", "cup_to_pad"], "unsupported": [], "clarify": ""}
SIT = dict(recipe=dict(id="plush_to_pad", what="…"), attempt=1, max_attempts=2, failure=dict(reason="placement_off"), earlier=[])


@pytest.fixture
def ds_env(monkeypatch):
    for k in ("RT_DEEPSEEK_MODEL", "RT_DEEPSEEK_THINKING", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setitem(__import__("sys").modules, "openai", None)       # 没装 openai 也得全过：测试不许 import 它


def ds_plan(reply, say="先挂件后杯子", **kw):
    fake = DSClient(reply)
    return tasklayer.plan(say, tasklayer.DeepSeekPlanner(client=fake, **kw), save=False), fake


def test_deepseek_request_shape(ds_env, monkeypatch):
    monkeypatch.setenv("RT_TASK_MODEL", "claude-x")                    # claude 的模型开关管不到 deepseek
    rec, fake = ds_plan(ds_resp(json.dumps(PLAN_OK)))
    assert rec["executable"] and rec["out"]["recipes"] == ["plush_to_pad", "cup_to_pad"] and rec["planner"] == "deepseek"
    kw = fake.sent[0]
    assert set(kw) == {"model", "max_tokens", "messages", "response_format", "extra_body"}      # 不设 temperature
    assert kw["model"] == "deepseek-flash" and kw["max_tokens"] == tasklayer.DEEPSEEK_MAX_TOKENS == 16000
    assert kw["response_format"] == {"type": "json_object"} and kw["extra_body"] == {"thinking": {"type": "enabled"}}
    cat = tasklayer.catalog()
    system = kw["messages"][0]
    assert system["role"] == "system" and "json" in system["content"].lower()
    assert system["content"] == tasklayer.plan_system(cat) + tasklayer.deepseek_json_block(tasklayer.plan_schema(cat), tasklayer.DEEPSEEK_PLAN_EXAMPLE)
    block = system["content"][len(tasklayer.plan_system(cat)):]
    assert json.dumps(tasklayer.plan_schema(cat), ensure_ascii=False) in block                 # 和 claude 拿到的是同一份 schema
    assert all(f'"{r["id"]}"' in block for r in cat["recipes"]) and "<配方 id>" in block
    assert kw["messages"][1] == {"role": "user", "content": "先挂件后杯子"} and len(kw["messages"]) == 2
    c = rec["call"]
    assert (c["planner"], c["purpose"], c["model"], c["thinking"], c["fallback"]) == ("deepseek", "choose_recipe", "deepseek-flash", "on", False)
    assert c["system_sha"] == tasklayer.prompt_sha(system["content"]) and "error" not in c


def test_deepseek_model_and_thinking_switches(ds_env, monkeypatch):
    monkeypatch.setenv("RT_DEEPSEEK_THINKING", "off")
    monkeypatch.setenv("RT_DEEPSEEK_MODEL", "deepseek-v4-pro")
    rec, fake = ds_plan(ds_resp(json.dumps(PLAN_OK)))
    assert fake.sent[0]["extra_body"] == {"thinking": {"type": "disabled"}} and fake.sent[0]["model"] == "deepseek-v4-pro"
    assert rec["call"]["thinking"] == "off" and rec["call"]["model"] == "deepseek-v4-pro"
    assert tasklayer.DeepSeekPlanner(thinking="on", model="deepseek-flash").thinking == "on"   # 构造参数优先于环境变量
    for bad in ("yes", "enabled", "ON", "1"):
        monkeypatch.setenv("RT_DEEPSEEK_THINKING", bad)
        with pytest.raises(SystemExit, match="RT_DEEPSEEK_THINKING"):
            tasklayer.DeepSeekPlanner()
    with pytest.raises(SystemExit):
        tasklayer.DeepSeekPlanner(thinking="max")
    p = tasklayer.DeepSeekPlanner(thinking="off")
    assert p.price["peak"] == dict(input_hit=0.044, input_miss=1.32, output=3.96) and p.price["source"] == tasklayer.DEEPSEEK_PRICE_SOURCE
    assert tasklayer.DeepSeekPlanner(model="deepseek-flash", thinking="off").price["off_peak"] == dict(input_hit=0.003, input_miss=0.15, output=0.60)
    assert tasklayer.DeepSeekPlanner(model="deepseek-unknown", thinking="off").price is None      # 价格表里没有就不猜


@pytest.mark.parametrize("out", [
    {"recipes": ["medbox_to_moon"], "unsupported": [], "clarify": ""},          # 库外的 id（JSON 模式不按枚举约束）
    {"recipes": ["<配方 id>"], "unsupported": [], "clarify": ""},               # 照抄了格式示例
    {"recipes": ["medbox_to_pad"], "unsupported": [], "clarify": "", "note": "好的"},   # 多余字段
    {"recipes": ["medbox_to_pad"], "unsupported": [], "clarify": None},         # clarify 写成 null：不替它改成空字符串
    {"recipes": "medbox_to_pad", "unsupported": [], "clarify": ""},
])
def test_deepseek_output_that_fails_check_plan_never_runs(ds_env, out):
    rec, _ = ds_plan(ds_resp(json.dumps(out, ensure_ascii=False)), say="放药盒")
    assert not rec["executable"] and rec["problems"] and "error" not in rec["call"] and rec["out"] == out


def _err(name, code, msg):
    return StatusError(name, code, msg)


@pytest.mark.parametrize("reply,error", [
    (ds_resp(""), "empty_content"),
    (ds_resp("   \n  "), "empty_content"),                                     # 文档：回不出 JSON 时内容换成空格，finish_reason 仍是 stop
    (ds_resp(None), "empty_content"),
    (ds_resp("{bad"), "bad_json"),
    (ds_resp('```json\n{"recipes": [], "unsupported": [], "clarify": ""}\n```'), "bad_json"),   # 代码块不替它剥
    (ds_resp('{"recipes": ["medbox_to', finish="length"), "max_tokens"),
    (ds_resp("", finish="content_filter"), "refusal (content_filter)"),
    (ds_resp("", finish="insufficient_system_resource"), "stop_reason insufficient_system_resource"),
    (ds_resp(json.dumps(PLAN_OK), finish="aborted"), "stop_reason aborted"),
    (SimpleNamespace(id="x", model="deepseek-flash", choices=[], usage=None), "stop_reason None"),
    (_err("RateLimitError", 429, "Rate Limit Reached"), "RateLimitError 429: Rate Limit Reached"),
    (_err("InternalServerError", 503, "Server Overloaded"), "InternalServerError 503: Server Overloaded"),
    (APIConnectionError("Connection error."), "APIConnectionError: Connection error."),
    (TimeoutError("Request timed out."), "TimeoutError: Request timed out."),
])
def test_deepseek_failures_mean_nothing_runs(ds_env, reply, error):
    rec, fake = ds_plan(reply, say="放药盒")
    assert len(fake.sent) == 1 and not rec["executable"] and rec["out"] is None
    assert rec["call"]["error"] == error and rec["problems"] == [error]
    assert rec["call"]["latency_s"] is not None and rec["call"]["system_sha"] and rec["call"]["fallback"] is False


def test_deepseek_errors_are_redacted_and_capped(ds_env, monkeypatch):
    rec, _ = ds_plan(_err("AuthenticationError", 401, "Authentication Fails, Your api key: ****ab12 is invalid"))
    assert rec["call"]["error"] == "AuthenticationError 401: Authentication Fails, Your api key: [redacted] is invalid"
    rec, _ = ds_plan(_err("AuthenticationError", 401, "Incorrect API key provided: sk-abc123def456ghi. Check it"))
    assert "abc123" not in rec["call"]["error"] and "[redacted]" in rec["call"]["error"]
    monkeypatch.setenv("DEEPSEEK_API_KEY", "plainSECRETvalue0123456789")
    rec, _ = ds_plan(APIConnectionError("proxy said: plainSECRETvalue0123456789 rejected; Bearer zzz-token"))
    assert "plainSECRET" not in rec["call"]["error"] and "zzz-token" not in rec["call"]["error"]
    rec, _ = ds_plan(_err("BadRequestError", 400, "x" * 5000))
    assert len(rec["call"]["error"]) == tasklayer.MAX_ERROR_CHARS == 300
    assert tasklayer.redact("task-layer 正常的报错") == "task-layer 正常的报错"            # 不误伤普通文字


def test_deepseek_json_that_is_not_an_object_goes_to_check_plan(ds_env):
    assert tasklayer.DeepSeekPlanner(client=DSClient(ds_resp("[1, 2]"))).plan("放药盒", tasklayer.catalog())["out"] == [1, 2]   # 规划器原样交出
    rec, _ = ds_plan(ds_resp("[1, 2]"), say="放药盒")
    assert rec["problems"] == ["输出不是 JSON 对象"] and not rec["executable"] and "error" not in rec["call"]
    assert rec["out"] is None and rec["raw"] == "[1, 2]"               # 记录里的 out 只会是 dict 或 None；原文在 raw


@pytest.mark.parametrize("raw", ['["medbox_to_pad"]', "[]", "3", '"medbox_to_pad"'])
def test_ask_does_not_crash_when_the_model_answers_with_a_list(rt, monkeypatch, ds_env, raw):
    """rt ask 打印"排出来的"时用 out.get(...)：回的 JSON 不是对象，在执行之前就崩过（审查时用列表复现）。"""
    use(monkeypatch, tasklayer.DeepSeekPlanner(client=DSClient(ds_resp(raw))))
    out = rt("ask", "把药盒放到垫子上", "--planner", "deepseek", "--plan-only")
    assert out["ok"] is False and out["started"] is False and out["plan"]["out"] is None and out["plan"]["raw"] == raw
    assert out["plan"]["problems"] == ["输出不是 JSON 对象"] and runs() == set()
    out = rt("ask", "把药盒放到垫子上", "--planner", "deepseek", "--yes")
    assert out["ok"] is False and out["started"] is False and runs() == set()


def test_deepseek_usage_is_recorded_and_missing_usage_is_safe(ds_env):
    rec, _ = ds_plan(ds_resp(json.dumps(PLAN_OK), reasoning="想" * 42))
    c = rec["call"]
    assert (c["input_tokens"], c["output_tokens"], c["reasoning_tokens"], c["cache_hit_tokens"], c["cache_miss_tokens"]) == (1000, 300, 260, 896, 104)
    assert (c["served_model"], c["response_id"], c["request_id"], c["system_fingerprint"], c["stop_reason"], c["reasoning_chars"]) == \
        ("deepseek-flash", "resp-1", None, "fp_1", "stop", 42)
    assert isinstance(c["latency_s"], float) and len(c["system_sha"]) == 12
    rec, _ = ds_plan(ds_resp(json.dumps(PLAN_OK), usage=False, reasoning=None))
    c = rec["call"]
    assert rec["executable"] and all(c[k] is None for k in ("input_tokens", "output_tokens", "reasoning_tokens", "cache_hit_tokens", "cache_miss_tokens"))
    assert c["reasoning_chars"] == 0
    bare = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(PLAN_OK)))])
    rec, _ = ds_plan(bare)                                              # 响应里缺 id、model、usage 也不崩
    assert rec["executable"] and rec["call"]["served_model"] is None and rec["call"]["response_id"] is None


def test_deepseek_missing_key_stops_before_the_sdk_is_imported(ds_env, monkeypatch):
    import os

    class Watch(dict):
        def __init__(self, *a):
            super().__init__(*a)
            self.asked = []

        def get(self, k, d=None):
            self.asked.append(k)
            return super().get(k, d)

        def __getitem__(self, k):
            self.asked.append(k)
            return super().__getitem__(k)

    w = Watch(os.environ)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(os, "environ", w)
        p = tasklayer.get_planner("deepseek")                           # 只建对象：不读钥匙、不 import openai、不建客户端
    assert isinstance(p, tasklayer.DeepSeekPlanner) and p._client is None and "DEEPSEEK_API_KEY" not in w.asked
    assert "RT_DEEPSEEK_THINKING" in w.asked                            # 看的是开关，不是钥匙（Watch 本身没坏）
    # ds_env 已经把 openai 换成 None：要是先 import openai，报的会是"要 openai 包"
    with pytest.raises(SystemExit, match="DEEPSEEK_API_KEY"):
        tasklayer.plan("放药盒", p, save=False)
    with pytest.raises(SystemExit, match="自己的终端"):
        p.ready()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "  ")
    with pytest.raises(SystemExit, match="DEEPSEEK_API_KEY"):
        p.ready()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-0123456789")
    with pytest.raises(SystemExit, match="openai"):
        p.ready()
    assert p._client is None


class FakeOpenAI:
    made = []

    def __init__(self, **kw):
        FakeOpenAI.made.append(kw)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.sent = []

    def _create(self, **kw):
        self.sent.append(kw)
        system = kw["messages"][0]["content"]
        if '"option"' in system:
            return ds_resp(json.dumps({"option": "abort", "why": "已经在垫子上了"}, ensure_ascii=False))
        return ds_resp(json.dumps(PLAN_OK))


def test_deepseek_key_goes_only_to_the_client_constructor(ds_env, monkeypatch):
    key = "sk-TESTKEY-0123456789abcdef"
    monkeypatch.setenv("DEEPSEEK_API_KEY", key)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://elsewhere.example")    # 地址是常量，显式传，不跟着环境变量走
    FakeOpenAI.made = []
    monkeypatch.setitem(__import__("sys").modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI, __version__="9.9.9"))
    p = tasklayer.DeepSeekPlanner()
    rec = tasklayer.plan("先挂件后杯子", p, save=False)
    d = tasklayer.recover(p, SIT, ["restart", "abort"])
    assert FakeOpenAI.made == [dict(api_key=key, base_url="https://api.deepseek.com", timeout=60.0, max_retries=2)]
    client = p._client
    assert len(client.sent) == 2 and rec["executable"] and (d["option"], d["by"]) == ("abort", "task_layer")
    for blob in (json.dumps(client.sent, ensure_ascii=False, default=str), json.dumps(rec, ensure_ascii=False), json.dumps(d, ensure_ascii=False)):
        assert key not in blob and "TESTKEY" not in blob
    assert p.sdk == "openai 9.9.9" and p.settings() == dict(model="deepseek-flash", thinking="on", max_tokens=16000, timeout_s=60.0,
                                                          max_retries=2, base_url="https://api.deepseek.com", sdk="openai 9.9.9")
    client.chat.completions.create = lambda **kw: (_ for _ in ()).throw(APIConnectionError(f"failed with key {key}"))
    rec = tasklayer.plan("放药盒", p, save=False)
    assert key not in json.dumps(rec, ensure_ascii=False) and rec["call"]["error"].startswith("APIConnectionError: failed with key ")


def test_deepseek_recovery_is_limited_to_the_options(ds_env):
    opts = ["restart", "abort"]
    fake = DSClient(ds_resp(json.dumps({"option": "abort", "why": "已经在垫子上了"}, ensure_ascii=False)))
    d = tasklayer.recover(tasklayer.DeepSeekPlanner(client=fake), SIT, opts)
    assert (d["option"], d["by"], d["why"], d["call"]["purpose"]) == ("abort", "task_layer", "已经在垫子上了", "choose_recovery")
    system = fake.sent[0]["messages"][0]["content"]
    assert system.startswith(tasklayer.recovery_system(opts)) and "json" in system.lower()
    assert json.dumps(tasklayer.recovery_schema(opts), ensure_ascii=False) in system
    assert fake.sent[0]["messages"][1] == {"role": "user", "content": json.dumps(SIT, ensure_ascii=False, indent=1)}
    for reply, problems in [(ds_resp(""), ["empty_content"]),
                            (ds_resp(json.dumps({"option": "<选项之一>", "why": "<一句话>"}, ensure_ascii=False)), None),
                            (ds_resp(json.dumps({"option": "jump_to_pad", "why": "?"})), None),
                            (ds_resp("[]"), ["输出格式不对"])]:
        d = tasklayer.recover(tasklayer.DeepSeekPlanner(client=DSClient(reply)), SIT, opts)
        assert d["by"] == "policy" and d["option"] == "restart" and d["why"] is None and d["problems"]
        if problems:
            assert d["problems"] == problems


def test_planner_registry_and_who_costs_money():
    assert set(tasklayer.PLANNERS) == {"keyword", "claude", "deepseek"}
    assert tasklayer.ClaudePlanner.paid and tasklayer.DeepSeekPlanner.paid and not getattr(tasklayer.KeywordPlanner, "paid", False)
    assert tasklayer.DeepSeekPlanner.name == "deepseek" and tasklayer.DEEPSEEK_BASE_URL == "https://api.deepseek.com"
    assert tasklayer.DEEPSEEK_DEFAULT_MODEL == "deepseek-flash" and tasklayer.DEEPSEEK_PRICE_AS_OF == "2026-12-18"
    for m in tasklayer.DEEPSEEK_PRICES.values():                        # 文档：低峰价是高峰价的一半
        assert all(abs(m["off_peak"][k] * 2 - m["peak"][k]) < 1e-12 for k in ("input_hit", "input_miss", "output"))
