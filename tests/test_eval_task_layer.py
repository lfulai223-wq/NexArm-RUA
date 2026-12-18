"""scripts/eval_task_layer.py：判分口径（scorer_version 2）、花钱前的确认、结果文件里记的东西。

不联网、不要 openai 包：deepseek 规划器用假客户端（和 test_tasklayer.py 同一个样子）。
"""
import importlib.util
import json
import re
import sys
from types import SimpleNamespace

import pytest

from nexarm_rt import config, tasklayer

_spec = importlib.util.spec_from_file_location("eval_task_layer", config.REPO / "scripts" / "eval_task_layer.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

STORED_V1 = config.REPO / "evals" / "results" / "keyword_keyword-v1_20261207_211125.json"
PLAN_OK = {"recipes": ["medbox_to_pad"], "unsupported": [], "clarify": ""}
REC_OK = {"option": "abort", "why": "已经在垫子上了"}


def ds_resp(content, finish="stop"):
    return SimpleNamespace(id="resp-1", model="deepseek-flash", system_fingerprint="fp_1",
                           choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=content, reasoning_content="想"))],
                           usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=300, prompt_cache_hit_tokens=896, prompt_cache_miss_tokens=104,
                                                 completion_tokens_details=SimpleNamespace(reasoning_tokens=260)))


def answer(kw):
    """按系统提示分：恢复的提示里有 "option"。"""
    if '"option"' in kw["messages"][0]["content"]:
        return ds_resp(json.dumps(REC_OK, ensure_ascii=False))
    return ds_resp(json.dumps(PLAN_OK))


class DSClient:
    def __init__(self, reply=answer):
        self.sent, self.reply = [], reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.sent.append(kw)
        r = self.reply(kw) if callable(self.reply) else self.reply
        if isinstance(r, BaseException):
            raise r
        return r


class RateLimitError(Exception):
    status_code, message = 429, "Rate Limit Reached"


@pytest.fixture(autouse=True)
def no_deepseek_env(monkeypatch):
    for k in ("RT_DEEPSEEK_MODEL", "RT_DEEPSEEK_THINKING", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setitem(sys.modules, "openai", None)


def use(monkeypatch, planner):
    monkeypatch.setattr(tasklayer, "get_planner", lambda name: planner)
    return planner


def deepseek(monkeypatch, reply=answer, **kw):
    fake = DSClient(reply)
    use(monkeypatch, tasklayer.DeepSeekPlanner(client=fake, **kw))
    return fake


def run(capsys, *argv):
    capsys.readouterr()
    rc = ev.main(list(argv))
    o = capsys.readouterr()
    lines = [json.loads(x) for x in o.out.strip().splitlines() if x.startswith("{")]
    return rc, lines, o.err


# ---------- 花钱之前 ----------

def test_paid_planner_without_yes_makes_no_call(monkeypatch, capsys):
    fake = deepseek(monkeypatch)
    rc, lines, err = run(capsys, "--planner", "deepseek", "--no-save")
    assert rc == 2 and lines == [] and fake.sent == []
    assert "47 次 API × 1 轮 = 47 次" in err and "deepseek-flash" in err and "思考 on" in err and "$" in err and "--yes" in err
    assert tasklayer.DEEPSEEK_PRICE_SOURCE in err and "2026-12-18" in err and "上限" in err
    up, worst = (float(x) for x in re.search(r"上限 \$([\d.]+)（.*最坏 \$([\d.]+)", err).groups())
    assert "每条最多发 3 次" in err and worst == pytest.approx(3 * up, abs=0.02)    # SDK 重试另算（超时重发的可能照样计费）
    rc, _, err = run(capsys, "--planner", "deepseek", "--rounds", "3", "--only", "d01,v01")
    assert rc == 2 and "2 次 API × 3 轮 = 6 次" in err and fake.sent == []


class NoCalls:
    """claude 的假客户端：门要是失守，第一条请求就在这里炸（不会用真 SDK 发出去）。"""
    def __init__(self):
        self.sent = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.sent.append(kw)
        raise AssertionError("没带 --yes 就不该发请求")


def test_claude_is_gated_too_and_says_the_price_is_unknown(monkeypatch, capsys):
    fake = NoCalls()
    use(monkeypatch, tasklayer.ClaudePlanner(client=fake))
    monkeypatch.setitem(sys.modules, "anthropic", None)                     # 门前不 import anthropic
    rc, lines, err = run(capsys, "--planner", "claude", "--no-save")
    assert rc == 2 and lines == [] and fake.sent == [] and "47 次" in err and "价格未知" in err


def test_claude_yes_without_credentials_stops_before_any_call_and_writes_nothing(monkeypatch, tmp_path):
    """审查时复现：没凭据 → 47 条全是 eval_error、写了结果文件、返回 0。现在 ready() 在第一条之前就停。"""
    made = []

    class Anthropic:                                                         # 假 SDK：找不到任何凭据
        api_key = auth_token = credentials = None
        default_headers = {}

        def __init__(self, **kw):
            made.append(kw)
            self.beta = SimpleNamespace(messages=SimpleNamespace(create=NoCalls()._create))

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=Anthropic, APIStatusError=OSError, APIConnectionError=OSError))
    use(monkeypatch, tasklayer.ClaudePlanner())
    with pytest.raises(SystemExit, match="凭据"):
        ev.main(["--planner", "claude", "--yes", "--only", "d01,r01,v01", "--out-dir", str(tmp_path / "results")])
    assert made == [{}] and not (tmp_path / "results").exists()


def test_yes_without_a_key_stops_before_any_call(monkeypatch):
    use(monkeypatch, tasklayer.DeepSeekPlanner())                            # 没有注入客户端：要走 ready()

    def boom(*a, **k):
        raise AssertionError("没钥匙就不该开始问")

    monkeypatch.setattr(tasklayer, "plan", boom)
    monkeypatch.setattr(tasklayer, "recover", boom)
    with pytest.raises(SystemExit, match="DEEPSEEK_API_KEY"):
        ev.main(["--planner", "deepseek", "--yes", "--no-save"])
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-0123456789")
    with pytest.raises(SystemExit, match="openai"):                         # 有钥匙、没装包：也在第一条请求之前停
        ev.main(["--planner", "deepseek", "--yes", "--no-save"])


def test_yes_with_only_three_cases_makes_exactly_three_calls(monkeypatch, capsys):
    fake = deepseek(monkeypatch)
    rc, lines, _ = run(capsys, "--planner", "deepseek", "--yes", "--no-save", "--only", "d01,r01,v01")
    assert rc == 0 and len(fake.sent) == 3 and len(lines) == 1
    s = lines[0]
    assert (s["plan_n"], s["plan_correct"], s["plan_wrong_execution"], s["recovery_n"], s["recovery_correct"]) == (2, 1, 1, 1, 1)
    assert (s["plan_invalid_output"], s["recovery_correct_by_model"], s["recovery_fell_back_to_policy"]) == (0, 1, 0)
    assert (s["input_tokens"], s["output_tokens"], s["reasoning_tokens"], s["cache_hit_tokens"], s["cache_miss_tokens"]) == (3000, 900, 780, 2688, 312)
    assert s["cost_usd"] == pytest.approx(3 * (896 * 0.006 + 104 * 0.30 + 300 * 1.20) / 1e6, abs=1e-8) and "高峰价" in s["cost_note"]
    assert s["stop_reasons"] == {"stop": 3} and s["error_kinds"] == {} and s["served_models"] == {"deepseek-flash": 3}
    assert set(s["latency_s_by_purpose"]) == {"choose_recipe", "choose_recovery"} and all(s["latency_s_by_purpose"].values())
    assert {k: len(v) for k, v in s["system_shas"].items()} == {"choose_recipe": 1, "choose_recovery": 1}   # 一批里提示没变
    assert s["system_shas"]["choose_recipe"] == {tasklayer.prompt_sha(fake.sent[0]["messages"][0]["content"]): 2}


# ---------- 判分 v2 ----------

def test_keyword_scores_do_not_change_under_scorer_v2(capsys):
    rc, (s,), _ = run(capsys, "--planner", "keyword", "--no-save")
    assert rc == 0 and (s["plan_correct"], s["plan_n"], s["recovery_correct"], s["recovery_n"]) == (17, 41, 3, 6)
    assert s["plan_invalid_output"] == 0 and s["recovery_correct_by_model"] == 3 and s["recovery_fell_back_to_policy"] == 0
    old = json.loads(STORED_V1.read_text())["summary"]
    for k in ("plan_n", "plan_correct", "plan_wrong_execution", "plan_refused", "plan_acceptable_ask", "by_cat", "recovery_n", "recovery_correct"):
        assert s[k] == old[k], k


def test_an_always_failing_planner_scores_zero(monkeypatch, capsys):
    """v1 的判分会给它 plan 15/41（拒绝那一支）、recovery 3/6（规矩兜底碰巧选中）。"""
    fake = deepseek(monkeypatch, reply=RateLimitError("Rate Limit Reached"))
    rc, (s,), _ = run(capsys, "--planner", "deepseek", "--yes", "--no-save")
    assert rc == 0 and len(fake.sent) == 47
    assert (s["plan_correct"], s["plan_invalid_output"], s["plan_wrong_execution"], s["plan_refused"], s["plan_acceptable_ask"]) == (0, 41, 0, 0, 0)
    assert (s["recovery_correct"], s["recovery_correct_by_model"], s["recovery_fell_back_to_policy"]) == (0, 0, 6)
    assert s["recovery_fallback_matched_expect"] == 3                       # 系统层面兜底选中了几次，照实另记
    assert s["errors"] == 47 and s["error_kinds"] == {"RateLimitError 429": 47} and s["cost_usd"] == 0


def test_old_scorer_gap_is_closed_for_planners_without_error_strings(monkeypatch, capsys):
    """就算规划器没写 error、只是回了过不了检查的东西，也是 invalid_output / fallback。"""
    class Junk:
        name = "junk"

        def plan(self, instruction, cat):
            return dict(raw="{}", out={}, call=dict(planner="junk"))

        def recover(self, sit, options):
            return dict(raw="{}", out={}, call=dict(planner="junk"))

    use(monkeypatch, Junk())
    rc, (s,), _ = run(capsys, "--no-save")
    assert (s["plan_correct"], s["plan_invalid_output"], s["recovery_correct"], s["recovery_fell_back_to_policy"]) == (0, 41, 0, 6)


def test_a_planner_that_does_nothing_is_visible_in_the_summary(monkeypatch, capsys):
    """输出合法、一件不排、恢复总选 restart：v2 下它也有 plan 15/41（拒绝那一支是真对）、recovery 3/6。
    summary 里把这个底单列出来：plan_refuse_n 是它白拿的，plan_correct_execute 是 0。"""
    class Idle:
        name = "idle"

        def plan(self, instruction, cat):
            return dict(raw="", out={"recipes": [], "unsupported": [], "clarify": ""}, call=dict(planner="idle"))

        def recover(self, sit, options):
            return dict(raw="", out={"option": "restart", "why": "总是重来"}, call=dict(planner="idle"))

    use(monkeypatch, Idle())
    rc, (s,), err = run(capsys, "--no-save")
    assert (s["plan_correct"], s["plan_refuse_n"], s["plan_correct_execute"], s["plan_acceptable_ask"]) == (15, 15, 0, 3)
    assert s["recovery_correct"] == 3 and "期望拒绝的有 15 条" in err
    rc, (k,), _ = run(capsys, "--planner", "keyword", "--no-save")            # 基线：17 对里有几条是真执行对的
    assert k["plan_refuse_n"] == 15 and k["plan_correct_execute"] == k["plan_correct"] - k["by_cat"].get("refuse", {}).get("correct", 0)


class Flaky:
    """规划器在指定的用例上抛异常（评测脚本这一层的 eval_error），其余照 keyword 答。"""
    name = "flaky"

    def __init__(self, bad_says=(), bad_recover=False):
        self.bad_says, self.bad_recover, self.calls = set(bad_says), bad_recover, 0
        self.kw = tasklayer.KeywordPlanner()

    def plan(self, instruction, cat):
        self.calls += 1
        if not self.bad_says or instruction in self.bad_says:
            raise RuntimeError("kaboom with sk-secret0123456789 inside")
        return self.kw.plan(instruction, cat)

    def recover(self, sit, options):
        self.calls += 1
        if self.bad_recover:
            raise ValueError("bad recover, Bearer abc.def")
        return self.kw.recover(sit, options)


def test_eval_error_rows_are_redacted_saved_and_make_the_exit_code_nonzero(monkeypatch, capsys, tmp_path):
    cases = {c["id"]: c for c in __import__("yaml").safe_load((config.REPO / "evals" / "task_layer_v1.yaml").read_text())["plan"]}
    p = use(monkeypatch, Flaky(bad_says=[cases["d02"]["say"]], bad_recover=True))
    rc, (s,), err = run(capsys, "--only", "d01,d02,v01", "--out-dir", str(tmp_path))
    assert rc == 1 and p.calls == 3 and s["eval_errors"] == 2 and "eval_error" in err and "返回 1" in err
    (f,) = tmp_path.glob("*.json")                                            # 有一条是真结果：照样写文件
    d = json.loads(f.read_text())
    rows = {r["id"]: r for r in d["rows"]}
    assert (rows["d01"]["result"], rows["d02"]["result"], rows["v01"]["result"]) == ("correct", "eval_error", "eval_error")
    assert rows["d02"]["error"] == "RuntimeError: kaboom with [redacted] inside" and rows["v01"]["error"] == "ValueError: bad recover, [redacted]"
    assert rows["d02"]["call"] == {} and rows["v01"]["got"] is None and d["incomplete"] is False and d["stopped"] is None
    assert "sk-secret" not in f.read_text() and "sk-secret" not in err and "abc.def" not in err


def test_a_streak_of_eval_errors_stops_the_run_and_writes_no_file(monkeypatch, capsys, tmp_path):
    """每条都抛（配置或代码的问题）：连着 3 条就停，不把 47 条错误写进 evals/results，返回 1，后面的轮也不跑。"""
    p = use(monkeypatch, Flaky())
    rc, (s,), err = run(capsys, "--rounds", "2", "--out-dir", str(tmp_path / "results"))
    assert rc == 1 and p.calls == ev.EVAL_ERROR_STREAK == 3 and s["plan_n"] == 3 and s["eval_errors"] == 3
    assert not (tmp_path / "results").exists() and "不写结果文件" in err and "连着 3 条" in err


def test_a_streak_after_real_results_keeps_them(monkeypatch, capsys, tmp_path):
    cases = {c["id"]: c for c in __import__("yaml").safe_load((config.REPO / "evals" / "task_layer_v1.yaml").read_text())["plan"]}
    p = use(monkeypatch, Flaky(bad_says=[cases[i]["say"] for i in ("d02", "d03", "d04")]))
    rc, _, _ = run(capsys, "--only", "d01,d02,d03,d04,d05", "--out-dir", str(tmp_path))
    (f,) = tmp_path.glob("*.json")
    d = json.loads(f.read_text())
    assert rc == 1 and p.calls == 4 and [r["result"] for r in d["rows"]] == ["correct", "eval_error", "eval_error", "eval_error"]
    assert d["incomplete"] is True and d["stopped"] == "eval_error_streak"


@pytest.mark.parametrize("out", [
    {"recipes": ["medbox_to_moon"], "unsupported": [], "clarify": ""},
    {"recipes": ["<配方 id>"], "unsupported": [], "clarify": ""},
    {"recipes": [], "unsupported": ["剪刀"], "clarify": "", "extra": 1},
    {"recipes": [], "unsupported": ["剪刀"], "clarify": None},
    ["medbox_to_pad"],
])
def test_output_that_fails_check_plan_scores_invalid_output_even_on_refuse_cases(out):
    p = tasklayer.DeepSeekPlanner(client=DSClient(ds_resp(json.dumps(out, ensure_ascii=False))))
    for case in ({"id": "r01", "cat": "refuse", "say": "把剪刀放到垫子上", "expect": "refuse"},
                 {"id": "d01", "cat": "direct", "say": "把药盒放到垫子上", "expect": ["medbox_to_pad"]},
                 {"id": "a01", "cat": "set", "say": "把那个放过去", "expect": ["medbox_to_pad"], "ok_to_ask": True}):
        rec = tasklayer.plan(case["say"], p, save=False)
        assert ev.score_plan(case, rec) == "invalid_output"


def test_json_that_is_not_an_object_no_longer_crashes_the_eval(monkeypatch, capsys, tmp_path):
    deepseek(monkeypatch, reply=ds_resp('["medbox_to_pad"]'))
    rc, (s,), _ = run(capsys, "--planner", "deepseek", "--yes", "--only", "d01,o01,v01", "--out-dir", str(tmp_path))
    assert rc == 0 and s["plan_invalid_output"] == 2 and s["recovery_fell_back_to_policy"] == 1 and s["eval_errors"] == 0
    (f,) = tmp_path.glob("*.json")
    rows = json.loads(f.read_text())["rows"]
    assert [(r["id"], r["result"], r["got"]) for r in rows] == [("d01", "invalid_output", None), ("o01", "invalid_output", None),
                                                                 ("v01", "fallback", "restart")]
    assert rows[0]["problems"] == ["输出不是 JSON 对象"] and rows[0]["raw"] == '["medbox_to_pad"]'


# ---------- 结果文件 ----------

def test_rounds_write_one_file_each_with_the_same_prompt(monkeypatch, capsys, tmp_path):
    fake = deepseek(monkeypatch)
    rc, lines, err = run(capsys, "--planner", "deepseek", "--yes", "--rounds", "2", "--out-dir", str(tmp_path), "--only", "d01,v01")
    assert rc == 0 and len(lines) == 2 and len(fake.sent) == 4
    files = sorted(tmp_path.glob("*.json"))
    assert [re.fullmatch(r"deepseek_deepseek-flash_think-on_only2_(\d{8}_\d{6})_r(\d)\.json", f.name) is not None for f in files] == [True, True]
    d1, d2 = (json.loads(f.read_text()) for f in files)
    assert (d1["round"], d2["round"], d1["rounds"], d2["rounds"]) == (1, 2, 2, 2) and d1["batch"] == d2["batch"]
    assert files[0].name.endswith(f"{d1['batch']}_r1.json") and files[1].name.endswith(f"{d1['batch']}_r2.json")
    assert d1["prompt_sha"] == d2["prompt_sha"] and set(d1["prompt_sha"]) == {"plan", "recovery"}
    assert d1["summary"]["system_shas"]["choose_recipe"] == {d1["prompt_sha"]["plan"]: 1}
    assert d1["summary"]["system_shas"]["choose_recovery"] == {d1["prompt_sha"]["recovery"]["restart,abort"]: 1}
    assert d1["scorer_version"] == 2 and d1["prompt_template_sha"] == tasklayer.prompt_template_sha() and d1["incomplete"] is False
    assert d1["planner_config"] == dict(model="deepseek-flash", thinking="on", max_tokens=16000, timeout_s=60.0, max_retries=2,
                                        base_url="https://api.deepseek.com", sdk=None)
    assert (d1["planner"], d1["model"], d1["thinking"]) == ("deepseek", "deepseek-flash", "on")
    assert d1["price"]["source"] == tasklayer.DEEPSEEK_PRICE_SOURCE and d1["price"]["peak"]["output"] == 1.20
    assert re.fullmatch(r"[0-9a-f]{12}", d1["cases_sha"]) and d1["catalog_hash"] == tasklayer.catalog_hash(tasklayer.catalog())
    assert set(d1["git_dirty"]) == {"tasklayer", "eval_script", "cases"} and (d1["git_commit"] is None or re.fullmatch(r"[0-9a-f]{40}", d1["git_commit"]))


def test_thinking_off_shows_in_the_file_name(monkeypatch, capsys, tmp_path):
    deepseek(monkeypatch, thinking="off")
    run(capsys, "--planner", "deepseek", "--yes", "--out-dir", str(tmp_path), "--only", "d01")
    (f,) = tmp_path.glob("*.json")
    assert re.fullmatch(r"deepseek_deepseek-flash_think-off_only1_\d{8}_\d{6}_r1\.json", f.name)


def test_keyword_file_name_stays_compatible(capsys, tmp_path):
    rc, _, _ = run(capsys, "--planner", "keyword", "--out-dir", str(tmp_path))
    (f,) = tmp_path.glob("*.json")
    assert rc == 0 and re.fullmatch(r"keyword_keyword-v1_\d{8}_\d{6}\.json", f.name)
    d = json.loads(f.read_text())
    assert d["scorer_version"] == 2 and d["prompt_sha"] is None and d["price"] is None and d["summary"]["cost_usd"] is None
    assert d["planner_config"]["model"] == tasklayer.KEYWORD_VERSION and "problems" in d["rows"][0]


def test_ctrl_c_keeps_what_already_ran(monkeypatch, capsys, tmp_path):
    n = []

    def reply(kw):
        n.append(1)
        if len(n) == 2:
            raise KeyboardInterrupt
        return answer(kw)

    deepseek(monkeypatch, reply=reply)
    rc, (s,), err = run(capsys, "--planner", "deepseek", "--yes", "--rounds", "2", "--out-dir", str(tmp_path), "--only", "d01,d02,v01")
    assert rc == 130 and s["plan_n"] == 1 and "Ctrl-C" in err
    (f,) = tmp_path.glob("*.json")                                            # 第 2 轮不再跑
    d = json.loads(f.read_text())
    assert d["incomplete"] is True and [r["id"] for r in d["rows"]] == ["d01"]


def test_the_api_key_never_reaches_the_results_file(monkeypatch, capsys, tmp_path):
    key = "sk-TESTKEY-0123456789abcdef"
    monkeypatch.setenv("DEEPSEEK_API_KEY", key)
    made = []

    class FakeOpenAI:
        def __init__(self, **kw):
            made.append(kw)
            self.client = DSClient(lambda kw: RateLimitError(f"too fast for {key}") if '"option"' in kw["messages"][0]["content"] else answer(kw))
            self.chat = self.client.chat

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI, __version__="9.9.9"))
    use(monkeypatch, tasklayer.DeepSeekPlanner())
    rc, (s,), err = run(capsys, "--planner", "deepseek", "--yes", "--out-dir", str(tmp_path), "--only", "d01,v01")
    assert rc == 0 and len(made) == 1 and made[0]["api_key"] == key and s["error_kinds"] == {"RateLimitError 429": 1}
    (f,) = tmp_path.glob("*.json")
    text = f.read_text()
    assert key not in text and "TESTKEY" not in text and key not in err
    assert json.loads(text)["planner_config"]["sdk"] == "openai 9.9.9"
