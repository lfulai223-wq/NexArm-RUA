"""rt trial：评测试验的规矩。模拟后端上测（人的动作由测试里的"人"直接改模拟桌面），假硬件上测一遍通路。"""

import io
import json
import os

import pytest

from nexarm_rt import cli, config, library, queue, tasklayer, trial
from nexarm_rt.backends import get_backend
from nexarm_rt.runlog import RunLog, tree_hash

from test_p2_adapter import pytestmark as has_p2
from test_p2_adapter import testbox  # noqa: F401

OBJECTS = ["medbox_a", "cup", "toner", "plush"]


def spec_with(dtype, **over):
    """一份只有一次试验的规格：顺序固定成 药盒 → 杯子 → 瓶子 → 挂件，干扰落在给定的物体上。"""
    order = ["medbox_a", "cup", "toner", "plush"]
    d = {"type": dtype}
    if dtype == "D1":
        d.update(object="toner", hook="after_item", pos=2, to_pose="lying")
    elif dtype == "D2":
        d.update(object="cup", hook="after_locate", pos=2, to_cell="A")
    elif dtype == "D3":
        d.update(object="cup", hook="after_item", pos=3, to_cell="B")
    elif dtype == "D4":
        d.update(object="toner", hook="before_verify", pos=3)
    row = dict(id="t01", order=order, instruction=trial.instruction_for(order), start=dict(zip(sorted(order), "ABCD")), poses={"toner": "upright"},
               disturbance=d, expect={o: ("reported_not_placed" if dtype == "D4" and o == d["object"] else "placed") for o in order})
    return dict(spec_version=1, id="unit", task="T1", generator="test", seed=0, scene="desk_v1", objects=sorted(order), cells=list("ABCD"),
                pose_object="toner", poses=["upright", "lying"], types=[dtype], verify=True, keep_order=True, planner="keyword",
                budget=dict(trial.DEFAULT_BUDGET), trials=[row], **over)


class Person:
    """测试里的人：照提示动模拟桌面。forget_pad：第几次"拿走"时不拿（忘了）。"""

    def __init__(self, forget_pad=(), label=None, start="y", cannot=False, objects=OBJECTS):
        self.asked, self.forget_pad, self.label, self.start, self.cannot, self.clears = [], set(forget_pad), label, start, cannot, 0
        self.objects = sorted(objects)       # 结尾"还剩哪几件"按规格里的物体编号（规格可以比模拟桌面上的物体少）

    @staticmethod
    def path():
        return config.runs_dir() / f"mock_world_shared_{os.environ['RT_MOCK_SHARED']}.json"       # 现在这张桌子，不是目录里的第一张

    def world(self):
        return json.loads(self.path().read_text())

    def save(self, w):
        self.path().write_text(json.dumps(w))

    def take_from_pad(self, w, only=None):
        for oid, o in w["objects"].items():
            if o["region"] == "pad" and only in (None, oid):
                o["region"] = "taken"

    def __call__(self, kind, text, info):
        self.asked.append((kind, info.get("object")))
        if kind == "setup":
            return ""
        if kind in ("interventions", "void"):
            return "n"                                           # 结尾两问要敲字：直接回车不算
        if kind.endswith("_confirm"):
            return "y"
        if kind == "start":
            return self.start
        w = self.world()
        if kind == "label":
            return self.label or ("1" if w["objects"][info["object"]]["region"] == "pad" else "3")
        if kind in ("clear_pad", "clear_pad_again"):
            self.clears += kind == "clear_pad"
            if kind == "clear_pad_again" or self.clears not in self.forget_pad:
                self.take_from_pad(w)
                self.save(w)
            return ""
        if kind == "disturb":
            if self.cannot:
                return "n"
            o = w["objects"][info["object"]]
            if info["disturbance"] == "D2":
                o["x"] += 30.0                                   # 挪开：机械臂按旧位置去抓会夹空
            elif info["disturbance"] == "D3":
                o.update(w["home"][info["object"]])              # 放回起点区原来的地方
            elif info["disturbance"] == "D4":
                self.take_from_pad(w, only=info["object"])       # 验证之前从垫子上拿走
            self.save(w)
            return "d"
        if kind == "leftover":
            return " ".join(str(i) for i, oid in enumerate(self.objects, 1) if w["objects"][oid]["region"] == "start") or "0"
        raise AssertionError(kind)


@pytest.fixture
def table(monkeypatch):
    monkeypatch.setenv("RT_MOCK_SHARED", "t")
    monkeypatch.setenv("RT_MOCK_SCENARIO", "four")


def go(spec, person, tmp_path, backend="mock", tid="t01"):
    be = get_backend(backend, tmp_path / "be", library.scene("desk_v1"))
    return trial.run_trial(spec, tid, backend, lambda log: cli._ctx(log, allow_motion=True), trial.Human(reader=person), be, allow_dirty=True)


def skills(run_id):
    return [e["payload"]["skill"] for e in RunLog(config.runs_dir() / run_id).read_events() if e["kind"] == "skill_result"]


# ---------- 规格 ----------

def test_spec_is_fixed_by_the_seed_balanced_and_respects_the_order_constraints():
    types = [t for t in trial.D_TYPES for _ in range(2)]
    a = trial.make_spec("s", 20261212, OBJECTS, list("ABCD"), types, pose_object="toner")
    assert a == trial.make_spec("s", 20261212, OBJECTS, list("ABCD"), types, pose_object="toner")          # 同一个种子逐字相同
    assert a != trial.make_spec("s", 20261213, OBJECTS, list("ABCD"), types, pose_object="toner")
    assert trial.check_spec(a) == [] and [t["id"] for t in a["trials"]] == [f"t{i:02d}" for i in range(1, 11)]
    assert sorted(t["disturbance"]["type"] for t in a["trials"]) == sorted(types)                           # 每种两次
    cat = tasklayer.catalog()
    for seed in range(40):                                                                                  # 约束对很多种子都成立
        for t in trial.make_spec("s", seed, OBJECTS, list("ABCD"), types, pose_object="toner")["trials"]:
            d, order = t["disturbance"], t["order"]
            assert sorted(order) == sorted(OBJECTS) and sorted(t["start"].values()) == list("ABCD") and t["poses"]["toner"] in ("upright", "lying")
            if d["type"] == "D1":       # 瓶子不排第一；在它前一件做完时动它；换成另一种摆法
                assert d["object"] == "toner" and order.index("toner") == d["pos"] >= 1 and d["to_pose"] != t["poses"]["toner"]
            if d["type"] == "D2":       # 不是第一件；挪去第一件空出来的那格
                assert order.index(d["object"]) + 1 == d["pos"] >= 2 and d["to_cell"] == t["start"][order[0]]
            if d["type"] == "D3":       # 不是最后一件；在它后面那件做完时放回它自己的格子
                assert order.index(d["object"]) + 2 == d["pos"] <= len(order) and d["to_cell"] == t["start"][d["object"]]
            if d["type"] == "D4":
                assert order.index(d["object"]) + 1 == d["pos"]
            assert t["expect"] == {o: ("reported_not_placed" if d["type"] == "D4" and o == d["object"] else "placed") for o in OBJECTS}
            # 指令这句话，任务层的关键词规划器排出来的就是这个顺序
            got = tasklayer.KeywordPlanner().plan(t["instruction"], cat)["out"]
            assert [library.recipe(r)["goal"]["object"] for r in got["recipes"]] == order and not got["unsupported"]


def test_spec_refuses_what_it_cannot_schedule():
    with pytest.raises(ValueError, match="格子"):
        trial.make_spec("s", 1, OBJECTS, list("ABC"), ["D0"])
    with pytest.raises(ValueError, match="不认识"):
        trial.make_spec("s", 1, OBJECTS, list("ABCD"), ["D9"])
    with pytest.raises(ValueError, match="pose_object"):
        trial.make_spec("s", 1, OBJECTS, list("ABCD"), ["D1"])
    with pytest.raises(ValueError, match="至少要两件"):
        trial.make_spec("s", 1, ["cup"], ["A"], ["D2"])
    one = trial.make_spec("s", 1, ["medbox_a"], list("ABCD"), ["D0"] * 3, task="T0")                         # 单件任务（T0）
    assert [t["instruction"] for t in one["trials"]] == ["把药盒放到垫子上"] * 3 and trial.check_spec(one) == []
    bad = dict(one, trials=[dict(one["trials"][0], start={"medbox_a": "Z"})])
    assert any("格子" in e for e in trial.check_spec(bad))


# ---------- 一次试验 ----------

def test_no_disturbance_all_four_placed_in_order_labelled_before_each_verification(table, tmp_path):
    who = Person()
    rec = go(spec_with("D0"), who, tmp_path)
    sm = rec["summary"]
    assert sm["strict"] and sm["placed"] == 4 and all(sm["checks"].values()) and not sm["false_completions"] and rec["stopped"] is None
    main = [i for i in rec["items"] if i["stage"] == "main"]
    assert [(i["object"], i["phase"], i["verify"]) for i in main] == [(o, "succeeded", "pass") for o in ["medbox_a", "cup", "toner", "plush"]]
    # 每一件：先打标、再验证（标在验证之前问的），验证完请人拿走
    kinds = [k for k, _ in who.asked]
    assert kinds[:2] == ["setup", "start"] and kinds[2:10] == ["label", "clear_pad"] * 4 and kinds[-3:] == ["leftover", "interventions", "void"]
    assert [(x["object"], x["label"], x["verdict"]) for x in rec["labels"]] == [(o, "on_slot", "pass") for o in ["medbox_a", "cup", "toner", "plush"]]
    assert all(x["run_id"] for x in rec["labels"]) and all(i["pad_check"]["verdict"] == "clear" for i in main)
    # 最后复查：每件只找一次，找不到就结束（不重找）
    sweep = [i for i in rec["items"] if i["stage"] == "sweep"]
    assert [(i["phase"], i["reason"], i["attempts"]) for i in sweep] == [("aborted", "not_found", 1)] * 4
    assert all(skills(i["run_id"]) == ["view", "locate"] for i in sweep)
    assert rec["seconds"]["machine"] <= rec["seconds"]["total"] and rec["skill_calls"] == 4 * 5 + 4 * 2 and rec["leftover"] == []
    assert json.loads(open(rec["file"]).read())["summary"]["strict"] is True and rec["code"]["head"]


def test_object_moved_after_it_was_located_is_an_empty_grasp_then_a_fresh_look(table, tmp_path):
    who = Person()
    rec = go(spec_with("D2"), who, tmp_path)
    cup = next(i for i in rec["items"] if i["object"] == "cup" and i["stage"] == "main")
    assert cup["phase"] == "succeeded" and cup["attempts"] == 2
    assert skills(cup["run_id"]) == ["view", "locate", "pick", "view", "locate", "pick", "place", "view"]      # 按旧位置夹空 → 重新看 → 夹住
    assert rec["disturbance"]["applied"] is True and rec["summary"]["strict"]
    i = who.asked.index(("disturb", "cup"))
    assert who.asked[i - 1][0] == "clear_pad" and who.asked[i + 1] == ("label", "cup")                         # 干扰在定位之后、抓之前


def test_object_taken_before_verification_is_reported_as_not_placed(table, tmp_path):
    who = Person()
    rec = go(spec_with("D4"), who, tmp_path)
    toner = [i for i in rec["items"] if i["object"] == "toner"]
    assert [(i["stage"], i["phase"], i["reason"]) for i in toner] == [("main", "aborted", "not_found"), ("sweep", "aborted", "not_found")]
    assert [(x["label"], x["verdict"], x["reason"]) for x in rec["labels"] if x["object"] == "toner"] == [("not_on_pad", "fail", "object_missing")]
    rep = rec["summary"]["objects"]["toner"]
    assert rep == dict(expect="reported_not_placed", spec_expect="reported_not_placed", system="not_placed", placed_in=None, truth="not_placed",
                       last_label="not_on_pad", main_label="not_on_pad", stages=dict(main=dict(system="not_placed", label="not_on_pad")),
                       false_pass=[], false_fail=[], as_expected=True, report_correct=True)
    assert rec["summary"]["strict"] and rec["summary"]["placed"] == 3 and rec["summary"]["expected_placed"] == 3
    # 第二轮审查：D4 那件"应该报没放好"只在干扰真的做了的时候成立。它从头到尾没被夹起来（干扰没轮到做）、留在起点区：
    # 和别的物体一样要真的放好才算——原来这样的试验四件只动了三件也算严格成功
    never = dict(rec, disturbance=dict(rec["disturbance"], applied=None), leftover=["toner"], labels=[x for x in rec["labels"] if x["object"] != "toner"],
                 items=[dict(i, phase="failed", reason="empty_grasp", place_done=False) if i["object"] == "toner" else i for i in rec["items"]])
    sm = trial.summarize(never)
    assert sm["objects"]["toner"]["expect"] == "placed" and sm["objects"]["toner"]["spec_expect"] == "reported_not_placed"
    assert not sm["strict"] and sm["checks"]["outcomes"] is False and (sm["placed"], sm["expected_placed"]) == (3, 4)
    # 放下了但没落在垫子上，人说干扰做不了（垫子上没有东西可拿）：同样不算
    off = trial.summarize(dict(rec, disturbance=dict(rec["disturbance"], applied=False)))
    assert not off["strict"] and off["checks"]["outcomes"] is False and off["expected_placed"] == 4
    i = who.asked.index(("disturb", "toner"))
    assert who.asked[i + 1] == ("label", "toner")                                                              # 先拿走，再打标，然后才验证
    # 拿走以后机械臂在停放位：2026-12-12 起放置垫就在停放位拍，看得到垫子是空的（原来在起始姿势拍，这时看不了，记成看不清）
    assert toner[0]["place_done"] and toner[0]["pad_check"]["verdict"] == "clear"


def test_object_put_back_is_found_by_the_final_sweep_and_placed_again(table, tmp_path):
    who = Person()
    rec = go(spec_with("D3"), who, tmp_path)
    cup = [i for i in rec["items"] if i["object"] == "cup"]
    assert [(i["stage"], i["phase"]) for i in cup] == [("main", "succeeded"), ("sweep", "succeeded")]
    assert rec["summary"]["objects"]["cup"]["placed_in"] == "sweep" and rec["summary"]["strict"] and rec["leftover"] == []
    assert [x["stage"] for x in rec["labels"] if x["object"] == "cup"] == ["main", "sweep"]
    # 没有最后复查会怎样：系统说放好了，实际还在起点区 = 假完成
    lost = dict(rec, items=[i for i in rec["items"] if i["stage"] == "main"], labels=[x for x in rec["labels"] if x["stage"] == "main"], leftover=["cup"])
    sm = trial.summarize(lost)
    assert sm["false_completions"] == ["cup"] and not sm["strict"] and not sm["checks"]["reports"] and not sm["checks"]["outcomes"]


def test_a_sweep_placement_only_counts_for_the_object_that_was_put_back(table, tmp_path, monkeypatch):
    monkeypatch.setenv("RT_MOCK_SCENARIO", "four_cup_hidden")
    scen = config.lib_dir() / "scenes/desk_v1/mock"
    (scen / "four_cup_hidden.yaml").write_text((scen / "four.yaml").read_text().replace("cup: {", "cup: {hidden_while: toner, "))
    rec = go(spec_with("D0"), Person(), tmp_path)             # 杯子在瓶子搬走之前找不到：第一遍没做成，复查时才放上
    cup = [i for i in rec["items"] if i["object"] == "cup"]
    assert [(i["stage"], i["phase"], i["reason"]) for i in cup] == [("main", "aborted", "not_found"), ("sweep", "succeeded", None)]
    sm = rec["summary"]
    assert sm["placed"] == 4 and sm["checks"]["outcomes"] and sm["checks"]["reports"] and not sm["checks"]["first_pass"] and not sm["strict"]


def test_camera_reminds_once_when_the_pad_was_not_cleared(table, tmp_path):
    who = Person(forget_pad={2})
    rec = go(spec_with("D0"), who, tmp_path)
    cup = next(i for i in rec["items"] if i["object"] == "cup" and i["stage"] == "main")
    assert [c["verdict"] for c in cup["pad_check"]["checks"]] == ["occupied", "clear"] and ("clear_pad_again", "cup") in who.asked
    assert [k for k, _ in who.asked].count("clear_pad_again") == 1 and rec["summary"]["strict"]


def test_disturbance_that_could_not_be_done_is_recorded_as_not_applied(table, tmp_path):
    rec = go(spec_with("D3"), Person(cannot=True), tmp_path)
    assert rec["disturbance"]["applied"] is False and rec["disturbance"]["note"] and rec["summary"]["disturbance"] == dict(type="D3", applied=False)
    assert rec["summary"]["strict"]                           # 没放回来，四件照常放好


def test_budget_stops_before_the_next_item_and_the_trial_is_not_a_success(table, tmp_path):
    rec = go(spec_with("D0", **{}) | {"budget": {"machine_s": 600, "skill_calls": 8}}, Person(), tmp_path)
    assert rec["stopped"] == "budget_exhausted" and rec["sweep"] is None
    assert [i["object"] for i in rec["items"]] == ["medbox_a", "cup"]                                          # 两件做完已经 10 次调用，第三件之前停下
    sm = rec["summary"]
    assert not sm["strict"] and not sm["checks"]["not_stopped"] and sm["placed"] == 2 and not sm["false_completions"]
    rec = go(spec_with("D0") | {"budget": {"machine_s": 0, "skill_calls": 80}}, Person(), tmp_path)
    assert rec["stopped"] == "budget_exhausted" and rec["items"] == []


def test_not_confirmed_means_nothing_runs(table, tmp_path):
    rec = go(spec_with("D0"), Person(start=""), tmp_path)
    assert rec["stopped"] == "not_confirmed" and rec["summary"] == dict(started=False, stopped="not_confirmed", strict=False, void=False)
    assert not list(config.runs_dir().glob("r_*"))


def test_human_says_off_target_or_intervened_or_void(table, tmp_path, monkeypatch):
    rec = go(spec_with("D0"), Person(label="2"), tmp_path)    # 人看着都偏了，验证器说都对：系统说放好了、实际没放好
    sm = rec["summary"]
    assert sm["placed"] == 0 and sm["false_completions"] == sorted(OBJECTS) and not sm["strict"]
    assert {(x["label"], x["verdict"]) for x in sm["verify_vs_label"]} == {("on_pad_off", "pass")}
    monkeypatch.setenv("RT_MOCK_SHARED", "t2")                                             # 另一张桌子：上一次的四件已经被拿走了
    ok = go(spec_with("D0"), Person(), tmp_path)
    assert ok["summary"]["strict"] and trial.summarize(dict(ok, interventions="扶了一下瓶子"))["strict"] is False
    assert trial.summarize(dict(ok, void="串口掉线")) | {} == dict(trial.summarize(ok), strict=False, void=True)
    assert trial.summarize(dict(ok, order_planned=["cup", "medbox_a", "toner", "plush"]))["checks"]["order"] is False
    slow = trial.summarize(dict(ok, seconds=dict(ok["seconds"], machine=600.5)))          # 最后一件做着做着超了时间：不算严格成功
    assert slow["checks"]["in_time"] is False and not slow["strict"] and trial.summarize(ok)["checks"]["in_time"] is True


def test_queue_itself_is_unchanged_by_the_hooks(rt, monkeypatch, table):
    out = rt("queue", "药盒", "杯子", "--yes", "--verify")       # 不给钩子：和原来一样
    assert out["counts"] == {"succeeded": 2}
    seen = []
    out = queue.run(["爽肤水"], "mock", lambda log: cli._ctx(log, allow_motion=True), True, lambda q: True,
                    on_step=lambda it, o: seen.append((it["object"], o.get("event"), o.get("next"))), may_start=lambda it: None,
                    after_item=lambda it, res: seen.append(("after", res["phase"])))
    assert seen[-2:] == [("toner", "goal_verified", None), ("after", "succeeded")] and ("toner", "step_ok", "verify") in seen
    out = queue.run(["挂件"], "mock", lambda log: cli._ctx(log, allow_motion=True), True, lambda q: True, may_start=lambda it: "why_not")
    assert out["stopped"] == "why_not" and out["items"] == [dict(name="挂件", object="plush", recipe="plush_to_pad", pos=1, phase="not_run")]


# ---------- 命令行 ----------

def test_cli_make_card_status_run_on_mock(rt, monkeypatch, sandbox, capsys):
    f = sandbox / "spec.json"
    made = rt("trial", "make", "--id", "cli", "--seed", "3", "--objects", *OBJECTS, "--cells", "A", "B", "C", "D", "--types", "D0", "--per-type", "2",
              "--pose-object", "toner", "--out", str(f))
    assert made["trials"] == [["t01", "D0"], ["t02", "D0"]]
    with pytest.raises(SystemExit, match="已经有了"):
        cli.main(["trial", "make", "--id", "cli", "--seed", "4", "--objects", *OBJECTS, "--cells", "A", "B", "C", "D", "--pose-object", "toner", "--out", str(f)])
    assert rt("trial", "card", "--spec", str(f), "--trial", "t02")["trials"] == ["t02"]
    assert rt("trial", "status", "--spec", str(f), "--backend", "mock")["done"] == 0
    spec = json.loads(f.read_text())
    f.write_text(json.dumps(dict(spec, mock_scenario="four")))
    # 管道里给答案（模拟后端才行）：摆好、开始，每件 打标 1 / 拿走 / 相机说还有 → 再回车，最后三问
    monkeypatch.setattr("sys.stdin", io.StringIO("\ny\n" + "1\n\n\n" * 4 + "0\nn\nn\n"))
    out = rt("trial", "run", "--spec", str(f), "--trial", "t01")
    assert out["summary"]["strict"] and out["summary"]["placed"] == 4 and out["stopped"] is None
    st = rt("trial", "status", "--spec", str(f), "--backend", "mock")
    assert st["done"] == 1 and st["trials"][0]["last"]["strict"] is True and st["trials"][1]["records"] == 0
    assert st["trials"][0]["counted"]["strict"] is True and st["trials"][0]["other_backends"] == 0
    real = rt("trial", "status", "--spec", str(f))                                  # 默认看真机的：模拟后端上跑过的不算"跑过了"
    assert real["backend"] == "p2" and real["done"] == 0 and real["trials"][0]["records"] == 0 and real["trials"][0]["other_backends"] == 1
    with pytest.raises(SystemExit, match="没有试验"):
        cli.main(["trial", "run", "--spec", str(f), "--trial", "t09"])


def test_real_backend_needs_motion_flag_terminal_and_clean_code(monkeypatch, sandbox, table, tmp_path):
    f = sandbox / "spec.json"
    f.write_text(json.dumps(spec_with("D0")))
    monkeypatch.setenv("RT_BACKEND", "p2")
    with pytest.raises(SystemExit, match="--allow-motion"):
        cli.main(["trial", "run", "--spec", str(f), "--trial", "t01"])
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    with pytest.raises(SystemExit, match="终端"):
        cli.main(["trial", "run", "--spec", str(f), "--trial", "t01", "--allow-motion"])
    # 真机：代码或库有没提交的改动、或者读不到 git，都不跑（在任何提示之前）
    who = Person()
    for state in (dict(head="abc", dirty=["src/nexarm_rt/queue.py"]), dict(head=None, dirty=None), dict(head="abc", dirty=None)):
        monkeypatch.setattr(trial, "git_state", lambda state=state: state)
        with pytest.raises(SystemExit, match="干净的提交"):
            trial.run_trial(spec_with("D0"), "t01", "p2", None, trial.Human(reader=who), None)
    assert who.asked == [] and not list(config.runs_dir().glob("r_*"))


@has_p2
def test_one_object_trial_through_the_fake_hardware(monkeypatch, sandbox, testbox, tmp_path):  # noqa: F811
    monkeypatch.setenv("RT_P2_FAKE_GRIP_STOP", "1800")
    spec = trial.make_spec("fake", 1, ["testbox"], ["A"], ["D0"], task="T0")
    said = []

    def person(kind, text, info):
        said.append(kind)
        return {"start": "y", "label": "3", "leftover": "0", "interventions": "n", "void": "n"}.get(kind, "")       # 假相机一直是同一张起点区照片：垫子上看不到它

    be = get_backend("p2fake", tmp_path / "be", library.scene("desk_v1"))
    lib_before = tree_hash(config.lib_dir())
    rec = trial.run_trial(spec, "t01", "p2fake", lambda log: cli._ctx(log, allow_motion=True), trial.Human(reader=person, say=be.say), be, allow_dirty=True)
    assert tree_hash(config.lib_dir()) == lib_before          # 跑试验不往库里写东西：真机上跑完一次，下一次不会因为"库有改动"被拒
    box = rec["items"][0]
    assert box["place_done"] and (box["phase"], box["attempts"]) == ("aborted", 2)
    assert [(x["label"], x["verdict"], x["attempt"]) for x in rec["labels"] if x["stage"] == "main"] == [("not_on_pad", "fail", 1), ("not_on_pad", "fail", 2)]
    assert "clear_pad" in said and box["pad_check"]["verdict"] in ("clear", "occupied", "uncertain")
    assert rec["summary"]["objects"]["testbox"]["report_correct"] and not rec["summary"]["strict"]
    words = [json.loads(line)["words"][0] for line in (tmp_path / "be/p2/commands.jsonl").read_text().splitlines()]
    assert "rtsay" in words                                                                                # 提示是念出来的


# ---------- 被打断的试验 ----------

class Stops(Person):
    """到某一种提示第 n 次出现时出事（Ctrl-C 或者别的错）。"""

    def __init__(self, kind, nth, exc):
        super().__init__()
        self.kind, self.nth, self.exc, self.seen = kind, nth, exc, 0

    def __call__(self, kind, text, info):
        if kind == self.kind:
            self.seen += 1
            if self.seen == self.nth:
                raise self.exc
        return super().__call__(kind, text, info)


def test_a_trial_cut_short_still_leaves_a_record_that_counts_as_a_failure(table, tmp_path):
    spec = spec_with("D0")
    rec = go(spec, Stops("clear_pad", 2, KeyboardInterrupt()), tmp_path)        # 第二件放好以后、请人拿走的时候按了 Ctrl-C
    assert (rec["stopped"], rec["closed"]) == ("interrupted", False) and "KeyboardInterrupt" in rec["error"]
    sm = json.loads(open(rec["file"]).read())["summary"]
    assert sm["started"] and not sm["strict"] and not sm["void"] and sm["stopped"] == "interrupted" and sm["checks"]["not_stopped"] is False
    assert [i["object"] for i in rec["items"]] == ["medbox_a", "cup"] and len(rec["labels"]) == 2      # 做到哪记到哪
    with pytest.raises(SystemExit, match="原因"):
        trial.mark_void(spec, "t01", " ")
    out = trial.mark_void(spec, "t01", "相机掉线")
    after = json.loads(open(out["file"]).read())
    assert after["void"] == "相机掉线" and after["void_marked"]["after_the_fact"] and after["summary"]["void"] and not after["summary"]["strict"]


def test_a_crash_is_recorded_and_still_raised_and_a_finished_trial_cannot_be_voided_later(table, tmp_path, monkeypatch):
    spec = spec_with("D0")
    with pytest.raises(RuntimeError, match="boom"):
        go(spec, Stops("label", 3, RuntimeError("boom")), tmp_path)
    rec = json.loads((trial.record_dir("unit") / trial.done_trials(spec)["t01"][-1]).read_text())
    assert (rec["stopped"], rec["closed"]) == ("crashed", False) and "boom" in rec["error"] and rec["summary"]["strict"] is False
    monkeypatch.setenv("RT_MOCK_SHARED", "again")
    done = go(spec, Person(), tmp_path)
    assert done["closed"] is True and done["summary"]["strict"]
    # 被打断的那条后面已经有了重跑的记录：要标的还是被打断的那条（审查指出原来只看最后一条，这时就标不了了）
    marked = trial.mark_void(spec, "t01", "相机掉线")
    assert marked["stopped"] == "crashed" and trial.done_trials(spec)["t01"][0] in marked["file"]
    with pytest.raises(SystemExit, match="事后不改"):
        trial.mark_void(spec, "t01", "想重跑")                             # 剩下的那条是正常结束的：不改
    assert json.loads((trial.record_dir("unit") / trial.done_trials(spec)["t01"][-1]).read_text())["void"] == ""


def test_a_slip_of_the_keyboard_at_the_closing_questions_does_not_void_or_fail_a_trial(table, tmp_path, monkeypatch):
    class Natural(Person):
        """顺口的否定：这些不是 y 也不是 n，一律再问，不当成原因（两轮审查都指出过："不要""没有。""没有插手"原来会把试验作废或算成插手）。"""
        words = {"void": ["不要", "不用作废", "没有。", "N"], "interventions": ["没有插手", "nope", "", "n"]}       # 直接回车也不算（第三轮审查）

        def __call__(self, kind, text, info):
            if kind in self.words:
                self.asked.append((kind, None))
                return self.words[kind].pop(0)
            return super().__call__(kind, text, info)

    who = Natural()
    done = go(spec_with("D0"), who, tmp_path)
    assert done["void"] == "" and done["interventions"] == "" and done["summary"]["strict"] and not done["summary"]["void"]
    assert who.words == {"void": [], "interventions": []} and [k for k, _ in who.asked].count("void") == 4

    class Yes(Person):
        """先答 y，再写一句是什么（空的再问），最后把记下的那句念一遍、确认。写的是"没有"、或者确认时答 n = 其实没有。"""

        def __init__(self, why, confirm="y", **kw):
            super().__init__(**kw)
            self.why, self.confirm = list(why), confirm

        def __call__(self, kind, text, info):
            if kind == "void":
                return "y"
            if kind == "void_why":
                return self.why.pop(0)
            if kind == "void_confirm":
                self.asked.append((kind, text))
                return self.confirm
            return super().__call__(kind, text, info)

    # 第三轮审查：手滑答了 y 以后写"不是""没有插手"，原来就被当成原因记下来了。现在记之前念一遍、要确认
    for n, (why, confirm, want) in enumerate(((["串口掉线"], "y", "串口掉线"), (["", "", "串口掉线"], "y", "串口掉线"), (["没有"], "y", ""), (["不是"], "n", ""))):
        monkeypatch.setenv("RT_MOCK_SHARED", f"again{n}")
        who = Yes(why, confirm)
        done = go(spec_with("D0"), who, tmp_path)
        assert done["void"] == want and done["summary"]["void"] is bool(want) and who.why == [], (why, done["void"])
        assert [t for k, t in who.asked if k == "void_confirm"] == ([] if why == ["没有"] else [f"  记成：「{why[-1]}」。对的话输入 y；其实没有输入 n"])


def test_a_trial_killed_outright_still_leaves_a_record(table, tmp_path, monkeypatch):
    """进程被直接杀掉（关终端、掉电）：没有异常可接。开始时留的那条底还在，算一次没成的试验。"""
    spec = spec_with("D0")

    class Dies(Person):
        def __call__(self, kind, text, info):
            if kind == "label":
                raise SystemExit("killed")                                     # 测试里用 SystemExit 顶替；下面再把它盖掉的那次写入拦掉
            return super().__call__(kind, text, info)

    real = trial.Path.write_text
    writes = []

    def once(self, *a, **k):
        if self.name.startswith("t01_") and self.name.endswith(".json.tmp"):     # 记录先写到旁边的临时文件再换名
            writes.append(self.name)
            if len(writes) > 1:
                raise OSError("process is gone")                               # 第一次是开始时留的底；之后的都当进程已经没了
        return real(self, *a, **k)

    monkeypatch.setattr(trial.Path, "write_text", once)
    with pytest.raises(BaseException):
        go(spec, Dies(), tmp_path)
    monkeypatch.setattr(trial.Path, "write_text", real)
    rec = json.loads((trial.record_dir("unit") / trial.done_trials(spec)["t01"][0]).read_text())
    assert rec["started_run"] and rec["stopped"] == "incomplete" and rec["closed"] is False and rec["summary"]["strict"] is False
    # 那条底里记着跑它的进程。进程还在（这里就是测试进程自己）：它结束时会把记录重写、标的作废就没了，所以这时不让标（第二轮审查）
    assert rec["proc"]["pid"] == os.getpid() and trial._proc_alive(rec["proc"]) and not trial._proc_alive(dict(rec["proc"], start="0"))
    with pytest.raises(SystemExit, match="还在跑"):
        trial.mark_void(spec, "t01", "掉电")
    monkeypatch.setattr(trial, "_proc_alive", lambda proc: False)                  # 进程没了（掉电、被杀）
    assert trial.mark_void(spec, "t01", "掉电")["stopped"] == "incomplete"          # 设备故障的照样能事后标作废
    with pytest.raises(SystemExit, match="已经标过作废了（原因：掉电）"):
        trial.mark_void(spec, "t01", "再标一次")


def test_cli_void_marks_only_an_interrupted_record(rt, monkeypatch, sandbox):
    f = sandbox / "spec.json"
    f.write_text(json.dumps(dict(spec_with("D0"), mock_scenario="four")))
    with pytest.raises(SystemExit, match="还没有记录"):
        cli.main(["trial", "void", "--spec", str(f), "--trial", "t01", "--why", "x"])
    monkeypatch.setattr("sys.stdin", io.StringIO("\ny\n" + "1\n\n\n" * 4 + "0\nn\nn\n"))
    rt("trial", "run", "--spec", str(f), "--trial", "t01")
    with pytest.raises(SystemExit, match="还没有记录（后端 p2）"):                    # 默认只看真机的记录：模拟后端上排练的那条不归它管
        cli.main(["trial", "void", "--spec", str(f), "--trial", "t01", "--why", "x"])
    with pytest.raises(SystemExit, match="事后不改"):
        cli.main(["trial", "void", "--spec", str(f), "--trial", "t01", "--why", "x", "--backend", "mock"])


def test_piped_answers_running_out_stops_the_run_instead_of_asking_forever(rt, monkeypatch, sandbox):
    f = sandbox / "spec.json"
    f.write_text(json.dumps(dict(spec_with("D0"), mock_scenario="four")))
    monkeypatch.setattr("sys.stdin", io.StringIO("\ny\n"))                          # 摆好、开始，然后就没有了：打标那一问读到文件尾
    with pytest.raises(SystemExit, match="答案用完了（问到：label）"):
        cli.main(["trial", "run", "--spec", str(f), "--trial", "t01"])


def test_cli_look_only_looks(rt, sandbox):
    f = sandbox / "spec.json"
    f.write_text(json.dumps(dict(spec_with("D0"), mock_scenario="four")))
    out = rt("trial", "look", "--spec", str(f), "--trial", "t01")          # 模拟的机械臂一开始不在停放位：看不了，也不替人去动
    assert out["ok"] is False and out["error"] == "view_blocked" and "不动机械臂" in out["hint"]


# ---------- 第三轮审查（2026-12-10）----------

def test_put_back_object_must_have_been_placed_right_the_first_time(table, tmp_path):
    """D3 那件在复查里重放好，盖不掉它第一遍出过的事：第一遍验证通过、人标的是偏了（虚报完成），放回去、复查里放好——原来算严格成功、虚报 0 次。"""
    rec = go(spec_with("D3"), Person(), tmp_path)
    assert rec["summary"]["strict"] and rec["summary"]["objects"]["cup"]["stages"] == dict(main=dict(system="placed", label="on_slot"),
                                                                                         sweep=dict(system="placed", label="on_slot"))
    for label in ("on_pad_off", "not_on_pad"):
        off = dict(rec, labels=[dict(x, label=label) if x["object"] == "cup" and x["stage"] == "main" else x for x in rec["labels"]])
        sm = trial.summarize(off)
        assert not sm["strict"] and sm["false_completions"] == ["cup"] and sm["objects"]["cup"]["false_pass"] == ["main"], label
        assert sm["checks"]["first_pass"] is False and sm["checks"]["reports"] is False and sm["checks"]["outcomes"] is True
    # 第一遍放对了、验证器没认（标的是位置对，判的是不过）：算在"说法对不对"里，不再同时算成"第一遍没放好"
    vff = dict(rec, items=[dict(i, phase="aborted", reason="verify_failed", verify="fail") if i["object"] == "medbox_a" and i["stage"] == "main" else i
                           for i in rec["items"]])
    sm = trial.summarize(vff)
    assert sm["objects"]["medbox_a"]["false_fail"] == ["main"] and not sm["false_completions"]
    assert sm["checks"]["first_pass"] is True and sm["checks"]["reports"] is False and not sm["strict"]


def test_put_back_is_not_asked_for_when_the_object_never_reached_the_pad(table, tmp_path, monkeypatch):
    """D3 那件第一遍没放到垫子上（这里：前面的东西搬走之前找不到它）：没有东西可放回，不问，记成没做成。原来照问，人顺手答"做完"，
    复查里放好就算成了"干扰下恢复"。"""
    monkeypatch.setenv("RT_MOCK_SCENARIO", "four_cup_hidden3")
    scen = config.lib_dir() / "scenes/desk_v1/mock"
    (scen / "four_cup_hidden3.yaml").write_text((scen / "four.yaml").read_text().replace("cup: {", "cup: {hidden_while: toner, "))
    who = Person()
    rec = go(spec_with("D3"), who, tmp_path)
    assert ("disturb", "cup") not in who.asked and rec["disturbance"]["applied"] is False and "没有东西可放回" in rec["disturbance"]["note"]
    assert rec["summary"]["objects"]["cup"]["placed_in"] == "sweep" and not rec["summary"]["checks"]["first_pass"] and not rec["summary"]["strict"]


def test_a_bare_enter_answers_nothing_that_decides_the_record(table, tmp_path):
    """直接回车不算回答：干扰做没做、起点区还剩什么、有没有插手、要不要作废，都要敲字。问题打出来之前敲的键会被丢掉，
    人先敲了 n 再按回车，程序读到的是空行——空行原来等于"做完了""一件不剩""没有"。"""
    class Reflex(Person):
        def __init__(self):
            super().__init__()
            self.first = set()

        def __call__(self, kind, text, info):
            if kind in ("disturb", "leftover", "interventions", "void") and kind not in self.first:
                self.first.add(kind)
                self.asked.append((kind, "enter"))
                return ""
            return super().__call__(kind, text, info)

    who = Reflex()
    rec = go(spec_with("D4"), who, tmp_path)
    assert who.first == {"disturb", "leftover", "interventions", "void"}
    assert all([k for k, _ in who.asked].count(kind) == 2 for kind in who.first)             # 每一问都因为那个空行又问了一遍
    assert rec["disturbance"]["applied"] is True and rec["leftover"] == [] and rec["summary"]["strict"]
    assert [p["answer"] for p in rec["human"] if p["kind"] == "disturb"] == ["d"] and [p["answer"] for p in rec["human"] if p["kind"] == "leftover"] == ["", "0"]      # 空行留在记录里，但不算回答


def test_ctrl_c_inside_an_item_is_an_interrupted_trial_not_a_finished_one(table, tmp_path):
    """某一件做到一半按 Ctrl-C（这里：打标那一问，在这一件里面）：记成被打断、不问结尾那几问，事后能标作废（预先登记第 5 节）。
    原来照问、记成正常结束，作废那一问答了没有就再也改不了。"""
    spec = spec_with("D0")
    who = Stops("label", 2, KeyboardInterrupt())
    rec = go(spec, who, tmp_path)
    assert (rec["stopped"], rec["closed"]) == ("interrupted", False) and "leftover" not in [k for k, _ in who.asked] and "void" not in rec
    assert [(i["object"], i["phase"]) for i in rec["items"]] == [("medbox_a", "succeeded"), ("cup", "interrupted")] and rec["items"][1]["partial"]
    assert not rec["summary"]["strict"] and rec["summary"]["objects"]["cup"]["system"] == "not_placed"
    assert trial.mark_void(spec, "t01", "控制板掉电")["stopped"] == "interrupted"


def test_records_are_replaced_whole_and_a_broken_one_is_reported_not_dropped(table, tmp_path, rt, sandbox):
    f = sandbox / "spec.json"
    spec = dict(spec_with("D0"), mock_scenario="four")
    f.write_text(json.dumps(spec))
    rec = go(spec, Person(), tmp_path)
    d = trial.record_dir("unit")
    assert not list(d.glob("*.tmp")) and json.loads(open(rec["file"]).read())["closed"] is True
    (d / "t01_20990101_000000.json").write_text('{"record_version": 1, "tri')         # 半截的记录（老代码原地覆盖时掉电会留下这种）
    assert trial.unreadable_records(spec) == ["t01_20990101_000000.json"]
    out = rt("trial", "status", "--spec", str(f), "--backend", "mock")
    assert out["unreadable"] == ["t01_20990101_000000.json"] and out["trials"][0]["unreadable"] == ["t01_20990101_000000.json"]
    assert out["trials"][0]["records"] == 1 and out["trials"][0]["other_backends"] == 0 and out["done"] == 1
    # 种子不一样的记录：汇总不算，进度也不算（原来进度照算）
    other = json.loads(open(rec["file"]).read())
    (d / "t01_20990102_000000.json").write_text(json.dumps(dict(other, spec_seed=999)))
    out = rt("trial", "status", "--spec", str(f), "--backend", "mock")
    assert out["trials"][0]["records"] == 1 and out["trials"][0]["other_spec"] == 1


def test_process_names_cut_in_the_middle_of_a_character_do_not_break_the_process_scan(tmp_path):
    """内核把进程名截到 15 字节：中英文混着的文件名会被截出半个字。按 UTF-8 读 /proc/<pid>/stat 会抛异常——
    机器上有一个这样的进程，A 组每次试验都记成出错，到点时脚本也停不下来（第三轮审查复现过）。"""
    import shutil
    import subprocess

    from nexarm_rt import procs

    exe = tmp_path / "a机械臂控制x"
    shutil.copy("/bin/sleep", exe)
    p = subprocess.Popen([str(exe), "30"], start_new_session=True)
    try:
        raw = open(f"/proc/{p.pid}/stat", "rb").read()
        with pytest.raises(UnicodeDecodeError):
            raw.decode()                                                         # 这个进程的名字确实是坏的 UTF-8
        st = procs.stat(p.pid)
        assert st is not None and st[3] == str(p.pid) and procs.in_session(p.pid) == [p.pid] and trial._session_pids(p.pid) == [p.pid]
        assert procs.alive(procs.ident(p.pid)) and p.pid in procs.children(os.getpid())
    finally:
        p.kill()
        p.wait()
    assert not procs.alive(dict(pid=p.pid, start="1")) and procs.stat(p.pid) is None


def test_the_wait_before_a_question_is_human_time_and_ctrl_d_is_not_an_answer(monkeypatch):
    h = trial.Human()
    monkeypatch.setattr(h, "SETTLE_S", 0.2)
    monkeypatch.setattr(h, "reader", lambda kind, text, info: "1")
    h.ask("label", "?", choices=("1",))
    assert h.log[0]["seconds"] >= 0.2                                            # 问之前等的那一下算等人的时间，不算机器时间
    got = iter([EOFError(), "y"])

    def fake_input(_prompt):
        x = next(got)
        if isinstance(x, Exception):
            raise x
        return x

    monkeypatch.setattr("sys.stdin", type("T", (), {"isatty": lambda self: True})())
    monkeypatch.setattr("builtins.input", fake_input)
    assert trial.Human._stdin("start", "?", {}) == "y"                           # Ctrl-D 再问一次，不把试验记成出错


# ---------- 第四轮审查（2026-12-10）----------

def test_an_object_found_again_in_the_sweep_and_then_lost_was_touched_in_the_sweep(table, tmp_path):
    """最后复查里"没找到"只在第一眼就没找到时才等于"它已经不在起点区"。复查里先找到、去抓、又找不到的（试了不止一次）是在复查里动过它：
    按没放成算（系统对这一件的说法变成没放好）。原来当成"已经搬走"、照样算严格成功。"""
    rec = go(spec_with("D0"), Person(), tmp_path)
    assert rec["summary"]["strict"]
    cup = next(i for i in rec["items"] if i["object"] == "cup" and i["stage"] == "main")
    gone = dict(cup, stage="sweep", phase="aborted", reason="not_found", attempts=1, place_done=None, run_id=None)
    rest = [i for i in rec["items"] if not (i["object"] == "cup" and i["stage"] == "sweep")]
    assert trial.summarize(dict(rec, items=[*rest, gone]))["strict"]
    sm = trial.summarize(dict(rec, items=[*rest, dict(gone, attempts=2)]))
    assert sm["objects"]["cup"]["system"] == "not_placed" and not sm["checks"]["reports"] and not sm["strict"]


def test_ctrl_c_while_a_skill_is_moving_is_an_interrupted_trial_too(table, tmp_path, monkeypatch):
    """上一轮只管了提问时按的 Ctrl-C；机械臂正在走的时候按（最常见的那种）原来被记成"要人处理"、照问结尾几问、事后不能作废。"""
    from nexarm_rt.backends.mock import MockBackend

    real, n = MockBackend.pick, []

    def pick(self, obs_row):
        n.append(1)
        if len(n) == 2:
            raise KeyboardInterrupt
        return real(self, obs_row)

    monkeypatch.setattr(MockBackend, "pick", pick)
    spec = spec_with("D0")
    who = Person()
    rec = go(spec, who, tmp_path)
    assert (rec["stopped"], rec["closed"]) == ("interrupted", False) and "leftover" not in [k for k, _ in who.asked] and "void" not in rec
    assert not rec["summary"]["strict"] and trial.mark_void(spec, "t01", "控制板掉电")["stopped"] == "interrupted"


def test_the_pad_check_between_objects_is_not_machine_time_and_leftover_temp_files_are_listed(table, tmp_path):
    spec = spec_with("D0")
    rec = go(spec, Person(), tmp_path)
    checks = [p for p in rec["human"] if p["kind"] == "pad_check"]
    assert len(checks) == 4 and all(p["overhead"] and p["answer"] is None for p in checks)       # 每件放完看一眼垫子：A 组没有这一步
    d = trial.record_dir("unit")
    (d / "t02_20990101_000000.json.tmp").write_text("{")                                          # 换名之前断电留下的
    assert "t02_20990101_000000.json.tmp" in trial.unreadable_records(spec)


def test_inverted_cup_on_pad_is_not_a_completion(table, tmp_path):
    """回归 t03。杯子在正确位置但倒扣，人打 2，系统应拒绝，不能给严格成功。"""
    class InvertedCup(Person):
        def __call__(self, kind, text, info):
            if kind == "label" and info["object"] == "cup":
                w = self.world()
                assert w["objects"]["cup"]["region"] == "pad"
                w["objects"]["cup"]["pose"] = "inverted"
                self.save(w)
                return "2"
            return super().__call__(kind, text, info)

    rec = go(spec_with("D0"), InvertedCup(), tmp_path)
    [cup] = [x for x in rec["labels"] if x["object"] == "cup"]
    assert (cup["label"], cup["verdict"], cup["reason"]) == ("on_pad_off", "fail", "placement_pose_off")
    assert not rec["summary"]["strict"] and not rec["summary"]["false_completions"]
    assert trial.object_reports(rec)["cup"]["system"] == "not_placed"


# ---------- 条件：规划器、恢复方式进规格和记录 ----------

def test_spec_carries_planner_and_recovery_and_no_knob_that_does_nothing(rt, sandbox):
    made = trial.make_spec("s", 1, OBJECTS, list("ABCD"), ["D0", "D2"], pose_object="toner", planner="deepseek", recovery="model")
    assert (made["spec_version"], made["planner"], made["recovery"]) == (2, "deepseek", "model") and trial.check_spec(made) == []
    assert not set(trial.LEGACY_KNOBS) & set(made)                                   # 没人读的四个字段不再写
    base = trial.make_spec("s", 1, OBJECTS, list("ABCD"), ["D0", "D2"], pose_object="toner")
    assert trial.spec_arm(base) == ("keyword", "policy") and base["trials"] == made["trials"]       # 换规划器不动试验卡：两组摆法一样
    for kw, word in ((dict(planner="gpt"), "没有规划器"), (dict(recovery="llm"), "recovery"), (dict(recovery="model"), "模型规划器")):
        with pytest.raises(ValueError, match=word):
            trial.make_spec("s", 1, OBJECTS, list("ABCD"), ["D0"], **kw)
        assert any(word in e for e in trial.check_spec(dict(base, **kw)))            # 手改的规格文件一样拦
    with pytest.raises(ValueError, match="外部运行器"):
        trial.make_spec("s", 1, ["medbox_a"], list("ABCD"), ["D0"], runner=dict(kind="external", command=["./x"], cwd=".", timeout_s=60), planner="claude")
    ext = trial.make_spec("s", 1, ["medbox_a"], list("ABCD"), ["D0"], runner=dict(kind="external", command=["./x"], cwd=".", timeout_s=60))
    assert "planner" not in ext and "recovery" not in ext and any("planner" in e for e in trial.check_spec(dict(ext, planner="keyword")))
    # 第 1 版规格照旧能读、照旧是 keyword + 固定规矩；第 3 版不认
    old = spec_with("D0")
    assert old["spec_version"] == 1 and trial.check_spec(old) == [] and trial.spec_arm(old) == ("keyword", "policy")
    assert any("spec_version" in e for e in trial.check_spec(dict(old, spec_version=3)))
    # 命令行
    f = sandbox / "spec.json"
    out = rt("trial", "make", "--id", "cli", "--seed", "3", "--objects", *OBJECTS, "--cells", "A", "B", "C", "D", "--types", "D0", "--per-type", "1",
             "--planner", "deepseek", "--recovery", "model", "--out", str(f))
    assert (out["planner"], out["recovery"]) == ("deepseek", "model") and json.loads(f.read_text())["recovery"] == "model"
    with pytest.raises(SystemExit, match="模型规划器"):
        cli.main(["trial", "make", "--id", "cli", "--seed", "3", "--objects", *OBJECTS, "--cells", "A", "B", "C", "D", "--recovery", "model", "--out", str(sandbox / "x.json")])


def test_a_spec_field_the_code_does_not_honour_stops_the_run(table, tmp_path):
    who = Person()
    spec = dict(spec_with("D0"), verify=False)                                       # 规格说不验证，试验里验证是固定开着的
    assert trial.check_spec(spec) == [] and trial.knob_problems(spec)                # 读得出来（旧数据的汇总不受影响），但不能跑
    with pytest.raises(SystemExit, match="没有接上"):
        go(spec, who, tmp_path)
    assert who.asked == [] and not trial.record_dir("unit").exists()
    assert trial.knob_problems(dict(spec_with("D0"), attempts_per_item=queue.MAX_ATTEMPTS, sweep_rounds=1)) == []


def test_record_says_what_was_actually_used_and_the_condition_id_only_follows_the_arm(table, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_SPEED_K", "0.5")
    rec = go(spec_with("D0"), Person(), tmp_path)
    c = rec["conditions"]
    assert c == dict(planner=dict(name="keyword", model=tasklayer.KEYWORD_VERSION), recovery="policy", verify=True, keep_order=True,
                     attempts_per_item=queue.MAX_ATTEMPTS, sweep_rounds=1, verifier_version=trial.verify.VERSION, locator_version=trial.register.VERSION,
                     speed_k=0.5, libraries_hash=tree_hash(config.lib_dir()), catalog_hash=rec["conditions"]["catalog_hash"],
                     machine_hash=c["machine_hash"], seed=0)
    assert len(c["machine_hash"]) == 12 and c["catalog_hash"] == tasklayer.catalog_hash(tasklayer.catalog())
    cid = rec["condition_id"]
    assert cid == trial.condition_id(c) == trial.record_condition_id(rec) == trial.condition_id(trial.planned_conditions(spec_with("D0"))) and len(cid) == 10
    assert json.loads(open(rec["file"]).read())["condition_id"] == cid and rec["record_version"] == 2
    # 出处不拆组：速度、库、machine.yaml、清单、种子变了还是同一组
    assert trial.condition_id(dict(c, speed_k=1.0, libraries_hash="x", machine_hash="y", catalog_hash="z", seed=9)) == cid
    # 实验的一组里的每一项变了都是另一组
    others = [dict(c, recovery="model"), dict(c, planner=dict(c["planner"], model="keyword-v2")), dict(c, verify=False), dict(c, keep_order=False),
              dict(c, attempts_per_item=3), dict(c, sweep_rounds=2), dict(c, verifier_version=99), dict(c, locator_version=99)]
    assert len({trial.condition_id(x) for x in others} | {cid}) == len(others) + 1
    assert trial.condition_id(dict(c, memory="v1")) == cid                           # 不在 ARM_KEYS 里的键不算；以后加开关要同时加进去
    # 模型规划器：建它时从环境变量读到的模型、思考开关都进记录和记号；SDK 版本只是出处
    monkeypatch.setenv("RT_DEEPSEEK_MODEL", "deepseek-pro")
    monkeypatch.setenv("RT_DEEPSEEK_THINKING", "off")
    ds = tasklayer.DeepSeekPlanner(client=object())
    d = trial.conditions(spec_with("D0"), ds, "model")
    assert (d["planner"]["name"], d["planner"]["model"], d["planner"]["thinking"], d["recovery"]) == ("deepseek", "deepseek-pro", "off", "model")
    assert d["planner"]["prompt_template"] == tasklayer.prompt_template_sha() and d["planner"]["sdk"] is None
    ds.sdk = "openai 9.9.9"
    assert trial.conditions(spec_with("D0"), ds, "model")["planner"]["sdk"] == "openai 9.9.9"
    assert trial.condition_id(trial.conditions(spec_with("D0"), ds, "model")) == trial.condition_id(d)
    monkeypatch.setenv("RT_DEEPSEEK_THINKING", "on")
    assert trial.condition_id(trial.conditions(spec_with("D0"), tasklayer.DeepSeekPlanner(client=object()), "model")) != trial.condition_id(d)
    cl = trial.conditions(spec_with("D0"), tasklayer.ClaudePlanner(model="claude-x", effort="low", client=object()), "policy")
    assert cl["planner"] == dict(name="claude", model="claude-x", effort="low", max_tokens=16000, prompt_template=tasklayer.prompt_template_sha())
    assert "claude-x，effort low" in trial.condition_text(cl) and trial.condition_text(c).startswith(f"条件 {cid}：规划器 keyword（keyword-v1），恢复 policy")


def test_model_recovery_in_a_trial_asks_the_planner_what_to_do(table, tmp_path, monkeypatch):
    base = spec_with("D0")
    plan = {"recipes": ["medbox_to_pad", "cup_to_pad", "toner_to_pad", "plush_to_pad"], "unsupported": [], "clarify": ""}
    asked = []

    class Scripted(tasklayer.ScriptedPlanner):
        def recover(self, sit, options):
            asked.append((sit["recipe"]["id"], sit["failure"]["reason"], sit["attempt"], options))
            return super().recover(sit, options)

    class NoCup(Person):
        """开始之前杯子就不在桌上：locate 报 not_found，配方把这种失败交给任务层。"""

        def __call__(self, kind, text, info):
            if kind == "start":
                w = self.world()
                w["objects"]["cup"]["region"] = "taken"
                self.save(w)
            return super().__call__(kind, text, info)

    monkeypatch.setitem(tasklayer.PLANNERS, "scripted", lambda: Scripted(plans={base["trials"][0]["instruction"]: plan},
                                                                         recoveries={"not_found": {"option": "abort", "why": "测试：不重来"}}))
    policy = go(dict(base, planner="scripted"), NoCup(), tmp_path)                   # 固定规矩：不问规划器，重来一次再放弃
    cup = next(i for i in policy["items"] if i["object"] == "cup" and i["stage"] == "main")
    assert asked == [] and (cup["phase"], cup["attempts"], cup["reason"]) == ("aborted", 2, "not_found") and policy["conditions"]["recovery"] == "policy"
    monkeypatch.setenv("RT_MOCK_SHARED", "t2")
    rec = go(dict(base, planner="scripted", recovery="model"), NoCup(), tmp_path)
    cup = next(i for i in rec["items"] if i["object"] == "cup" and i["stage"] == "main")
    assert asked == [("cup_to_pad", "not_found", 1, ["restart", "abort"])]
    assert (cup["phase"], cup["attempts"], cup["reason"]) == ("aborted", 1, "not_found")       # 规矩会重来一次；这里是规划器选的放弃
    calls = [e["payload"] for e in RunLog(config.runs_dir() / cup["run_id"]).read_events() if e["kind"] == "llm_call" and e["payload"]["purpose"] == "choose_recovery"]
    assert [(c["choice"], c["why"]) for c in calls] == [("abort", "测试：不重来")] and calls[0]["call"]["input"]["failure"]["reason"] == "not_found"
    assert rec["conditions"]["recovery"] == "model" and rec["condition_id"] != policy["condition_id"] and not rec["summary"]["strict"]
    assert json.loads(open(rec["main"]["summary_file"]).read())["recovery"] == "task_layer"
    assert json.loads(open(policy["main"]["summary_file"]).read())["recovery"] == "policy"


def test_a_paid_planner_is_announced_and_asked_before_any_model_call(table, tmp_path, monkeypatch):
    from test_tasklayer import DSClient, ds_resp

    for k in ("RT_DEEPSEEK_MODEL", "RT_DEEPSEEK_THINKING", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    plan = {"recipes": ["medbox_to_pad", "cup_to_pad", "toner_to_pad", "plush_to_pad"], "unsupported": [], "clarify": ""}
    fake = DSClient(ds_resp(json.dumps(plan)))
    monkeypatch.setitem(tasklayer.PLANNERS, "deepseek", lambda: tasklayer.DeepSeekPlanner(client=fake))
    spec = dict(spec_with("D0"), planner="deepseek", recovery="model")

    class Payer(Person):
        def __init__(self, pay):
            super().__init__()
            self.pay, self.texts = pay, {}

        def __call__(self, kind, text, info):
            self.texts[kind] = text
            if kind == "paid":
                self.asked.append((kind, None))
                return self.pay
            return super().__call__(kind, text, info)

    who = Payer("")
    rec = go(spec, who, tmp_path)                                                    # 没答 y：一次调用都不发，这次不算试验
    assert fake.sent == [] and who.asked == [("paid", None)] and rec["stopped"] == "not_confirmed" and not rec["summary"]["started"]
    assert "花钱" in who.texts["paid"] and "deepseek-flash" in who.texts["paid"] and "恢复方式是 model" in who.texts["paid"]
    who = Payer("y")
    rec = go(spec, who, tmp_path)
    assert who.asked[:3] == [("paid", None), ("setup", None), ("start", None)] and len(fake.sent) == 1          # 规划 1 次；没有失败就不再调用
    assert "花钱" in who.texts["start"] and "恢复方式是 model" in who.texts["start"]                             # 确认开始的那一问里也写着
    assert rec["summary"]["strict"] and rec["plan"]["planner"] == "deepseek" and rec["summary"]["model_calls"] == 1
    assert (rec["conditions"]["planner"]["model"], rec["conditions"]["planner"]["thinking"], rec["conditions"]["recovery"]) == ("deepseek-flash", "on", "model")
    quiet = Payer("never asked")
    go(spec_with("D0"), quiet, tmp_path)                                             # 不花钱的（默认的 keyword）：不多问，开始那一问的话不变
    assert "paid" not in quiet.texts and "花钱" not in quiet.texts["start"]
    assert quiet.texts["start"] == f"【开始】指令：{spec_with('D0')['trials'][0]['instruction']}\n开始以后中间不再问能不能动。输入 y 开始"
