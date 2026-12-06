"""接口上做不到的事：传坐标、绕过批准、不设开关上真机。"""

import pytest
import yaml

from nexarm_rt import config, library
from nexarm_rt.backends import get_backend
from nexarm_rt.contracts import load_specs, validate_inputs


def test_no_input_type_can_carry_coordinates():
    specs = load_specs()
    for bad in ("310,200", "310", "3.5", "[310, 200]", "x=310", "-12", ""):
        assert validate_inputs(specs["pick"], {"target": bad}), bad
        assert validate_inputs(specs["place"], {"slot": bad}), bad
    assert validate_inputs(specs["place"], {"slot": 310})
    assert validate_inputs(specs["pick"], {"target": "obs_0007"}) == []
    assert validate_inputs(specs["place"], {"slot": "pad_1"}) == []
    assert validate_inputs(specs["place"], {"slot": "pad_1", "x": "310"})          # 多余的输入也拒绝


def test_cli_rejects_coordinates_and_unknown_names(rt, monkeypatch):
    rt("run", "start", "--recipe", "medbox_to_pad")
    assert rt("skill", "place", "--slot", "391,98")["reason"] == "bad_input"
    assert rt("skill", "place", "--slot", "desk_corner")["reason"] == "bad_input"
    assert rt("skill", "locate", "--object", "earbud_case", "--region", "start")["reason"] == "bad_input"


def test_shipped_recipes_pass_check():
    specs = load_specs()
    for rid in library.list_ids("recipes"):
        assert library.check_recipe(library.recipe(rid), specs) == [], rid


@pytest.mark.parametrize("mutate, expect", [
    (lambda r: r["steps"].__setitem__(2, {"skill": "pick", "target": "$nothing"}), "还没有绑定"),
    (lambda r: r["steps"].__setitem__(3, {"skill": "place", "slot": "nowhere"}), "没有槽位"),
    (lambda r: r["steps"].append({"skill": "wave"}), "没有技能"),
    (lambda r: r["steps"].__setitem__(3, {"skill": "place", "slot": "pad_1", "x": 391.8}), "不认识的输入"),
    (lambda r: r["retry"]["on_failure"].__setitem__("empty_grasp", "try_harder"), "动作必须是"),
    (lambda r: r["retry"]["on_failure"].__setitem__("motion_fault", "restart"), "只能 ask_operator"),
    (lambda r: r["retry"].__setitem__("max_attempts", 50), "max_attempts"),
    (lambda r: r["goal"].__setitem__("type", "looks_fine"), "goal.type"),
])
def test_recipe_check_catches(mutate, expect):
    r = library.recipe("medbox_to_pad")
    mutate(r)
    errs = library.check_recipe(r, load_specs())
    assert any(expect in e for e in errs), errs


def test_approval_is_bound_to_content(rt):
    assert rt("recipe", "status", "medbox_to_pad")["status"] == "draft"
    with pytest.raises(SystemExit):
        rt("recipe", "approve", "medbox_to_pad", "--by", "tester")                 # 没空跑过不能批准
    assert rt("recipe", "dry-run", "medbox_to_pad")["status"] == "dry_run_passed"
    assert rt("recipe", "approve", "medbox_to_pad", "--by", "tester")["status"] == "approved"
    p = library.recipe_path("medbox_to_pad")
    r = yaml.safe_load(p.read_text())
    r["retry"]["max_attempts"] = 2
    p.write_text(yaml.safe_dump(r, allow_unicode=True))
    assert rt("recipe", "status", "medbox_to_pad")["status"] == "draft"            # 内容一改，批准作废


def test_real_backend_needs_explicit_switch(sandbox, monkeypatch):
    assert config.backend_name() == "mock"
    monkeypatch.delenv("RT_BACKEND")
    assert config.backend_name() == "mock"                                         # 默认就是模拟
    with pytest.raises(SystemExit, match="RT_ALLOW_HARDWARE"):
        get_backend("p2", sandbox, library.scene("desk_v1"))


def test_changed_recipe_aborts_running_run(rt, monkeypatch):
    rt("run", "start", "--recipe", "medbox_to_pad")
    rt("run", "next")
    p = library.recipe_path("medbox_to_pad")
    p.write_text(p.read_text().replace("max_attempts: 3", "max_attempts: 5"))
    assert rt("run", "next")["reason"] == "recipe_changed"


def test_new_object_needs_only_a_recipe(rt, sandbox):
    """登记过的新物体做已有的任务：抄一份配方、换物体名，空跑就能过，不用写代码。"""
    lib = sandbox / "lib"
    (lib / "objects/earbud_case").mkdir()
    (lib / "objects/earbud_case/object.yaml").write_text(yaml.safe_dump(dict(schema_version=1, id="earbud_case", names=["耳机盒"])))
    r = library.recipe("medbox_to_pad")
    r["id"] = "earbud_case_to_pad"
    r["steps"][1]["object"] = r["goal"]["object"] = "earbud_case"
    (lib / "recipes/earbud_case_to_pad.yaml").write_text(yaml.safe_dump(r, allow_unicode=True))
    assert rt("recipe", "check", "earbud_case_to_pad")["ok"]
    assert rt("recipe", "dry-run", "earbud_case_to_pad")["dry_run_passed"]
