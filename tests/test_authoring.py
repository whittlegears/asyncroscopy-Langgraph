import copy
import json
import re

import pytest
from conftest import clean

from workflow_server.__main__ import main
from workflow_server.authoring import authoring
from workflow_server.authoring.read_spec import unpack
from workflow_server.core.roles import roles
from workflow_server.library.library import Drafts, Library
from workflow_server.library.search import Finder
from workflow_server.settings import SearchSettings


def by_words(library):
    return Finder(library, SearchSettings(model=""))


def examples():
    return [
        json.loads(text)
        for text in re.findall(r"```json\n(.*?)```", authoring.manual.read_text(encoding="utf-8"), re.S)
    ]


def test_the_manual_examples_load_and_run(library, scope):
    found = {spec.get("name", "change"): spec for spec in examples()}
    small, loop, judge, change = (
        found[name] for name in ("measure_contrast", "sweep_focus", "focus_judge", "change")
    )
    assert authoring.manage(library, "create", judge["name"], judge)["ok"]
    for spec in (small, loop):
        made = authoring.manage(library, "create", spec["name"], spec)
        assert made["ok"], made
        record = library.workflow(spec["name"]).run(scope)
        assert record["status"] == "done", record["error"]
    assert abs(record["outputs"]["defocus_m"]) < 3e-7
    assert authoring.manage(library, "patch", "measure_contrast", change)["version"] == 2
    record = library.workflow("measure_contrast").run(scope)
    assert record["status"] == "done" and scope.calls[-1]["args"] == {"size": 1024, "exposure_s": 0.5}


def test_the_manual_fits_a_small_context():
    assert len(authoring.manual.read_text(encoding="utf-8")) < 11000
    core = authoring.view(None, "write_a_workflow")["guide"]
    assert len(core) < 6500 and "## Complete example" in core and "## Agents" not in core
    assert "part loop" in core and authoring.view(None, "write_a_workflow", "guide")["guide"] == core
    assert authoring.view(None, "write_a_workflow", "loop")["guide"].startswith("This workflow tries")
    assert authoring.view(None, "write_a_workflow", "agents")["guide"].startswith("An agent is")
    assert not authoring.view(None, "write_a_workflow", "nothing")["ok"]


def test_create_gives_everything_the_agent_needs(library, sweep):
    made = authoring.manage(
        library, "create", "contrast_sweep", sweep, "## When to use\nThin films", "please focus", "gemma"
    )
    assert (
        made["ok"]
        and made["version"] == 1
        and len(made["hash"]) == 64
        and "focus" in made["mermaid"]
        and "test_workflow" in made["next"]
    )
    row = library.latest("contrast_sweep")
    assert (row["author"], row["request"], row["guide"]) == (
        "gemma",
        "please focus",
        "## When to use\nThin films",
    )


def test_json_text_fences_and_capital_ends_are_accepted(library, sweep):
    sweep["edges"][0], sweep["edges"][-1] = ["START", "begin"], ["settle", "END"]
    sweep["nodes"] = json.dumps(sweep["nodes"])
    made = authoring.manage(library, "create", spec=f"```json\n{json.dumps(sweep)}\n```")
    assert made["ok"], made
    assert library.spec("contrast_sweep")["edges"][-1] == ["settle", "end"]


@pytest.mark.parametrize(
    "action, name, spec, says",
    [
        ("make", "a", {}, "no action"),
        ("create", "a", "{'a': 1}", "not valid JSON"),
        ("create", "a", [1], "must be an object"),
        ("create", "a", None, "spec is missing"),
        ("create", "a", {"name": "b"}, "use the same name"),
        ("create", "", {"nodes": 3}, "nodes must be an object"),
        ("create", "a", {"nodes": {"x": 3}, "edges": 4}, "edges must be a list"),
        ("create", "write_a_workflow", {"nodes": {}}, "manual"),
        ("patch", "a", {"nodes": {}}, "to patch"),
        ("delete", "a", None, "no workflow"),
        (
            "create",
            "a",
            {"description": "x", "nodes": {"x": {"workflow": "a"}}, "edges": [["start", "x"], ["x", "end"]]},
            "run itself",
        ),
        (None, None, None, "no action"),
    ],
)
def test_mistakes_come_back_as_problems(library, action, name, spec, says):
    reply = authoring.manage(library, action, name, spec)
    assert reply["ok"] is False and reply["next"]
    assert any(says in problem for problem in reply["problems"]), reply
    assert library.all() == []


def test_every_problem_comes_at_once(library, sweep):
    sweep["nodes"]["shot"]["with"] = {"sise": 3}
    sweep["nodes"]["focus"]["with"] = {"defocus_m": "{plan.value}"}
    sweep["outputs"] = {"defocus_m": "{beste.x}"}
    reply = authoring.manage(library, "check", "contrast_sweep", sweep)
    text = " ".join(reply["problems"])
    assert (
        len(reply["problems"]) == 3
        and "Did you mean size" in text
        and "Did you mean values" in text
        and "Did you mean best" in text
    )


def test_check_saves_nothing_and_patch_merges(library, sweep):
    assert authoring.manage(library, "check", "", sweep)["saved"] is False and library.all() == []
    authoring.manage(library, "create", "", sweep)
    change = {"nodes": {"shot": {"act": "acquire.image", "with": {"size": 128}}}}
    assert (
        authoring.manage(library, "check", "contrast_sweep", change)["ok"]
        and library.latest("contrast_sweep")["version"] == 1
    )
    assert authoring.manage(library, "patch", "contrast_sweep", change)["version"] == 2
    assert set(library.spec("contrast_sweep")["nodes"]) == set(sweep["nodes"])
    assert "changes nothing" in authoring.manage(library, "patch", "contrast_sweep", change)["problems"][0]
    assert authoring.manage(library, "patch", "contrast_sweep", guide="New guide")["version"] == 3
    removed = authoring.manage(library, "patch", "contrast_sweep", {"nodes": {"settle": None}})
    assert any("settle" in problem for problem in removed["problems"])
    assert authoring.manage(library, "create", "", sweep)["problems"] == [
        "there is already a workflow named contrast_sweep"
    ]


def test_patch_and_delete_without_a_name_say_the_name_is_missing(library, sweep):
    authoring.manage(library, "create", "", sweep)
    change = {"nodes": {"shot": {"act": "acquire.image", "with": {"size": 128}}}}
    for action, spec in (("patch", change), ("delete", None)):
        reply = authoring.manage(library, action, "", spec)
        assert reply["problems"] == [f"name is missing: give name, the workflow to {action}"], reply
    assert library.latest("contrast_sweep")["version"] == 1


def test_a_used_workflow_is_protected(library, sweep):
    authoring.manage(library, "create", "", sweep)
    outer = {
        "description": "Use it.",
        "nodes": {"inner": {"workflow": "contrast_sweep"}},
        "edges": [["start", "inner"], ["inner", "end"]],
        "outputs": {"x": "{inner.defocus_m}"},
    }
    assert authoring.manage(library, "create", "outer", outer)["ok"]
    change = {"outputs": {"defocus_m": None, "other": "{best.x}"}}
    for action in ("check", "patch"):
        assert (
            "breaks the workflow outer"
            in authoring.manage(library, action, "contrast_sweep", change)["problems"][0]
        )
    assert "used by outer" in authoring.manage(library, "delete", "contrast_sweep")["problems"][0]
    assert (
        authoring.manage(library, "delete", "outer")["ok"]
        and authoring.manage(library, "delete", "contrast_sweep")["ok"]
    )


def test_view_goes_from_short_to_one_part(library, sweep, scope):
    authoring.manage(library, "create", "", sweep, "Guide")
    library.save_run(library.workflow("contrast_sweep").run(scope))
    whole = authoring.view(library, "contrast_sweep")
    assert whole["tests"].startswith("1 of 1 runs finished on bench") and "spec" not in whole
    assert whole["nodes"] == sweep["nodes"] and "graph" not in whole
    assert authoring.view(library, "contrast_sweep", "focus")["node"] == sweep["nodes"]["focus"]
    assert authoring.view(library, "contrast_sweep", "spec")["spec"]["nodes"] == sweep["nodes"]
    assert "graph TD" in authoring.view(library, "contrast_sweep", "mermaid")["mermaid"]
    assert authoring.view(library, "contrast_sweep", "runs")["runs"][0]["status"] == "done"
    assert authoring.view(library, "contrast_sweep", "versions")["versions"][0]["version"] == 1
    assert "Did you mean contrast_sweep" in authoring.view(library, "focus_swep")["problems"][0]
    assert "one of" in authoring.view(library, "contrast_sweep", "nothing")["next"]


def test_finding_says_what_can_run(library, sweep):
    authoring.manage(library, "create", "", sweep)
    here = {"roles": {"optics.focus"}, "tools": set(), "model": False}
    found = authoring.find(library, by_words(library), "focus", "workflow", here=here)["workflows"][0]
    assert (
        found["can_run"] is False
        and found["missing_roles"] == ["acquire.image"]
        and found["tested"] == "a draft: this version has not run yet"
        and found["inputs"] == ["span_m", "count"]
    )
    assert (
        authoring.find(library, by_words(library), "focus", "workflow", here={**here, "roles": set(roles)})[
            "workflows"
        ][0]["can_run"]
        is True
    )
    listed = authoring.find(library, None)["workflows"][0]
    assert listed["can_run"] is None and "agents" not in listed
    assert found["servers"] == ["microscope"]
    assert (
        "nothing matches" in authoring.find(library, by_words(library), "spectrum", "workflow")["problems"][0]
    )


def test_listing_puts_what_can_run_first_and_names_the_servers(library, sweep):
    tooled = {
        "name": "contrast_then_tool",
        "description": "Take an image, then hand it to another server's tool.",
        "nodes": {
            "look": {"act": "acquire.image"},
            "fix": {"tool": "pytemlib.adjust_contrast", "with": {"image": "{look.image}"}},
        },
        "edges": [["start", "look"], ["look", "fix"], ["fix", "end"]],
        "outputs": {},
    }
    library.save_tools(
        "pytemlib",
        {
            "pytemlib.adjust_contrast": {
                "name": "pytemlib.adjust_contrast",
                "server": "pytemlib",
                "tool": "adjust_contrast",
                "description": "Adjust contrast.",
                "role": "",
                "inputs": {"properties": {"image": {}}},
            }
        },
    )
    authoring.manage(library, "create", "", sweep)
    authoring.manage(library, "create", "", tooled)
    here = {"roles": set(roles), "tools": set(), "model": False}
    listed = {card["name"]: card for card in authoring.find(library, None, here=here)["workflows"]}
    assert (
        listed["contrast_then_tool"]["servers"] == ["microscope", "pytemlib"]
        and listed["contrast_then_tool"]["can_run"] is False
    )
    order = [card["name"] for card in authoring.find(library, None, here=here)["workflows"]]
    assert order.index("contrast_sweep") < order.index("contrast_then_tool")
    assert "no kind" in authoring.find(library, None, "x", "skill")["problems"][0]


def test_units_and_docs_come_for_nodes_named_exactly(library):
    words = by_words(library)
    loose = authoring.find(library, words, "brightness of a thin specimen in focus", "step")["steps"]
    exact = authoring.find(library, words, "contrast", "step")["steps"]
    short = next(card for card in loose if card["step"] == "contrast")
    assert short["node"] == {"step": "contrast", "with": {"image": "<image counts>"}} and short[
        "optional"
    ] == ["border"]
    assert next(card for card in exact if card["step"] == "contrast")["node"]["with"]["image"].startswith(
        "image"
    )
    role = authoring.find(library, words, "optics.focus", "role")["roles"][0]
    assert role["role"] == "optics.focus" and role["node"]["with"]["defocus_m"].startswith("number m")
    assert role["read_node"] == {"read": "optics.focus"}


def test_a_card_says_who_wrote_the_workflow(library, sweep):
    authoring.manage(library, "create", "", sweep)
    card = authoring.find(library, by_words(library), "contrast_sweep")["workflows"][0]
    assert card["written_by"] == "agent"


def test_blocks_are_short_until_asked(library):
    names = authoring.find(library, None)
    assert set(names["roles"]) == set(roles) and len(json.dumps(names)) < 8000
    one = authoring.find(library, None, "optics.focus contrast")
    assert one["roles"][0]["node"]["with"]["defocus_m"].startswith("number m, -0.003 to 0.003")
    assert [step["step"] for step in one["steps"]] == ["contrast"] and len(json.dumps(one)) < 2500
    assert authoring.find(library, by_words(library), "take one camera image", "role")["roles"][0][
        "role"
    ].startswith("acquire")
    assert not authoring.find(library, by_words(library), "zzz")["ok"]


def test_a_lesson_needs_a_failure_a_change_and_a_good_run(library, sweep, scope):
    broken = copy.deepcopy(sweep)
    broken["edges"][5]["max_visits"] = 3
    authoring.manage(library, "create", "", broken)

    def go(inputs=None):
        record = library.workflow("contrast_sweep").run(scope, inputs)
        library.save_run(record)
        return authoring.learn(library, record)

    assert go() is None
    assert go({"count": 3}) is None
    assert go() is None
    authoring.manage(
        library, "patch", "contrast_sweep", {"edges": sweep["edges"]}, reason="the loop limit was too low"
    )
    lesson = go()
    assert (
        "already ran 3 times" in lesson["problem"]
        and lesson["fix"] == "the loop limit was too low (changed edges)"
    )
    assert go() is None
    assert authoring.view(library, "contrast_sweep")["lessons"][0]["fix"] == lesson["fix"]
    assert authoring.find(library, by_words(library), "focus loop limit")["lessons"]


def test_the_command_line(tmp_path, sweep, scope, monkeypatch, capsys):
    database, file = str(tmp_path / "cli.db"), tmp_path / "sweep.json"
    file.write_text(json.dumps(sweep))
    file.with_suffix(".md").write_text("A guide")
    scope.problem = ""
    monkeypatch.setattr("workflow_server.__main__.Connected", lambda settings, library: scope)

    def call(*args):
        code = main(["--db", database, *args])
        return code, capsys.readouterr()

    verdicts = iter([clean(), clean(passed=3, clean_runs=2)])
    monkeypatch.setattr(
        "workflow_server.__main__.scorer_judge", lambda *given: lambda task, book, name: next(verdicts)
    )
    assert "contrast_sweep" not in call("list")[1].out
    assert call("prove", "tem_autofocus", "--file", str(file), "--challenges", "here")[0] == 0
    assert "contrast_sweep" in call("list")[1].out
    code, text = call("prove", "tem_autofocus", "--workflow", "contrast_sweep", "--challenges", "here")
    assert code == 1 and "stopped serving: contrast_sweep" in text.out and "it raised" in text.out
    assert "contrast_sweep" not in call("list")[1].out
    book = Library(database, seed=False)
    assert book.trials("tem_autofocus")[0]["errors"] == ["it raised"]
    drafts = Drafts(book)
    drafts.create(json.loads(file.read_text()), "A guide")
    book.admit(drafts, "contrast_sweep", clean())
    drafts.close()
    book.close()
    assert "contrast_sweep" in call("list")[1].out
    assert json.loads(call("view", "contrast_sweep")[1].out)["guide"] == "A guide"
    assert "contrast" in call("find", "contrast")[1].out
    where = ["run", "contrast_sweep", "--backend", "direct", "--address", "x:1"]
    code, text = call(*where, "--input", "count=5", "--json")
    assert code == 0 and json.loads(text.out)["role_calls"] == 12
    assert call(*where, "--input", "count=500")[0] == 1
    assert call("run", "nothing", "--backend", "direct", "--address", "x:1")[0] == 1
    scope.fail_on = "acquire.image"
    code, text = call(*where)
    assert code == 1 and "broken on purpose" in text.err
    assert [run["status"] for run in Library(database, seed=False).runs()] == ["failed", "done"]
    config = tmp_path / "open.yaml"
    config.write_text("mcp: {http_host: 0.0.0.0}")
    assert "no login" in call("--config", str(config), "serve")[1].err


def guarded(sweep, ok):
    sweep["nodes"]["guard"] = {
        "step": "check",
        "with": {"ok": ok, "message": "the best focus is out of range"},
    }
    sweep["edges"][-2:] = [["best", "guard"], ["guard", "settle"], ["settle", "end"]]
    return sweep


def test_a_bare_check_expression_gets_its_braces(library, sweep, scope):
    made = authoring.manage(library, "create", "", guarded(sweep, "abs(best.x) < 3e-5"))
    assert made["ok"], made
    assert library.spec("contrast_sweep")["nodes"]["guard"]["with"]["ok"] == "{abs(best.x) < 3e-5}"
    assert library.workflow("contrast_sweep").run(scope)["status"] == "done"


def test_check_text_that_is_not_an_expression_is_refused_at_save(library, sweep):
    reply = authoring.manage(library, "create", "", guarded(sweep, "the best focus is in range"))
    assert reply["ok"] is False and "not an expression" in reply["problems"][0] and library.all() == []


@pytest.mark.parametrize(
    "text, wanted",
    [
        (
            '{"measured": [[{shot.x_m}, 0]], "ok": {abs(a.x) < 1}}',
            {"measured": [["{shot.x_m}", 0]], "ok": "{abs(a.x) < 1}"},
        ),
        (
            '{"v": {first(a.b, "z")}, "kept": "{c.d}", "empty": {}}',
            {"v": '{first(a.b, "z")}', "kept": "{c.d}", "empty": {}},
        ),
    ],
)
def test_bare_expressions_in_json_text_get_their_quotes(text, wanted):
    assert unpack(text, "spec") == wanted


def test_an_object_with_bare_keys_is_not_taken_for_an_expression():
    with pytest.raises(ValueError, match="not valid JSON"):
        unpack('{"with": {size: 64}}', "spec")


def test_an_input_passed_whole_to_a_port_takes_that_ports_default():
    from workflow_server.authoring.authoring import build_draft
    from workflow_server.library.library import Drafts, Library

    library = Drafts(Library(":memory:"), shipped=True)
    spec = {
        "description": "Sweep the focus.",
        "inputs": {"size": {"type": "integer", "unit": "px"}, "count": {"type": "integer"}},
        "nodes": {
            "sweep": {"workflow": "focus_sweep", "with": {"size": "{inputs.size}", "count": "{inputs.count}"}}
        },
    }
    workflow, problems = build_draft(library, "my_sweep", spec, None)
    assert not problems
    assert workflow.inputs["size"]["default"] == 512 and workflow.inputs["count"]["default"] == 9
    assert workflow.wired_defaults() == {}
