import anyio
from scipy import ndimage
import pytest
from conftest import BenchScope
from fastmcp import Client
from test_nodes import analysis_server, chain, free_port, listen

from workflow_server.core.roles import ScopeError
from workflow_server.microscopes import servers
from workflow_server.server import make_server
from workflow_server.settings import from_raw

quiet = {"search": {"url": "http://127.0.0.1:9", "model": "none"}}
set_focus = chain(
    "set_focus",
    {
        "focus": {"act": "optics.focus", "with": {"defocus_m": "{inputs.target_m}"}},
        "check": {"read": "optics.focus"},
    },
    {"defocus_m": "{check.defocus_m}"},
    inputs={"target_m": {"type": "number", "default": 2e-7}},
)
near_focus = "abs(defocus_m) < 5e-8"


def talk(made, *calls):
    """Make the tool calls in order on the server in this thread, and return their answers."""

    async def go():
        async with Client(made) as client:
            return [(await client.call_tool(tool, args, raise_on_error=False)).structured_content for tool, args in calls]

    try:
        return anyio.run(go)
    finally:
        made.runner.close()


def test_a_draft_is_tested_given_reasons_and_repaired(library):
    made = make_server(library, from_raw(quiet), BenchScope)
    saved, first, again, patched, repaired = talk(
        made,
        ("draft_workflow", {"action": "create", "spec": set_focus, "reason": "focus"}),
        ("test_workflow", {"name": "set_focus", "expect": near_focus, "wait_s": 30}),
        ("test_workflow", {"name": "set_focus", "expect": near_focus, "wait_s": 30}),
        ("draft_workflow", {"action": "patch", "name": "set_focus", "spec": {"inputs": {"target_m": {"type": "number", "default": 0.0}}}, "reason": "the default was out of focus"}),
        ("test_workflow", {"name": "set_focus", "expect": near_focus, "wait_s": 30}),
    )
    assert saved["ok"] and first["state"] == "done" and first["passed"] is False and len(first["runs"]) == 3
    assert first["reasons"][0].startswith("Run 1 |") and "expect abs(defocus_m) < 5e-8: fails" in first["reasons"][0]
    assert first["reasons"][-1] == "Test pass not verified." and "patch set_focus" in first["next"]
    assert first["runs"][0]["trace"] == ["focus", "check"] and first["changes"] == "Draft saved. Scientific outcome pending."
    assert again["state"] == "refused" and "has not changed" in again["problems"][0]
    assert patched["ok"] and repaired["passed"] and repaired["reasons"][-1] == "All runs passed."
    assert '"default": 0.0' in repaired["changes"] and "stays a draft" in repaired["next"]
    assert library.trials("test set_focus")[0]["found"].startswith("0/3 seeds passed")


def test_a_failed_run_gives_its_last_steps(library):
    def broken():
        scope = BenchScope()
        scope.fail_on = "optics.focus"
        return scope

    made = make_server(library, from_raw(quiet), broken)
    _, tested = talk(
        made,
        ("draft_workflow", {"action": "create", "spec": set_focus}),
        ("test_workflow", {"name": "set_focus", "inputs": [{"target_m": 0.0}, {"target_m": 1e-8}], "expect": near_focus}),
    )
    runs = tested["runs"]
    assert [run["inputs"]["target_m"] for run in runs] == [0.0, 1e-8] and runs[0]["state"] == "failed"
    assert "broken on purpose" in runs[0]["error"] and runs[0]["last_steps"][-1]["node"] == "focus"
    assert "execution False" in tested["reasons"][0] and tested["passed"] is False


@pytest.mark.parametrize(
    "args, says",
    [
        ({"expect": "abs(focus) < 1"}, "focus, which is not an output"),
        ({"inputs": [{"nope": 1}]}, "nope"),
        ({"inputs": [{}] * 11}, "1 to 10 objects"),
        ({"name": "missing"}, "missing"),
    ],
)
def test_a_wrong_test_runs_nothing(library, args, says):
    made = make_server(library, from_raw(quiet), BenchScope)
    _, tested = talk(
        made,
        ("draft_workflow", {"action": "create", "spec": set_focus}),
        ("test_workflow", {"name": "set_focus", **args}),
    )
    assert tested["state"] == "refused" and says in " ".join(tested["problems"])


def test_use_server_picks_which_microscope_a_test_runs_on(library, monkeypatch):
    made_scopes = {}
    monkeypatch.setattr(servers, "connect", lambda address: made_scopes.setdefault(address, BenchScope()))
    raw = {**quiet, "servers": {"left": {"autoscript": "a:1"}, "right": {"autoscript": "b:1"}}}
    made = make_server(library, from_raw(raw))
    _, listed, unknown, used, tested, back = talk(
        made,
        ("draft_workflow", {"action": "create", "spec": set_focus}),
        ("connected_servers", {}),
        ("use_server", {"name": "middle"}),
        ("use_server", {"name": "right"}),
        ("test_workflow", {"name": "set_focus", "inputs": {"target_m": 0.0}, "trials": 2, "expect": near_focus}),
        ("use_server", {"name": ""}),
    )
    assert listed["microscope"] is None and "more than one" in listed["problem"]
    assert unknown["ok"] is False and "left, right" in unknown["next"]
    assert used["microscope"] == "right" and used["using"] == "right" and used["problem"] == ""
    assert tested["server"] == "right" and tested["passed"] and len(tested["runs"]) == 2
    assert made_scopes["b:1"].state["optics.focus"]["defocus_m"] == 0.0
    assert made_scopes["a:1"].state["optics.focus"]["defocus_m"] == 1e-6
    assert back["microscope"] is None and back["chosen"] is None


def test_use_server_offers_the_tools_of_an_instrument_that_is_not_a_microscope(library, monkeypatch):
    def not_a_microscope(*args, **kwargs):
        raise ScopeError("more than one device here could be the microscope")

    monkeypatch.setattr(servers, "open_scope", not_a_microscope)
    monkeypatch.setattr(servers, "connect", lambda address: BenchScope())
    tool_server = analysis_server()
    address = listen(tool_server, free_port())
    raw = {**quiet, "microscope": "scope", "servers": {"scope": {"autoscript": "a:1"}, "maths": {"url": address}}}
    sums = chain(
        "sums", {"one": {"tool": "maths.add", "with": {"a": "{inputs.a}"}}}, {"total": "{one.value.sum}"}, inputs={"a": {"type": "number", "default": 1}}
    )
    made = make_server(library, from_raw(raw))
    hidden, used, saved, tested = talk(
        made,
        ("draft_workflow", {"action": "check", "spec": sums}),
        ("use_server", {"name": "maths"}),
        ("draft_workflow", {"action": "create", "spec": sums}),
        ("test_workflow", {"name": "sums", "inputs": [{"a": 1}, {"a": 5}], "expect": "total == inputs.a + 2"}),
    )
    assert hidden["ok"] is False and "maths.add" in " ".join(hidden["problems"])
    assert used["microscope"] == "scope" and "maths.add" in used["tools"] and "no microscope roles" in used["note"]
    assert saved["ok"] and tested["server"] == "maths" and tested["passed"], tested["reasons"]
    assert [run["outputs"]["total"] for run in tested["runs"]] == [3.0, 7.0] and tool_server.did[-1][0] == 5


class DetailScope(BenchScope):
    """Images that show a specimen: smooth detail in place of noise."""

    def _do(self, role, args):
        got = super()._do(role, args)
        if role == "acquire.image":
            got["image"] = 100 + ndimage.gaussian_filter(got["image"] - 100, 4) * 10
        return got


brightness = chain(
    "brightness",
    {"shot": {"act": "acquire.image", "with": {"size": 64}}, "level": {"step": "contrast", "with": {"image": "{shot.image}"}}},
    {"mean": "{level.mean}"},
)


@pytest.mark.parametrize("scope, warned", [(BenchScope, True), (DetailScope, False)])
def test_a_test_says_when_its_images_show_only_noise(library, scope, warned):
    made = make_server(library, from_raw(quiet), scope)
    _, tested = talk(
        made,
        ("draft_workflow", {"action": "create", "spec": brightness}),
        ("test_workflow", {"name": "brightness", "expect": "mean > 0", "trials": 1}),
    )
    assert tested["passed"]
    assert any("shot (structure" in line and "only noise" in line for line in tested["reasons"]) is warned
    assert ("images were only noise" in tested["next"]) is warned
