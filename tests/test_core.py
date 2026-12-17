import copy

import numpy as np
import pytest

from workflow_server.core.expressions import evaluate
from workflow_server.core.roles import ScopeError, check_value
from workflow_server.core.steps import steps
from workflow_server.graph.graph import Workflow, run
from workflow_server.library.library import Drafts, Library


def changed(spec, **nodes):
    new = copy.deepcopy(spec)
    new["nodes"].update(nodes)
    return new


def test_a_sweep_finds_focus_and_needs_no_llm(scope, sweep):
    record = Workflow(sweep).run(scope)
    assert record["status"] == "done", record["error"]
    assert abs(record["outputs"]["defocus_m"]) < 3e-7
    assert scope.state["optics.focus"]["defocus_m"] == record["outputs"]["defocus_m"]
    assert record["role_calls"] == 1 + 9 * 2 + 1


@pytest.mark.parametrize(
    "change, says",
    [
        (lambda s: s["nodes"]["shot"].update(act="acquire.picture"), "Did you mean acquire"),
        (lambda s: s["nodes"]["shot"]["with"].update(sise=3), "has no input 'sise'"),
        (lambda s: s["nodes"]["shot"]["with"].update(size=3), "below its minimum"),
        (lambda s: s["nodes"]["focus"].update({"with": {}}), "needs defocus_m"),
        (lambda s: s["nodes"]["focus"].update({"with": {"defocus_m": "{best.x}"}}), "best runs after focus"),
        (
            lambda s: s["nodes"]["focus"].update({"with": {"defocus_m": "{plan.value}"}}),
            "has no output 'value'",
        ),
        (
            lambda s: s["nodes"]["focus"].update({"with": {"defocus_m": "{inputs.nothing}"}}),
            "there is no input",
        ),
        (lambda s: s["nodes"]["focus"].update({"with": {"defocus_m": "{open('x')}"}}), "cannot call open"),
        (lambda s: s["nodes"]["focus"].update({"with": {"defocus_m": "{(lambda: 1)()}"}}), "cannot call"),
        (lambda s: s["edges"][5].pop("max_visits"), "has no limit"),
        (lambda s: s["edges"].__setitem__(-1, ["settle", "shot"]), "never gets to end"),
        (lambda s: s["edges"].append(["plan", "shot"]), "2 edges leaving it"),
        (lambda s: s["outputs"].update(x="{score.all}", y="{shot.all}"), 'Add "collect"'),
        (lambda s: s.update(restore=["acquire.image"]), "is not a role that can be read and set"),
        (lambda s: s.update(nodes=[]), "nodes must be an object"),
        (lambda s: s.update(description=""), "description is empty"),
    ],
)
def test_a_bad_workflow_is_refused_with_a_usable_message(sweep, change, says):
    change(sweep)
    found = Workflow(sweep).problems()
    assert any(says in problem for problem in found), found


def test_a_read_listed_before_its_node_asks_for_the_order_not_first():
    """A model's draft that listed each mean before its scan. The fix is the order, so the check must say so."""
    spec = {
        "description": "Scan at two fields of view and give the mean of each.",
        "nodes": {
            "mean1": {"step": "contrast", "with": {"image": "{scan1.image}"}},
            "mean2": {"step": "contrast", "with": {"image": "{scan2.image}"}},
            "scan1": {"act": "acquire.scan", "with": {"fov_m": 1e-6}},
            "scan2": {"act": "acquire.scan", "with": {"fov_m": 2e-6}},
        },
        "outputs": {"a": "{mean1.mean}", "b": "{mean2.mean}"},
    }
    found = Workflow(spec).problems()
    assert any('["scan1", "mean1"]' in problem for problem in found), found
    assert not any("use first(" in problem for problem in found), found


@pytest.mark.parametrize(
    "text",
    [
        "().__class__",
        "inputs.__class__.__mro__",
        "__import__('os')",
        "[x for x in inputs]",
        "'a' * 10**9",
        "9 ** 99999",
    ],
)
def test_expressions_cannot_reach_python(text):
    with pytest.raises((ValueError, KeyError)):
        evaluate(text, {"inputs": {"a": 1}})


def test_settings_are_put_back_after_a_failure(scope, sweep):
    sweep["restore"] = ["optics.focus"]
    scope.fail_on = "acquire.image"
    record = Workflow(sweep).run(scope)
    assert record["status"] == "failed" and "broken on purpose" in record["error"]
    assert scope.state["optics.focus"]["defocus_m"] == 1e-6


def test_a_stop_ends_the_run_and_still_restores(scope, sweep):
    sweep["restore"] = ["optics.focus"]

    def watch(entry):
        if entry["node"] == "shot" and entry["visit"] == 2:
            scope.stop_flag.set()

    record = Workflow(sweep).run(scope, on_event=watch)
    assert record["status"] == "stopped"
    assert scope.state["optics.focus"]["defocus_m"] == 1e-6
    assert [entry["visit"] for entry in record["trace"] if entry["node"] == "shot"] == [1, 2]


def test_a_run_says_what_restore_put_back(scope, sweep):
    from workflow_server.server import reply

    sweep["restore"] = ["optics.focus"]
    record = Workflow(sweep).run(scope)
    assert record["trace"][-1]["node"] == "restore optics.focus"
    assert reply(record)["put_back"].startswith("optics.focus: restore set these back")


def test_a_listener_that_prints_each_step_also_hears_the_restore(scope, sweep):
    sweep["restore"] = ["optics.focus"]
    heard = []
    record = run(
        Workflow(sweep),
        scope,
        on_event=lambda entry: heard.append(f"{entry['node']} {entry['visit']} {entry['seconds']}"),
    )
    assert record["status"] == "done", record["error"]
    assert heard[-1] == "restore optics.focus 1 0.0"


def test_a_stopped_run_stays_stopped_when_a_setting_cannot_be_put_back(scope, sweep):
    sweep["restore"] = ["optics.focus"]

    def watch(entry):
        if entry["node"] == "shot":
            scope.stop_flag.set()
            scope.fail_on = "optics.focus"

    record = Workflow(sweep).run(scope, on_event=watch)
    assert record["status"] == "stopped" and "could not put back optics.focus" in record["error"]


def test_a_loop_stops_at_its_limit(scope, sweep):
    sweep["edges"][5]["max_visits"] = 3
    record = Workflow(sweep).run(scope)
    assert record["status"] == "failed" and "already ran 3 times" in record["error"]


def test_the_time_limit_is_kept(scope, sweep):
    record = run(Workflow(sweep), scope, max_seconds=1e-6)
    assert record["status"] == "failed" and "time limit" in record["error"]


def test_a_microscope_without_a_role_is_refused_before_anything_moves(scope, sweep):
    scope.offered = {"optics.focus"}
    with pytest.raises(ScopeError, match="nothing for acquire.image"):
        Workflow(sweep).run(scope)
    assert scope.calls == []


def test_workflows_can_use_workflows(scope, sweep, library):
    library.create(sweep)
    outer = {
        "name": "twice",
        "description": "Focus coarsely, then finely.",
        "inputs": {},
        "nodes": {
            "coarse": {"workflow": "contrast_sweep", "with": {"span_m": 4e-6}},
            "fine": {"workflow": "contrast_sweep", "with": {"span_m": 1e-6, "count": 5}},
        },
        "edges": [["start", "coarse"], ["coarse", "fine"], ["fine", "end"]],
        "outputs": {"defocus_m": "{fine.defocus_m}"},
    }
    library.create(outer)
    before = library.workflow("twice").hash()
    record = library.workflow("twice").run(scope)
    assert record["status"] == "done", record["error"]
    assert any(entry["node"] == "fine/settle" for entry in record["trace"])
    library.patch("contrast_sweep", {"description": "changed"})
    assert library.workflow("twice").hash() != before
    with pytest.raises(ValueError, match="breaks the workflow twice"):
        library.patch("contrast_sweep", {"outputs": {"defocus_m": None, "other": "{best.x}"}})
    with pytest.raises(ValueError, match="run itself"):
        library.patch("contrast_sweep", {"nodes": {"begin": {"workflow": "twice"}}})
    with pytest.raises(ValueError, match="used by twice"):
        library.delete("contrast_sweep")


def test_the_library_keeps_every_version_and_run(scope, sweep, tmp_path):
    book = Drafts(Library(tmp_path / "kept.db", seed=False), tmp_path / "drafts.db")
    first = book.create(sweep, "## When to use\nAlways", "gemma", "please focus")
    second = book.patch("contrast_sweep", {"inputs": {"count": {"type": "integer", "default": 7}}})
    assert (first["version"], second["version"]) == (1, 2) and first["hash"] != second["hash"]
    book.save_run(book.workflow("contrast_sweep").run(scope))
    book.close()
    book.library.close()
    book = Drafts(Library(tmp_path / "kept.db", seed=False), tmp_path / "drafts.db")
    assert book.record("contrast_sweep")["finished"] == 1
    assert book.workflow("contrast_sweep", 1).inputs["count"]["default"] == 9
    assert book.run_record(book.runs()[0]["run_id"])["trace"]
    with pytest.raises(ValueError, match="already a workflow"):
        book.create(sweep)
    book.delete("contrast_sweep")
    assert book.latest("contrast_sweep") is None
    assert book.create(sweep)["version"] == 3
    book.close()


def test_image_shift_measures_what_was_drawn():
    rng = np.random.default_rng(0)
    scene = np.ones((300, 300)) * 1000
    yy, xx = np.mgrid[:300, :300]
    spots = [(60, 80), (150, 220), (240, 120)]
    for row, column in spots:
        scene[(yy - row) ** 2 + (xx - column) ** 2 < 64] = 500
    noisy = rng.poisson(scene).astype(float)
    moved = rng.poisson(np.roll(scene, (-7, 12), (0, 1))).astype(float)
    shift = steps["image_shift"].run({"before": noisy, "after": moved, "pixel_m": 1e-9})
    assert shift["x_px"] == pytest.approx(12, abs=0.3) and shift["y_px"] == pytest.approx(7, abs=0.3)


def draw_particles(places, middle, size, pixel_m, turn_rad, bright):
    """Particles (x, y, diameter in m) seen by a view of size pixels around middle, turned anticlockwise by turn_rad."""
    cos, sin = np.cos(turn_rad), np.sin(turn_rad)
    rows, columns = np.mgrid[:size, :size]
    picture = np.zeros((size, size))
    for x, y, diameter in places:
        dx, dy = x - middle[0], y - middle[1]
        column = (size - 1) / 2 + (cos * dx - sin * dy) / pixel_m
        row = (size - 1) / 2 - (sin * dx + cos * dy) / pixel_m
        picture += np.exp(
            -((rows - row) ** 2 + (columns - column) ** 2) / (2 * (diameter / 2.5 / pixel_m) ** 2)
        )
    rng = np.random.default_rng(1)
    return rng.poisson(50 + 400 * picture if bright else 1000 * np.exp(-0.6 * picture)).astype(float)


def test_the_stage_matrix_undoes_a_rotation():
    angle = np.radians(84)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    shifts = [(-turn @ move).tolist() for move in ([5e-7, 0], [0, 5e-7])]
    made = steps["stage_matrix"].run(
        {"stage_x_m": 5e-7, "stage_y_m": 5e-7, "shift_x": shifts[0], "shift_y": shifts[1]}
    )
    seen = turn @ [1e-7, 2e-7]
    placed = steps["to_stage"].run(
        {
            "tiles": [[{"x_m": seen[0], "y_m": seen[1]}]],
            "centres": [[1e-6, 0]],
            "matrix": made["matrix"],
            "merge_m": 0.0,
        }
    )
    assert placed["found"][0]["stage_x_m"] == pytest.approx(1.1e-6) and placed["found"][0][
        "stage_y_m"
    ] == pytest.approx(2e-7)


def test_a_branch_that_the_inputs_rule_out_needs_none_of_its_roles():
    from workflow_server.core.walk_workflow import reachable, restored

    spec = {
        "nodes": {"a": {"read": "beam.blank"}, "b": {"act": "optics.focus"}, "c": {"step": "calculate"}},
        "edges": [
            ["start", "a"],
            {"from": "a", "when": "inputs.frame == 'camera'", "to": "b", "otherwise": "c"},
            ["b", "c"],
            ["c", "end"],
        ],
        "restore": ["optics.focus", "optics.fov"],
    }
    assert reachable(spec, {"frame": "scan"}) == {"a", "c"}
    assert reachable(spec, {"frame": "camera"}) == {"a", "b", "c"}
    assert reachable(spec, {}) == {"a", "b", "c"}
    assert restored(spec, {"frame": "scan"}) == ["optics.fov"]
    assert restored(spec, {"frame": "camera"}) == ["optics.focus", "optics.fov"]


def test_a_wrong_choice_shows_the_value_that_was_sent():
    with pytest.raises(ValueError, match=r"kind='min' must be one of"):
        check_value("kind", "min", {"type": "string", "choices": ["lowest", "highest"]})


def drafted(nodes: dict, edges: list) -> list[str]:
    return Workflow({"name": "t", "description": "A test.", "nodes": nodes, "edges": edges}).problems()


def test_a_reference_without_braces_is_refused():
    problems = drafted(
        {
            "here": {"read": "stage.move"},
            "sum": {"step": "calculate", "with": {"value": "here.z_m + 1e-6"}},
        },
        [["start", "here"], ["here", "sum"], ["sum", "end"]],
    )
    assert any("put it in braces: {here.z_m + 1e-6}" in problem for problem in problems), problems


def test_an_image_given_where_a_list_is_needed_is_refused():
    problems = drafted(
        {
            "photo": {"act": "acquire.image", "with": {"size": 64}},
            "focus": {
                "step": "tilt_focus",
                "with": {
                    "now_m": 0,
                    "low_m": -1e-6,
                    "high_m": 1e-6,
                    "shift_low": "{photo.image}",
                    "shift_high": [0, 0],
                    "tilt_rad": 0.01,
                },
            },
        },
        [["start", "photo"], ["photo", "focus"], ["focus", "end"]],
    )
    assert any("shift_low must be list, but {photo.image} gives an image" in p for p in problems), problems


def test_null_is_not_a_value_for_a_needed_input():
    problems = drafted(
        {"sum": {"step": "calculate", "with": {"value": None}}},
        [["start", "sum"], ["sum", "end"]],
    )
    assert any("calculate needs value" in problem for problem in problems), problems


def test_a_missing_input_says_what_was_given():
    from workflow_server.core.roles import check_args

    with pytest.raises(ValueError, match="needs stage_x_m, but it was given smallest_m"):
        check_args(
            "workflow w",
            {"smallest_m": 1e-8},
            {"smallest_m": {"type": "number"}, "stage_x_m": {"type": "number"}},
        )


def test_a_whole_node_given_where_a_list_is_needed_is_refused():
    problems = drafted(
        {
            "here": {"read": "stage.move"},
            "focus": {
                "step": "tilt_focus",
                "with": {
                    "now_m": 0,
                    "low_m": -1e-6,
                    "high_m": 1e-6,
                    "shift_low": "{here}",
                    "shift_high": [0, 0],
                    "tilt_rad": 0.01,
                },
            },
        },
        [["start", "here"], ["here", "focus"], ["focus", "end"]],
    )
    assert any("shift_low must be list, but {here} gives an object" in p for p in problems), problems


def test_a_list_too_short_for_its_step_is_refused_when_drafted():
    problems = drafted(
        {
            "here": {"read": "aperture.c2"},
            "zero": {
                "step": "zero_setting",
                "with": {"settings": ["{here.x_m}", "{here.y_m}"], "measured": ["{here.x_m}", "{here.y_m}"]},
            },
        },
        [["start", "here"], ["here", "zero"], ["zero", "end"]],
    )
    assert any("settings holds 2 items; it needs 3 or more" in p for p in problems), problems


def test_a_missing_key_in_a_step_says_what_is_missing():
    from workflow_server.core.walk_workflow import said_plainly

    assert said_plainly(KeyError("stage_m")).startswith("an object it was given has no key 'stage_m'")


def test_a_key_on_a_list_of_outputs_reads_every_item():

    tries = [{"x_m": 1.0, "quality": 9}, {"x_m": 2.0, "quality": 12}]
    assert evaluate("look.all.x_m", {"look": {"all": tries}}) == [1.0, 2.0]
    with pytest.raises(ValueError, match="has no 'y_m'"):
        evaluate("look.all.y_m", {"look": {"all": tries}})


def test_text_inside_a_list_is_refused_when_drafted():
    shifts = {"step": "image_shift", "with": {"before": "{look.image}", "after": "{look.image}"}}
    focus = {
        "step": "tilt_focus",
        "with": {
            "now_m": 0,
            "low_m": -1e-6,
            "high_m": 1e-6,
            "shift_low": ["{shift.x_m}", "0"],
            "shift_high": ["-{shift.x_m}", "{shift.y_m}"],
            "tilt_rad": 0.01,
        },
    }
    problems = drafted(
        {"look": {"act": "acquire.image"}, "shift": shifts, "focus": focus},
        [["start", "look"], ["look", "shift"], ["shift", "focus"], ["focus", "end"]],
    )
    assert any("shift_low[1] is the text '0'; write the number without quotes" in p for p in problems)
    assert any("shift_high[0] is the text '-{shift.x_m}'" in p and "{-shift.x_m}" in p for p in problems)


def test_an_output_not_made_yet_keeps_its_own_words():
    from workflow_server.core.expressions import NotReady
    from workflow_server.core.walk_workflow import said_plainly

    assert said_plainly(NotReady("save_stage has no output yet")) == "save_stage has no output yet"
