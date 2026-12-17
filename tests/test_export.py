"""The standalone skill files: their checks, that they run without the framework, and that they behave like the library."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
from conftest import workbench
from fake_autoscript import FakeMicroscope, install

from workflow_server.core.scope import DirectScope, plain
from workflow_server.export.challenge import TASKS, Task, find_particles_inputs, raster_count_inputs
from workflow_server.export.export import (
    assemble,
    check_skill,
    clean_rate,
    export,
    score,
    workflow_specs,
)
from workflow_server.library.library import Library

PARAMS: dict[Task, dict] = {
    Task.FIND_PARTICLES: {"size_nm": [20, 60], "aspect": [1.0, 1.6]},
    Task.RASTER_COUNT: {"region_nm": [-1000.0, -1000.0, 1000.0, 1000.0]},
}


def load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"skill_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def skills(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("skills")
    export(folder)
    return folder


def test_every_task_exports_and_passes_its_checks(skills: Path) -> None:
    for task in Task:
        text = (skills / f"{task}.py").read_text(encoding="utf-8")
        assert check_skill(text) == []
        assert "from ." not in text and "langgraph" not in text
    again, _ = assemble(Task.FIND_PARTICLES)
    assert again == (skills / "find_particles.py").read_text(encoding="utf-8")


def test_the_checks_catch_forbidden_code() -> None:
    bad = "import os\nimport langgraph\nSKILL = {}\ndef run(m):\n    eval('1')\n    m.service.autoscript.server.configuration.get_value('twin.metrics')\n"
    problems = check_skill(bad)
    for expected in (
        "imports os",
        "imports langgraph",
        "calls eval",
        "uses .get_value",
        "needs def run(microscope, **params)",
    ):
        assert expected in problems
    assert any("twin-only" in one for one in problems)
    sneaky = "SKILL = {}\ndef run(microscope, **params):\n    __builtins__['eval']('1')\n    getattr(importlib, 'import_module')('os')\n    return helper()\n"
    problems = check_skill(sneaky)
    for expected in (
        "uses __builtins__",
        "calls getattr",
        "uses helper, which the file does not define",
        "uses importlib, which the file does not define",
    ):
        assert expected in problems


def test_the_committed_skill_files_match_the_source() -> None:
    for task in Task:
        text, _ = assemble(task)
        assert (Path(__file__).parents[1] / "skills" / f"{task}.py").read_text(encoding="utf-8") == text, (
            f"run: workflow_server export skills ({task})"
        )


def test_particle_support_is_isolated(skills):
    manifest = json.loads((skills / "export.json").read_text(encoding="utf-8"))
    for task in Task:
        source = (skills / f"{task}.py").read_text(encoding="utf-8")
        particle = task == Task.FIND_PARTICLES
        for module in ("particle_scope", "particle_survey", "tem_camera"):
            assert (f"workflow_server/{module}.py" in manifest[task]["sources"]) == particle
        for helper in ("movement_factor", "camera_particles", "scan_metadata", "register_views"):
            assert (f"def {helper}(" in source) == particle
        assert ("acquire.tem_particles" in source) == particle


def test_workflows_with_agents_are_not_exported() -> None:
    library = workbench()
    with pytest.raises(ValueError, match="agent"):
        workflow_specs(library.workflow("focus_until_good"))
    library.close()


def test_the_boundary_converts_nanometres_and_refuses_unknown_parameters() -> None:
    given = find_particles_inputs({"size_nm": [20, 60], "aspect": [1, 2]})
    assert given == pytest.approx(
        {"smallest_m": 2e-8, "largest_m": 6e-8, "aspect_low": 1.0, "aspect_high": 2.0}
    )
    assert raster_count_inputs({"region_nm": [0, 0, 2000, 1000]}) == pytest.approx(
        {"x_m": 1e-6, "y_m": 5e-7, "width_m": 2e-6, "height_m": 1e-6}
    )
    with pytest.raises(ValueError, match="unknown parameters"):
        find_particles_inputs({"size_nm": [20, 60], "aspect": [1, 2], "seed": 3})
    with pytest.raises(ValueError, match="finite"):
        raster_count_inputs({"region_nm": [0, 0, float("nan"), 1]})
    with pytest.raises(ValueError, match="unknown parameters"):
        TASKS[Task.TEM_AUTOFOCUS].inputs({"defocus_nm": 3})


def test_a_skill_runs_with_the_framework_blocked(skills: Path) -> None:
    """In a fresh interpreter in which workflow_server, LangGraph and MCP cannot be imported."""
    code = f"""
import sys, importlib.abc, importlib.util
sys.path.insert(0, {str(Path(__file__).parent)!r})
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split('.')[0] in ('workflow_server', 'langgraph', 'langchain_core', 'mcp', 'fastmcp', 'httpx', 'ollama', 'openai'):
            raise ImportError('blocked ' + name)
sys.meta_path.insert(0, Block())
import pytest
import fake_autoscript
fake_autoscript.install(pytest.MonkeyPatch())
spec = importlib.util.spec_from_file_location('skill', {str(skills / "find_particles.py")!r})
skill = importlib.util.module_from_spec(spec)
spec.loader.exec_module(skill)
m = fake_autoscript.FakeMicroscope(5)
# The fake starts at 100 kx with a 0.2 um camera field. Use a field comparable to the survey.
m.optics.magnification.value = fake_autoscript.Step(5000)
out = skill.run(m, size_nm=[20, 60], aspect=[1.0, 1.6])
assert len(out['positions_nm']) > 3, out
assert out['outputs']['metadata']['survey_mode'] == 'TEM_STEM'
assert not [name for name in sys.modules if name.split('.')[0] in ('workflow_server', 'langgraph')]
print('ok', len(out['positions_nm']))
"""
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.startswith("ok")


def test_a_skill_refuses_a_microscope_that_is_not_a_simulator(
    skills: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install(monkeypatch)
    skill = load(skills / "tem_autofocus.py")
    with pytest.raises(Exception, match="known simulator"):
        skill.run(FakeMicroscope(1, version="Talos F200X 3.2"))


@pytest.mark.parametrize("task", list(Task))
def test_a_skill_makes_the_same_calls_as_the_library(
    task: Task, skills: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The LangGraph run and the exported file, each on its own fake with the same seed, must act alike call for call."""
    install(monkeypatch)
    boundary = TASKS[task]
    library = workbench()
    graph_scope = FakeMicroscope(7)
    inputs = boundary.inputs(PARAMS.get(task, {}))
    if task == Task.FIND_PARTICLES:
        inputs["mode"] = "TEM_STEM"
    record = library.workflow(boundary.workflow).run(DirectScope(graph_scope), inputs)
    library.close()
    file_scope = FakeMicroscope(7)
    skill = load(skills / f"{task}.py")
    try:
        got, error = skill.run(file_scope, **PARAMS.get(task, {})), ""
    except RuntimeError as problem:
        got, error = None, str(problem)
    assert len(graph_scope.log) > 5
    assert file_scope.log == graph_scope.log
    if record["status"] == "done":
        assert error == ""
        assert got["outputs"] == plain(record["outputs"])
        assert {
            key: value for key, value in got.items() if key not in ("outputs", "seconds", "role_calls")
        } == boundary.result(record["outputs"])
    else:
        assert error == f"{boundary.workflow} {record['status']}: {record['error']}"


def test_one_workflow_can_use_tem_and_stem(monkeypatch: pytest.MonkeyPatch) -> None:
    """Camera, scan, camera, scan: the microscope changes mode by itself, each mode keeps its light, and the run ends in the mode it began in."""
    install(monkeypatch)
    library, microscope = workbench(), FakeMicroscope(7)
    library.create(
        {
            "name": "both",
            "description": "Images in both modes.",
            "restore": ["optics.intensity"],
            "nodes": {
                "tem_light": {"act": "optics.intensity", "with": {"intensity": 0.6}},
                "photo": {"act": "acquire.image", "with": {"size": 64}},
                "scan": {"act": "acquire.scan", "with": {"size": 64}},
                "stem_light": {"act": "optics.intensity", "with": {"intensity": 0.2}},
                "photo_2": {"act": "acquire.image", "with": {"size": 64}},
                "in_tem": {"read": "optics.intensity"},
                "scan_2": {"act": "acquire.scan", "with": {"size": 64}},
                "in_stem": {"read": "optics.intensity"},
            },
            "edges": [
                ["start", "tem_light"],
                ["tem_light", "photo"],
                ["photo", "scan"],
                ["scan", "stem_light"],
                ["stem_light", "photo_2"],
                ["photo_2", "in_tem"],
                ["in_tem", "scan_2"],
                ["scan_2", "in_stem"],
                ["in_stem", "end"],
            ],
            "outputs": {"tem": "{in_tem.intensity}", "stem": "{in_stem.intensity}"},
        }
    )
    record = library.workflow("both").run(DirectScope(microscope))
    assert record["status"] == "done" and record["outputs"] == {"tem": 0.6, "stem": 0.2}, record["error"]
    assert [entry[0] for entry in microscope.log if entry[0] in ("camera", "scan")] == [
        "camera",
        "scan",
        "camera",
        "scan",
    ]
    assert microscope.optics.optical_mode.name == "TEM" and microscope.optics.intensity == 0.5
    library.close()


def test_a_workflow_that_was_never_saved_scores_zero() -> None:
    got = score(Task.TEM_AUTOFOCUS, Library(":memory:"), "never_saved", "no challenges needed")
    assert got["clean_success_rate"] == 0.0 and got["problems"][0].startswith(
        "there is no workflow 'never_saved'"
    )


def test_a_pass_with_a_skill_error_is_not_clean() -> None:
    runs = [
        {"ok": True, "error": None},
        {"ok": True, "error": "RuntimeError('check_focus')"},
        {"ok": False, "error": None},
    ]
    assert clean_rate(runs) == pytest.approx(1 / 3) and clean_rate([]) == 0.0


def test_reading_a_stem_setting_to_put_back_leaves_the_mode_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """The run reads beam.place and optics.fov before its first node; that read must not leave a TEM workflow in STEM mode."""
    install(monkeypatch)
    library, microscope = workbench(), FakeMicroscope(7)
    library.create(
        {
            "name": "focus_only",
            "description": "Sets the focus.",
            "restore": ["beam.place", "optics.fov"],
            "nodes": {"focus": {"act": "optics.focus", "with": {"defocus_m": 1e-6}}},
            "edges": [["start", "focus"], ["focus", "end"]],
        }
    )
    record = library.workflow("focus_only").run(DirectScope(microscope))
    assert record["status"] == "done", record["error"]
    mode = "OpticalMode.TEM"
    for entry in microscope.log:
        if entry[:2] == ("set", "optics.optical_mode"):
            mode = entry[2]
        if entry[:2] == ("set", "optics.focusing.tem.defocus") and entry[2] == 1e-6:
            assert mode == "OpticalMode.TEM", "the focus was set in STEM mode"
            break
    else:
        pytest.fail("the focus was never set")
    library.close()


def test_export_tracks_one_frame_per_call_with_no_stage_moves(skills, monkeypatch):
    import numpy as np
    from fake_autoscript import Frame

    install(monkeypatch)
    skill = load(skills / "find_particles.py")
    microscope = FakeMicroscope(12)
    pitch = 6.18e-6 / 2048
    signal = np.random.default_rng(40).uniform(200, 500, (256, 256))
    images = iter([signal, np.roll(signal, -8, axis=1)])
    calls = []

    def scan(*args):
        calls.append("scan")
        return Frame(next(images), pitch)

    def forbid_move(*args):
        pytest.fail("Tracking must not move the stage")

    microscope.acquisition.acquire_stem_image = scan
    microscope.specimen.stage.absolute_move = forbid_move
    params = dict(size_nm=[20, 60], aspect=[1.0, 1.6])
    first = skill.track(microscope, **params)
    assert first["factor"] is None and calls == ["scan"]
    reference = dict(first["reference"], centre_m=[1e-6, -2e-6])
    microscope.specimen.stage.position.x = 10 * pitch
    second = skill.track(microscope, reference, **params)
    assert calls == ["scan", "scan"]
    assert second["factor"] == pytest.approx(0.8, abs=0.01)
    assert second["centre_m"] == pytest.approx([1e-6 + 8 * pitch, -2e-6], abs=0.1 * pitch)


def test_any_workflow_that_uses_a_particle_step_exports_the_particle_modules() -> None:
    from workflow_server.export.export import uses_particle_modules

    plain = {"w": {"nodes": {"sum": {"step": "calculate", "with": {"value": 1}}}}}
    moved = {"w": {"nodes": {"move": {"step": "movement_factor", "with": {}}}}}
    assert not uses_particle_modules(plain) and uses_particle_modules(moved)


def test_a_skill_file_runs_the_nodes_in_the_listed_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The listed order fills in the edges an author leaves out, so the export must keep it. Sorted node names put
    'answer' first here, before the read it needs."""
    install(monkeypatch)
    library = workbench()
    library.create(
        {
            "name": "agent_tem_autofocus",
            "description": "Read the focus, then report it.",
            "nodes": {
                "zoom": {"act": "optics.magnification", "with": {"magnification": 46000}},
                "focus": {"read": "optics.focus"},
                "answer": {"step": "calculate", "with": {"value": "{focus.defocus_m}"}},
            },
            "edges": [["zoom", "focus"], ["focus", "answer"]],
            "outputs": {"defocus_m": "{answer.value}"},
        }
    )
    text, _ = assemble(Task.TEM_AUTOFOCUS, library, "agent_tem_autofocus")
    library.close()
    path = tmp_path / "tem_autofocus.py"
    path.write_text(text, encoding="utf-8")
    skill = load(path)
    got = skill.run(FakeMicroscope(3))
    assert "defocus_m" in got["outputs"], got
    assert list(skill.WORKFLOWS["agent_tem_autofocus"]["nodes"]) == ["zoom", "focus", "answer"]
