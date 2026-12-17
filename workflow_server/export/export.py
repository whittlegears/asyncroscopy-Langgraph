"""Export a library workflow as one standalone skill file for challenge 3.13.

A skill file may use only AutoScript, numpy, scipy and scikit-image (MLM3_Challenges/skill_factory/README.md).
It is put together from the source of MODULES copied unchanged (without relative imports and DROPPED functions),
the JSON of the workflows, and the task's conversion functions from challenge.py. Only find_particles also copies PARTICLE_MODULES. Nothing is rewritten by a model.
Do not edit the files in skills/: change the source and export again.
"""

import ast
import builtins
import hashlib
import inspect
import json
import re
import symtable
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from ..core import steps as step_module
from ..core.particle_scope import survey_ports
from ..graph.graph import Agent, Entry
from ..library.library import Drafts, Library
from .challenge import TASKS, Task, TaskBoundary

PACKAGE = Path(__file__).parents[1] / "core"
MODULES = ("roles", "expressions", "steps", "scope", "walk_workflow")
PARTICLE_MODULES = ("particle_survey", "tem_camera", "particle_scope")
DROPPED = {"scope": {"connect"}, "particle_scope": {"scope_for_workflow"}}
ALLOWED_IMPORTS = {
    "ast",
    "dataclasses",
    "enum",
    "importlib",
    "json",
    "math",
    "operator",
    "threading",
    "time",
    "typing",
    "uuid",
    "numpy",
    "scipy",
    "skimage",
}
VENDOR = "autoscript_tem_microscope_client"
FORBIDDEN_CALLS = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
}
TWIN_CALL = re.compile(r"\btwin\.[a-z_]")
FORBIDDEN_ATTRIBUTES = {
    "get_value",
    "set_value",
    "system",
    "popen",
    "urlopen",
    "socket",
    "connect",
    "__builtins__",
    "__globals__",
    "__subclasses__",
    "__code__",
    "__dict__",
    "__import__",
}


@dataclass(frozen=True)
class ModulePart:
    """One core module ready to copy into a skill file: its body, imports, the names it needs and the names it defines."""

    name: str
    hash: str
    body: str
    imports: tuple[str, ...]
    needs: tuple[str, ...]
    defines: tuple[str, ...]


@dataclass(frozen=True)
class ExportReport:
    """What went into one skill file, with the hashes of its sources."""

    task: Task
    workflow: str
    workflow_hash: str
    workflows: tuple[str, ...]
    sources: dict[str, str]
    export_hash: str


def sha256(text: str) -> str:
    """The SHA-256 of text, in hex."""
    return hashlib.sha256(text.encode()).hexdigest()


def top_names(tree: ast.Module) -> list[str]:
    """The names that a module defines at its top level."""
    names = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                names += [one.id for one in ast.walk(target) if isinstance(one, ast.Name)]
    return names


def import_roots(node: ast.Import | ast.ImportFrom) -> list[str]:
    """The top-level packages that an import statement imports."""
    if isinstance(node, ast.Import):
        return [alias.name.split(".")[0] for alias in node.names]
    return [(node.module or "").split(".")[0]]


def flatten(name: str) -> ModulePart:
    """One module's source with its relative imports and dropped functions left out."""
    text = (PACKAGE / f"{name}.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    lines = text.splitlines()
    keep: list[str] = []
    imports: list[str] = []
    needs: list[str] = []
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.ImportFrom) and node.level:
            if node.module is None or any(alias.asname for alias in node.names):
                raise ValueError(
                    f"{name}.py: write relative imports as 'from .module import name', without 'as'"
                )
            needs += [alias.name for alias in node.names]
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bad = [root for root in import_roots(node) if root not in ALLOWED_IMPORTS]
            if bad:
                raise ValueError(f"{name}.py imports {', '.join(bad)}, which a skill file may not use")
            imports.append(ast.unparse(node))
        elif index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        elif not (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in DROPPED.get(name, ())):
            first = min([node.lineno, *(one.lineno for one in getattr(node, "decorator_list", []))])
            keep.append("\n".join(lines[first - 1 : node.end_lineno]))
    body = "\n\n\n".join(keep)
    return ModulePart(
        name, sha256(text), body, tuple(imports), tuple(needs), tuple(top_names(ast.parse(body)))
    )


def workflow_specs(workflow: Entry) -> dict[str, dict]:
    """The specs of the workflow and every workflow it uses. Raises ValueError for an agent or a tool node."""
    specs = {}
    for one in workflow.tree():
        if isinstance(one, Agent):
            raise ValueError(f"{workflow.name} uses the agent {one.name}; a skill file runs without a model")
        if one.own_tools():
            raise ValueError(
                f"{workflow.name} uses the tools {', '.join(sorted(one.own_tools()))}; a skill file can only use AutoScript"
            )
        specs[one.name] = one.spec
    return specs


def joined(parts: list[ModulePart], extra: list[str]) -> list[str]:
    """The import lines of all parts, after checking the order of the parts and that no name is defined twice."""
    defined: dict[str, str] = {}
    imports: list[str] = []
    for part in parts:
        for need in part.needs:
            if need not in defined:
                raise ValueError(f"{part.name}.py imports {need}, which no module before it defines")
        for name in part.defines:
            if name in defined:
                raise ValueError(f"{part.name}.py and {defined[name]}.py both define {name}")
            defined[name] = part.name
        imports += [line for line in part.imports if line not in imports]
    for name in extra:
        if name in defined:
            raise ValueError(f"the skill's own name {name} is already defined by {defined[name]}.py")
    return imports


def uses_particle_modules(specs: dict[str, dict[str, Any]]) -> bool:
    """Whether a workflow needs the particle modules: it uses one of their steps, their camera survey or a survey scan."""
    for spec in specs.values():
        for node in (spec.get("nodes") or {}).values():
            step = step_module.steps.get(node.get("step", ""))
            if step and step.work.__module__.rsplit(".", 1)[-1] in PARTICLE_MODULES:
                return True
            if node.get("act") == "acquire.tem_particles" or survey_ports(node):
                return True
    return False


PARTICLE_FUNCTIONS = """def camera_only(microscope, **params):
    '''Camera-only EDMORE experiment with X, Y and nominal return commands.'''
    outputs = ParticleScope(microscope).act("acquire.tem_particles", **find_particles_inputs(params))
    return {**find_particles_result(outputs), "outputs": outputs}


def track(microscope, reference=None, *, mode=None, turn=None, **params):
    '''One scan. Pass the previous raw reference or a calibrated overlapping reference.'''
    inputs = find_particles_inputs(params)
    inputs["reference"] = reference
    if mode is not None:
        inputs["mode"] = mode
    if turn is not None:
        inputs["turn"] = turn
    record = run_particle_spec(WORKFLOWS, WORKFLOW, ParticleScope(microscope), inputs)
    if record["status"] != RunStatus.DONE:
        raise RuntimeError(record["error"])
    out = record["outputs"]
    local = [[(p["stage_x_m"] - out["origin_m"][0]) * 1e9, (p["stage_y_m"] - out["origin_m"][1]) * 1e9]
             for p in out["found"]]
    return {**find_particles_result(out), "local_positions_nm": local, **out}


def retrace(microscope, reference, *, tolerance_nm=10, max_corrections=3, **params):
    # Explicit opt-in return to a saved EDMORE reference, with image verification.
    scope = ParticleScope(microscope)
    target = np.array(reference["stage_m"], float)
    errors = []
    for attempt in range(max_corrections + 1):
        scope.act("stage.move", x_m=float(target[0]), y_m=float(target[1]))
        result = track(microscope, reference, **params)
        delta = np.array(result["travel_m"])
        errors.append(math.hypot(*delta) * 1e9)
        if errors[-1] <= tolerance_nm:
            break
        target = np.array(result["reference"]["stage_m"]) - delta
    return {"verified": errors[-1] <= tolerance_nm, "errors_nm": errors, "result": result}
"""


def read_workflow(name: str, library: Library | None) -> tuple[Entry, dict[str, dict], str]:
    """The checked workflow, its specs and its hash. Without a library, the shipped workflows are read."""
    book = library or Drafts(Library(":memory:", seed=False), shipped=True)
    try:
        workflow = book.workflow(name).check()
        return workflow, workflow_specs(workflow), workflow.hash()
    finally:
        if library is None:
            book.close()
            book.library.close()


def file_header(task: Task, workflow: str, workflow_hash: str, sources: dict[str, str]) -> str:
    """The docstring at the top of a skill file, with the hashes of its sources."""
    return (
        f'"""Skill {task} for challenge 3.13, exported from the workflow_server workflow {workflow}.\n\n'
        "Generated by workflow_server.export. Do not edit: change the workflow or the workflow_server source and export again.\n"
        f"Workflow hash: {workflow_hash}\n"
        + "".join(f"{path}: {digest}\n" for path, digest in sources.items())
        + '"""'
    )


def run_function(boundary: TaskBoundary, particle: bool, paired: bool) -> str:
    """The skill's run function, which the scorer calls."""
    runner = "run_particle_spec" if particle else "run_spec"
    adapter = "ParticleScope" if particle else "DirectScope"
    survey_default = '    inputs["mode"] = "TEM_STEM"\n' if paired else ""
    return (
        "def run(microscope: Any, **params: Any) -> dict[str, Any]:\n"
        f"    inputs = {boundary.inputs.__name__}(params)\n"
        f"{survey_default}"
        f"    record = {runner}(WORKFLOWS, WORKFLOW, {adapter}(microscope), inputs)\n"
        '    if record["status"] != RunStatus.DONE:\n'
        "        raise RuntimeError(f\"{WORKFLOW} {record['status']}: {record['error']}\")\n"
        f'    return {{**{boundary.result.__name__}(record["outputs"]), "outputs": plain(record["outputs"]),\n'
        '            "seconds": record["seconds"], "role_calls": record["role_calls"]}\n'
    )


def source_hashes(parts: list[ModulePart]) -> dict[str, str]:
    """The SHA-256 of each copied module and of challenge.py, by path."""
    sources = {f"workflow_server/{part.name}.py": part.hash for part in parts}
    sources["workflow_server/challenge.py"] = sha256(
        (Path(__file__).parent / "challenge.py").read_text(encoding="utf-8")
    )
    return sources


def assemble(task: Task, library: Library | None = None, workflow_name: str = "") -> tuple[str, ExportReport]:
    """The text of the skill file for task, and a report of what went into it. workflow_name replaces the task's own workflow."""
    task = Task(task)
    boundary = replace(TASKS[task], workflow=workflow_name) if workflow_name else TASKS[task]
    workflow, specs, workflow_hash = read_workflow(boundary.workflow, library)
    particle = uses_particle_modules(specs)
    parts = [flatten(name) for name in (MODULES + PARTICLE_MODULES if particle else MODULES)]
    mode = specs[boundary.workflow].get("inputs", {}).get("mode", {})
    paired = (
        particle
        and boundary.workflow == "find_particles"
        and set(mode.get("choices", [])) == {"TEM_STEM", "STEM"}
    )
    functions = list(dict.fromkeys([*boundary.helpers, boundary.inputs, boundary.result]))
    edges = "\n\n\n".join(inspect.getsource(function).rstrip() for function in functions)
    imports = joined(
        parts, [function.__name__ for function in functions] + ["SKILL", "WORKFLOWS", "WORKFLOW", "run"]
    )
    skill = {
        "name": task.value,
        "task": task.value,
        "instrument": "TEM",
        "description": boundary.description,
        "parameters": boundary.parameters,
        "workflow": boundary.workflow,
        "workflow_hash": workflow_hash,
    }
    sources = source_hashes(parts)
    chunks = [file_header(task, boundary.workflow, workflow_hash, sources), "\n".join(imports)]
    chunks += [f"# ---- workflow_server/{part.name}.py ----\n\n{part.body}" for part in parts]
    chunks.append(
        f"# ---- the workflow ----\n\nWORKFLOW = {boundary.workflow!r}\nWORKFLOWS = json.loads({json.dumps(specs)!r})"
    )
    chunks.append(f"# ---- workflow_server/challenge.py ----\n\n{edges}")
    chunks.append(f"SKILL = {skill!r}\n\n\n" + run_function(boundary, particle, paired))
    if (
        task == Task.FIND_PARTICLES
        and boundary.workflow == "find_particles"
        and "reference" in workflow.inputs
    ):
        chunks.append(PARTICLE_FUNCTIONS)
    text = "\n\n\n".join(chunks)
    problems = check_skill(text)
    if problems:
        raise ValueError(f"the exported {task} fails its checks: " + "; ".join(problems))
    return text, ExportReport(
        task, boundary.workflow, workflow_hash, tuple(sorted(specs)), sources, sha256(text)
    )


def undefined_names(text: str) -> set[str]:
    """Names a function in text reads as globals that the module does not define, import or get from builtins."""
    table = symtable.symtable(text, "skill", "exec")
    known = (
        {symbol.get_name() for symbol in table.get_symbols() if symbol.is_assigned() or symbol.is_imported()}
        | set(dir(builtins))
        | {"__builtins__", "__name__", "__file__"}
    )
    missing: set[str] = set()
    tables = list(table.get_children())
    while tables:
        one = tables.pop()
        tables += one.get_children()
        missing |= {
            symbol.get_name() for symbol in one.get_symbols() if symbol.is_global() and symbol.is_referenced()
        } - known
    return missing


def check_skill(text: str) -> list[str]:
    """Static checks of a skill file. They are one gate, not a sandbox."""
    tree = ast.parse(text)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.level:
                bad.append("a relative import is left")
            bad += [f"imports {root}" for root in import_roots(node) if root not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.Call):
            bad += call_problems(node)
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRIBUTES:
            bad.append(f"uses .{node.attr}")
        elif isinstance(node, ast.Name) and node.id == "__builtins__":
            bad.append("uses __builtins__")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and TWIN_CALL.search(node.value):
            bad.append(f"names a twin-only call: {node.value[:60]!r}")
    run = next((one for one in tree.body if isinstance(one, ast.FunctionDef) and one.name == "run"), None)
    if run is None or [a.arg for a in run.args.args] != ["microscope"] or run.args.kwarg is None:
        bad.append("needs def run(microscope, **params)")
    if not any(
        isinstance(one, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SKILL" for t in one.targets)
        for one in tree.body
    ):
        bad.append("needs SKILL")
    bad += [f"uses {name}, which the file does not define" for name in undefined_names(text)]
    return sorted(set(bad))


def call_problems(node: ast.Call) -> list[str]:
    """What check_skill refuses in one call: a forbidden function, a module named at run time, or pickles."""
    bad = []
    called = (
        node.func.id
        if isinstance(node.func, ast.Name)
        else node.func.attr
        if isinstance(node.func, ast.Attribute)
        else ""
    )
    fixed_name = (
        called in ("getattr", "setattr")
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
        and not node.args[1].value.startswith("_")
        and node.args[1].value not in FORBIDDEN_ATTRIBUTES | {"import_module"}
    )
    graph_compile = called == "compile" and isinstance(node.func, ast.Attribute)
    if called in FORBIDDEN_CALLS and not fixed_name and not graph_compile:
        bad.append(f"calls {called}")
    if called == "import_module" and not (
        node.args
        and isinstance(node.args[0], ast.Constant)
        and str(node.args[0].value).startswith(VENDOR + ".")
    ):
        bad.append("imports a module by a name that is not a constant AutoScript module")
    if any(word.arg == "allow_pickle" for word in node.keywords):
        bad.append("loads pickles")
    return bad


def skill_path(folder: str | Path, task: Task) -> Path:
    """Where export writes the task's file. The scorer reads only the files directly in the folder it is given."""
    return Path(folder) / f"{task}.py"


def export(
    folder: str | Path = "skills",
    tasks: list[Task] | None = None,
    library: Library | None = None,
) -> list[ExportReport]:
    """Write one skill file per task into folder, and export.json with the hashes."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    reports = []
    for task in tasks or list(Task):
        text, report = assemble(task, library)
        skill_path(folder, task).write_text(text, encoding="utf-8", newline="\n")
        reports.append(report)
    index = folder / "export.json"
    known = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}
    known.update({str(report.task): asdict(report) for report in reports})
    index.write_text(json.dumps(known, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return reports


def score(
    task: Task,
    library: Library,
    name: str,
    challenges: str | Path,
    port: int = 7524,
    seeds: Sequence[int] = range(1, 4),
) -> dict:
    """Export workflow name as the task's skill file and score it with the organisers' scorer on the twin at port.

    challenges is the MLM3_Challenges folder. The scorer passes a seed by the end state alone;
    clean_success_rate also needs the skill to finish without an error."""
    if any(seed >= 101 for seed in seeds):
        raise ValueError("seeds 101-105 are the holdout; score candidates on the development seeds")
    try:
        text, report = assemble(task, library, name)
    except (KeyError, ValueError) as problem:
        return {
            "score": 0.0,
            "success_rate": 0.0,
            "clean_success_rate": 0.0,
            "problems": [str(problem.args[0]) if problem.args else repr(problem)],
        }
    folder = Path(tempfile.mkdtemp(prefix="skill_"))
    (folder / f"{task}.py").write_text(text, encoding="utf-8", newline="\n")
    if str(challenges) not in sys.path:
        sys.path.insert(0, str(challenges))
    from mlm3 import skills

    got = skills.evaluate(str(folder), seeds, [str(task)], port)["tasks"][str(task)]
    return {
        **got,
        "clean_success_rate": clean_rate(got.get("runs") or []),
        "export_hash": report.export_hash,
        "file": str(folder / f"{task}.py"),
    }


def clean_rate(runs: list[dict]) -> float:
    """The share of runs that passed and in which the skill raised no error."""
    return sum(bool(run.get("ok")) and not run.get("error") for run in runs) / len(runs) if runs else 0.0
