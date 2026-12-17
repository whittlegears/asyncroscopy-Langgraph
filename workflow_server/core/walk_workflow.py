"""Run a workflow from its JSON, without LangGraph.

Runner holds what every run does: time limits, stops, node calls and their checks, the trace, and putting settings
back; graph.Job extends it. Exported skill files copy this module whole, so it may import only the standard library
and roles, expressions, steps and scope.
"""

import math
import time
import uuid
from typing import Any, Callable, Iterator, TypedDict

from .expressions import Names, NotReady, evaluate, fill, is_expression
from .roles import NodeKind, Rules, ScopeError, Stopped, TextEnum, check_args, roles
from .scope import Scope, plain
from .steps import steps

Spec = dict[str, Any]
START, END = "start", "end"
EDGE_KEYS = ("from", "to", "when", "otherwise", "max_visits")


class RunStatus(TextEnum):
    """Where a run stands, or how it ended."""

    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    STOPPED = "stopped"
    REFUSED = "refused"


Edge = TypedDict(
    "Edge", {"from": str, "to": str, "when": str | None, "otherwise": str | None, "max_visits": int | None}
)


class TraceEntry(TypedDict, total=False):
    """One visit to a node: what it was given, what it gave, and how long it took."""

    node: str
    visit: int
    given: Any
    gave: Any
    error: str
    seconds: float


class RunRecord(TypedDict, total=False):
    """What a run did, from its inputs to its outputs, with the trace of every node."""

    run_id: str
    workflow: str
    hash: str
    backend: str
    bench: str
    inputs: Names
    status: RunStatus
    outputs: Names
    error: str
    started: float
    seconds: float
    role_calls: int
    trace: list[TraceEntry]


def kind_of(node: Spec) -> NodeKind:
    """What the node does, from the first kind key it has."""
    return next(kind for kind in NodeKind if kind in node)


def edge_routes(edges: list) -> Iterator[Edge]:
    """Every edge as an Edge dict. A pair [a, b] becomes an edge from a to b without a condition."""
    for edge in edges:
        if isinstance(edge, dict):
            yield {key: edge.get(key) for key in EDGE_KEYS}
        else:
            yield {"from": edge[0], "to": edge[1], "when": None, "otherwise": None, "max_visits": None}


def edge_start(edge: Any) -> Any:
    """Where an edge leaves from, or None when it has no shape the check would take."""
    if isinstance(edge, list) and len(edge) == 2:
        return edge[0]
    return edge.get("from") if isinstance(edge, dict) else None


def in_order(spec: Spec) -> list:
    """The edges of a workflow with the listed order filled in: start goes to the first node, and a node that no edge
    leaves goes to the next node, the last one to end. A spec keeps only the edges its author wrote."""
    edges, nodes = spec.get("edges") or [], spec.get("nodes")
    if not isinstance(edges, list) or not isinstance(nodes, dict):
        return edges
    leaving = {edge_start(edge) for edge in edges}
    names = list(nodes)
    filled = [] if START in leaving or not names else [[START, names[0]]]
    filled += edges
    for place, name in enumerate(names):
        if name not in leaving:
            filled.append([name, names[place + 1] if place + 1 < len(names) else END])
    return filled


def same_spec(old: Spec, new: Spec) -> bool:
    """Whether two specs are the same workflow. Dict equality misses the node order, which sets the run order."""
    return old == new and list(old.get("nodes") or {}) == list(new.get("nodes") or {})


def edge_condition(edge: Edge) -> str | None:
    """The condition of edge without its braces, or None."""
    return edge["when"][1:-1] if is_expression(edge["when"]) else edge["when"]


def next_node(edge: Edge, names: Names) -> str:
    """Where edge leads now. Refuse a node that has used up the visits the edge allows."""
    to = edge["to"] if edge["when"] is None or evaluate(edge_condition(edge), names) else edge["otherwise"]
    if edge["max_visits"] is not None and to != END and names["visits"][to] >= edge["max_visits"]:
        raise ScopeError(
            f"{to} already ran {edge['max_visits']} times, the limit on the edge from {edge['from']}"
        )
    return to


def ways(edge: Edge, inputs: Names) -> list[str]:
    """Where an edge can lead. A condition on the inputs alone picks one way; a condition on outputs leaves both open."""
    if edge["when"] is None:
        return [edge["to"]]
    try:
        chosen = evaluate(edge_condition(edge), {"inputs": inputs})
    except Exception:
        return [to for to in (edge["to"], edge["otherwise"]) if to]
    return [to for to in [edge["to"] if chosen else edge["otherwise"]] if to]


def reachable(spec: Spec, inputs: Names) -> set[str]:
    """The nodes a run with these inputs can reach. A branch that the inputs rule out needs none of its roles."""
    leaving: dict[str, list[Edge]] = {}
    for edge in edge_routes(in_order(spec)):
        leaving.setdefault(edge["from"], []).append(edge)
    seen, todo = set(), [START]
    while todo:
        for edge in leaving.get(todo.pop(), []):
            for to in ways(edge, inputs):
                if to not in seen:
                    seen.add(to)
                    todo.append(to)
    return seen - {END}


def restored(spec: Spec, inputs: Names) -> list[str]:
    """The roles of restore that a run with these inputs can change: those a reachable node uses, or that no node names."""
    nodes = spec.get("nodes") or {}
    near = reachable(spec, inputs)
    named = {
        node[kind]: name
        for name, node in nodes.items()
        for kind in (NodeKind.ACT, NodeKind.READ)
        if kind in node
    }
    used = {
        node[kind]
        for name, node in nodes.items()
        if name in near
        for kind in (NodeKind.ACT, NodeKind.READ)
        if kind in node
    }
    return [role for role in spec.get("restore") or [] if role in used or role not in named]


def step_limit(spec: Spec) -> int:
    """The most node visits a run of spec may take before it counts as stuck."""
    return 10 + len(spec["nodes"]) * (
        2 + sum(edge["max_visits"] or 0 for edge in edge_routes(in_order(spec)))
    )


def base_ports(node: Spec) -> tuple[Rules, Rules] | None:
    """The inputs and outputs of a role or step node; None for the kinds a runner defines itself."""
    kind = kind_of(node)
    if kind is NodeKind.ACT:
        return roles[node[kind]].sets, roles[node[kind]].outputs(False)
    if kind is NodeKind.READ:
        return {}, roles[node[kind]].outputs(True)
    if kind is NodeKind.STEP:
        return steps[node[kind]].inputs, steps[node[kind]].outputs
    return None


def is_setting(value: Any) -> bool:
    """Whether value is small enough to keep in the used output: a plain value or a short list of numbers."""
    return (
        value is None
        or isinstance(value, (bool, int, float, str))
        or (
            isinstance(value, (list, tuple))
            and len(value) <= 20
            and all(isinstance(one, (int, float)) for one in value)
        )
    )


def check_outputs(gives: Rules, got: Names) -> None:
    """Refuse outputs that miss a key of gives, or a number output that is not finite."""
    missing = sorted(set(gives) - set(got))
    if missing:
        raise ScopeError(f"it did not return {', '.join(missing)}")
    for key, rule in gives.items():
        value = got[key]
        if (
            rule.get("type") in ("number", "integer")
            and isinstance(value, float)
            and not math.isfinite(value)
        ):
            raise ScopeError(f"it gave {key} = {value}, which is not a finite number")


def said_plainly(problem: Exception) -> str:
    """The error in words a model can act on. A KeyError on its own says only the missing key.
    NotReady, an output that a node has not made yet, already says so in words."""
    if isinstance(problem, NotReady) and problem.args:
        return str(problem.args[0])
    if isinstance(problem, KeyError) and problem.args:
        return f"an object it was given has no key {problem.args[0]!r}; read the outputs of the node that made it"
    return str(problem)


class Runner:
    """One run. Subclasses change ports and nested to support more kinds of node."""

    def __init__(self, scope: Scope, max_seconds: float, specs: dict[str, Spec] | None = None) -> None:
        self.scope = scope
        self.specs = specs or {}
        self.deadline = time.perf_counter() + max_seconds
        self.trace: list[TraceEntry] = []
        self.path: list[str] = []
        self.unrestored: list[str] = []

    def left(self) -> float:
        """The seconds the run has left. Raise when it was stopped or has no time left."""
        if self.scope.stop_flag.is_set():
            raise Stopped("the run was stopped")
        left = self.deadline - time.perf_counter()
        if left <= 0:
            raise ScopeError("the run used up its time limit (max_seconds)")
        return left

    def pause(self, seconds: float) -> None:
        """Wait seconds, unless the run is stopped first or the wait would pass the time limit."""
        if seconds > self.left():
            raise ScopeError(f"waiting {seconds:g} s would pass the time limit of the run (max_seconds)")
        if self.scope.stop_flag.wait(seconds):
            raise Stopped("the run was stopped")

    def report(self, entry: TraceEntry) -> None:
        """Tell a watcher about a trace entry. A subclass can send it on."""
        pass

    def logged(self, entry: TraceEntry, work: Callable[[TraceEntry], Names]) -> Names:
        """Run work and add entry to the trace, with its outputs or its error and its time."""
        started = time.perf_counter()
        try:
            got = work(entry)
            entry["gave"] = plain(got)
            return got
        except Stopped as problem:
            entry["error"] = str(problem)
            raise
        except Exception as problem:
            said = said_plainly(problem)
            entry["error"] = said
            raise ScopeError(
                said if said.startswith("node ") else f"node {entry['node']}: {said}"
            ) from problem
        finally:
            entry["seconds"] = round(time.perf_counter() - started, 3)
            self.trace.append(entry)
            self.report(entry)

    def ports(self, owner: Any, node: Spec) -> tuple[Rules, Rules]:
        """The inputs and outputs of a node of owner, the workflow it is in."""
        known = base_ports(node)
        if known:
            return known
        if NodeKind.WORKFLOW in node:
            child = self.specs[node[NodeKind.WORKFLOW]]
            return child.get("inputs") or {}, {name: {"type": "any"} for name in child.get("outputs") or {}}
        raise ScopeError(f"this runner runs only act, read, step and workflow nodes, not {kind_of(node)}")

    def nested(self, owner: Any, name: str, node: Spec, args: Names) -> Names:
        """Run a node that is not a role or a step."""
        return self.inside(name, self.specs[node[NodeKind.WORKFLOW]], args)

    def inside(self, name: str, one: Any, args: Names) -> Names:
        """Run one, a nested workflow, as the node name."""
        self.path.append(name)
        try:
            return self.enter(one, args)
        finally:
            self.path.pop()

    def call(self, owner: Any, name: str, node: Spec, args: Names) -> Names:
        """Do what the node does with its checked args."""
        kind = kind_of(node)
        if kind is NodeKind.ACT:
            return self.scope.act(node[kind], **args)
        if kind is NodeKind.READ:
            return self.scope.read(node[kind])
        if kind is NodeKind.STEP:
            if node[kind] == "wait":
                return steps["wait"].work(**args, pause=self.pause)
            return steps[node[kind]].run(args)
        return self.nested(owner, name, node, args)

    def run_node(self, owner: Any, name: str, node: Spec, names: Names) -> tuple[Names, int]:
        """Run one node with names, the values it can refer to. Returns its outputs and its visit count."""
        self.left()
        label = "/".join([*self.path, name])
        visit = names["visits"][name] + 1
        taken: Names = {}

        def work(entry: TraceEntry) -> Names:
            """Fill in the inputs, call the node, and check its outputs."""
            given = fill(node.get("with") or {}, names)
            entry["given"] = plain(given)
            takes, gives = self.ports(owner, node)
            taken.update(check_args(f"node {label}", given, takes))
            got = self.call(owner, name, node, taken)
            check_outputs(gives, got)
            return got

        got = self.logged({"node": label, "visit": visit}, work)
        got = {"used": {key: value for key, value in taken.items() if is_setting(value)}, **got}
        if node.get("collect"):
            got = {**got, "all": [*names.get(name, {}).get("all", []), dict(got)]}
        return got, visit

    def within(self, spec: Spec, work: Callable[[], Names]) -> Names:
        """Run work under the time limit of spec, if it has one, inside the limit of the run."""
        outer = self.deadline
        if spec.get("max_seconds"):
            self.deadline = min(outer, time.perf_counter() + float(spec["max_seconds"]))
        try:
            return work()
        finally:
            self.deadline = outer

    def restoring(self, spec: Spec, inputs: Names, work: Callable[[], Names]) -> Names:
        """Run work, then put back the roles listed in restore that this run can change, also after an error."""
        saved, mode = {}, ""
        for role in restored(spec, inputs):
            saved[role] = self.scope.read(role)
            if role == "optics.intensity":
                mode = self.scope.mode()
        try:
            return work()
        finally:
            self.scope.restoring = True
            put_back: list[TraceEntry] = []
            try:
                for role, value in reversed(list(saved.items())):
                    try:
                        if role == "optics.intensity":
                            self.scope.enter(mode)
                        self.scope.act(role, **{k: v for k, v in value.items() if v is not None})
                    except Exception as problem:
                        self.unrestored.append(f"{role}: {problem}")
                        continue
                    node = "/".join([*self.path, f"restore {role}"])
                    put_back.append({"node": node, "visit": 1, "given": plain(value), "seconds": 0.0})
            finally:
                self.scope.restoring = False
            for entry in put_back:
                self.trace.append(entry)
                self.report(entry)

    def spec_of(self, one: Any) -> Spec:
        """The JSON of a workflow as this runner holds it."""
        return one

    def enter(self, one: Any, inputs: Names) -> Names:
        """Run one with inputs under its time limit, then put back what it changed."""
        spec = self.spec_of(one)
        return self.within(spec, lambda: self.restoring(spec, inputs, lambda: self.walk(one, inputs)))

    def walk(self, spec: Spec, inputs: Names) -> Names:
        """Follow the edges from start to end, one node at a time."""
        leaving = {edge["from"]: edge for edge in edge_routes(in_order(spec))}
        outputs: Names = {}
        visits: dict[str, int] = dict.fromkeys(spec["nodes"], 0)
        limit = step_limit(spec)

        def names() -> Names:
            """The values an expression can read now."""
            return {"inputs": inputs, "visits": dict(visits), **outputs}

        here = next_node(leaving[START], names())
        while here != END:
            limit -= 1
            if limit < 0:
                raise ScopeError(f"{spec['name']} took more than {step_limit(spec)} steps")
            outputs[here], visits[here] = self.run_node(spec, here, spec["nodes"][here], names())
            here = next_node(leaving[here], names())
        return {name: fill(value, names()) for name, value in (spec.get("outputs") or {}).items()}


def add_unrestored(record: RunRecord, unrestored: list[str]) -> None:
    """Fail a run that could not put back every setting, unless it was stopped, and say what stayed changed."""
    if record["status"] != RunStatus.STOPPED:
        record["status"] = RunStatus.FAILED
    record["error"] = "; ".join(
        [
            *([record["error"]] if record["error"] else []),
            "could not put back " + ", ".join(unrestored),
        ]
    )


def run_record(
    runner: Runner,
    one: Any,
    inputs: Names,
    tools: set[str] | None = None,
    run_id: str | None = None,
    **more: Any,
) -> RunRecord:
    """Run the workflow one as a whole run, and return the run record."""
    scope, name = runner.scope, runner.spec_of(one)["name"]
    record: RunRecord = {
        "run_id": run_id or uuid.uuid4().hex[:12],
        "workflow": name,
        **more,
        "backend": scope.kind,
        "bench": scope.bench,
        "inputs": inputs,
        "status": RunStatus.RUNNING,
        "outputs": {},
        "error": "",
        "started": time.time(),
    }
    begin, calls_before = time.perf_counter(), len(scope.calls)
    try:
        scope.begin(record["run_id"], name, tools or set())
        runner.deadline += time.perf_counter() - begin
        record["outputs"] = runner.enter(one, inputs)
        record["status"] = RunStatus.DONE
    except Stopped as problem:
        record.update(status=RunStatus.STOPPED, error=str(problem))
    except Exception as problem:
        record.update(status=RunStatus.FAILED, error=str(problem) or type(problem).__name__)
    finally:
        try:
            scope.finish()
        except Exception as problem:
            runner.unrestored.append(f"finish: {problem}")
    if runner.unrestored:
        add_unrestored(record, runner.unrestored)
    record["seconds"] = round(time.perf_counter() - begin, 2)
    record["role_calls"] = len(scope.calls) - calls_before
    record["trace"] = runner.trace
    return record


def run_spec(
    specs: dict[str, Spec],
    name: str,
    scope: Scope,
    inputs: Names | None = None,
    max_seconds: float | None = None,
) -> RunRecord:
    """Run the workflow name from specs, a dict of workflow names to their JSON, and return the run record."""
    spec = specs[name]
    inputs = check_args(f"workflow {name}", inputs or {}, spec.get("inputs") or {})
    runner = Runner(scope, float(max_seconds or spec.get("max_seconds") or 600), specs)
    return run_record(runner, spec, inputs)
