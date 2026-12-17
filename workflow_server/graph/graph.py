"""The entries of the library, workflows and agents: how they are checked, and how a run goes through LangGraph.

An Entry wraps the JSON of one workflow or agent, its spec. problems() lists what is wrong with it. run() starts a Job,
which is walk_workflow.Runner with LangGraph, agents and the tools of other servers added.
"""

import ast
import hashlib
import json
import re
import uuid
from typing import TYPE_CHECKING, Annotated, Any, Callable, Iterator, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ..core import steps as step_module
from ..core.expressions import expressions_in, fill, is_expression, parse, references
from ..core.particle_scope import SurveyRunner, scope_for_workflow, survey_ports
from ..core.roles import Rule, ScopeError, ValueType, check_args, check_value, roles, types
from ..core.walk_workflow import END as LAST
from ..core.walk_workflow import START as FIRST
from ..core.walk_workflow import (
    Edge,
    Names,
    NodeKind,
    Rules,
    RunRecord,
    Spec,
    TraceEntry,
    base_ports,
    in_order,
    next_node,
    reachable,
    restored,
    run_record,
    step_limit,
)
from ..core.walk_workflow import edge_condition as condition
from ..core.walk_workflow import edge_routes as routes
from ..utils import event_log
from ..utils.event_log import Event
from .agents import converse
from .graph_checks import (
    Link,
    arrows,
    close_to,
    edge_problems,
    is_number,
    is_whole,
    name_rule,
    reach,
    rule_problems,
    unit_problems,
)
from .tools import tool_inputs, tool_outputs

workflow_keys = {"name", "description", "inputs", "nodes", "edges", "outputs", "restore", "max_seconds"}
agent_keys = {
    "name",
    "description",
    "inputs",
    "skill",
    "tools",
    "answer",
    "model",
    "max_turns",
    "max_seconds",
}
node_kinds = tuple(NodeKind)
kind_words = ", ".join(NodeKind)
SKILL = "skill"  # an agent node may name another agent whose task it takes on
taken = {"inputs", "visits", "start", "end", "first", "pi", "true", "false", "none"}
logged = ("workflow", "backend", "bench", "status", "error", "seconds", "role_calls", "inputs", "outputs")


Remember = Callable[["Agent", str, Names], None]
Memo = dict[tuple[str, bool, tuple[str, ...]], list[str]]


def merge(old: dict[str, Any] | None, new: dict[str, Any] | None) -> dict[str, Any]:
    """Join two dicts of state. The values of new win."""
    return {**(old or {}), **(new or {})}


class State(TypedDict, total=False):
    """What LangGraph carries from node to node."""

    inputs: Names
    outputs: Annotated[dict[str, Names], merge]
    visits: Annotated[dict[str, int], merge]


class Shelf:
    """Workflows that are not in a library, by name, on top of a book that is."""

    def __init__(self, specs: dict[str, Spec] | None = None, under: "Book | None" = None) -> None:
        self.specs, self.under = specs or {}, under

    def spec(self, name: str) -> Spec | None:
        """The spec of name, from this shelf first and then from the book under it."""
        return self.specs.get(name) or (self.under.spec(name) if self.under else None)

    def tool(self, name: str) -> Spec | None:
        """The card of a connected tool, from the book under this shelf."""
        return self.under.tool(name) if self.under else None


if TYPE_CHECKING:
    from ..library.library import Library

    Book = Shelf | Library  # where an entry finds the workflows and connected tools it names


def is_agent(spec: Any) -> bool:
    """Whether spec is an agent: it has a skill or an answer, and no nodes."""
    return isinstance(spec, dict) and "nodes" not in spec and bool({SKILL, "answer"} & set(spec))


def entry(
    spec: Spec, book: "Book | None" = None, above: tuple[str, ...] = (), memo: Memo | None = None
) -> "Entry":
    """The Agent or Workflow that spec describes."""
    return (Agent if is_agent(spec) else Workflow)(spec, book, above, memo)


class Entry:
    """One workflow or agent. above holds the names of the entries it runs inside, to stop it from running itself."""

    keys: frozenset[str] = frozenset()
    word = ""
    parts: tuple["Entry", ...] = ()

    def __init__(
        self, spec: Spec, book: "Book | None" = None, above: tuple[str, ...] = (), memo: Memo | None = None
    ) -> None:
        self.memo = {} if memo is None else memo
        if not isinstance(spec, dict):
            raise ValueError(
                "a workflow is an object with name, description, inputs, nodes, edges and outputs"
            )
        self.spec = json.loads(json.dumps(spec))
        self.book = book or Shelf()
        self.name = str(self.spec.get("name", ""))
        self.above = (*above, self.name)
        self.inputs = self.spec.get("inputs") or {}

    def child(self, name: str, agent: bool = False) -> "Entry":
        """The workflow or agent that this entry names. It may not run itself or nest too deep."""
        if name in self.above:
            raise ValueError(f"{name} would run itself")
        if len(self.above) > 5:
            raise ValueError("workflows may be nested at most 5 deep")
        spec = self.book.spec(name)
        if spec is None:
            raise ValueError(f"there is no {'agent' if agent else 'workflow'} {name!r} in the library")
        if is_agent(spec) != agent:
            raise ValueError(
                f"{name} is {'a workflow' if agent else 'an agent'}; use it with {'workflow' if agent else 'agent'}"
            )
        return entry(spec, self.book, self.above, self.memo)

    def inner_problems(self, name: str, agent: bool = False) -> list[str]:
        """The problems of a named child entry. The memo keeps them, so each child is checked once."""
        key = (name, agent, self.above)
        if key not in self.memo:
            try:
                self.memo[key] = self.child(name, agent).problems()
            except ValueError as problem:
                self.memo[key] = [str(problem)]
        return self.memo[key]

    def children(self) -> dict[str, "Entry"]:
        """The workflows and agents that this entry runs, by name."""
        return {}

    def own_roles(self, reading: bool) -> set[str]:
        """The roles this entry uses itself. With reading, only the roles it reads."""
        return set()

    def own_tools(self) -> set[str]:
        """The connected tools this entry uses itself."""
        return set()

    def leaves(self) -> set[str]:
        """The roles that a run sets and leaves changed."""
        return set()

    def _problems(self) -> list[str]:
        """What is wrong with this entry. Each kind of entry gives its own checks."""
        return []

    def tree(self) -> Iterator["Entry"]:
        """This entry and every entry inside it, as the library keeps them: an agent with a skill is the two agents."""
        if self.parts:
            for part in self.parts:
                yield from part.tree()
            return
        yield self
        for child in self.children().values():
            yield from child.tree()

    def hash(self) -> str:
        """A hash of the spec and of every workflow inside it."""
        parts = {
            "spec": self.spec,
            "workflows": {name: child.hash() for name, child in sorted(self.children().items())},
        }
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def roles(self, reading: bool = False, inputs: Names | None = None) -> set[str]:
        """The roles a run needs. A workflow given its inputs leaves out the branches they rule out."""
        return {role for one in self.tree() for role in one.own_roles(reading)}

    def defaults(self) -> Names:
        """The inputs that have a default, at that default."""
        return {
            name: rule["default"]
            for name, rule in (self.spec.get("inputs") or {}).items()
            if "default" in rule
        }

    def outside(self) -> set[str]:
        """The connected tools that this entry and every entry inside it use."""
        return {tool for one in self.tree() for tool in one.own_tools()}

    def agents(self) -> list[str]:
        """The names of the agents in this entry, sorted."""
        return sorted({one.name for one in self.tree() if isinstance(one, Agent)})

    def problems(self) -> list[str]:
        """What is wrong with this entry, in plain words. A spec of the wrong shape gives one problem."""
        try:
            return self._problems()
        except (TypeError, AttributeError, KeyError, IndexError) as problem:
            return [f"the {self.word} does not have the right shape: {type(problem).__name__}: {problem}"]

    def _head_problems(self) -> list[str]:
        """What is wrong with the keys, name, description and max_seconds."""
        spec = self.spec
        bad = [
            f"unknown key {key!r}; {self.word} has {', '.join(sorted(self.keys))}"
            for key in sorted(set(spec) - self.keys)
        ]
        if not name_rule.match(self.name):
            bad.append("name must be lowercase letters, digits and underscores, starting with a letter")
        elif self.name in step_module.steps:
            bad.append(f"{self.name} is already the name of a step; choose another name")
        if not str(spec.get("description", "")).strip():
            bad.append(f"description is empty; say what the {self.word} does and when to use it")
        limit = spec.get("max_seconds")
        if limit is not None and not (is_number(limit) and 0 < limit <= 86400):
            bad.append("max_seconds must be a number from 0 to 86400")
        return bad

    def _shape_problem(self, shapes: dict[str, type]) -> str:
        """The first key of the spec that is not the object or list it must be."""
        for key, shape in shapes.items():
            if self.spec.get(key) is not None and not isinstance(self.spec[key], shape):
                return f"{key} must be {'an object' if shape is dict else 'a list'}"
        return ""

    def check(self) -> "Entry":
        """This entry, or a ValueError that lists its problems."""
        bad = self.problems()
        if bad:
            raise ValueError(f"{self.word} {self.name or '?'} has {len(bad)} problem(s): " + "; ".join(bad))
        return self

    def check_inputs(self, given: Names | None) -> Names:
        """The given inputs, checked against the input rules."""
        return check_args(f"{self.word} {self.name}", given or {}, self.inputs)

    def run(self, scope: Any, inputs: Names | None = None, **options: Any) -> RunRecord:
        """Run this entry on scope. The options are those of the run function."""
        return run(self, scope, inputs, **options)


def tool_names(name: str) -> list[str]:
    """What an agent sees a role, tool or workflow as: a role that can be set and read becomes two tools."""
    safe = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    if name not in roles:
        return [safe]
    role = roles[name]
    return [
        *([f"set_{safe}" if role.can_read else safe] if role.can_act else []),
        *([f"read_{safe}"] if role.can_read else []),
    ]


class Agent(Entry):
    """A model with a skill to follow, tools to use and an answer to give."""

    word = "agent"
    keys = agent_keys

    def __init__(
        self, spec: Spec, book: "Book | None" = None, above: tuple[str, ...] = (), memo: Memo | None = None
    ) -> None:
        super().__init__(spec, book, above, memo)
        self.answer: Rules = self.spec.get("answer") or {}
        self.tools: list[str] = self.spec.get("tools") or []

    def children(self) -> dict[str, Entry]:
        return {name: self.helper(name) for name in self.tools if name not in roles and "." not in name}

    def helper(self, name: str) -> Entry:
        """A workflow or agent that this agent calls as a tool, so it can hand a task to another agent."""
        return self.child(name, is_agent(self.book.spec(name)))

    def taking(self, skill: "Agent") -> "Agent":
        """This agent doing the task of skill: its model and rules, the skill's task, inputs and answer, and both sets of tools."""
        spec = {
            **self.spec,
            "description": skill.spec.get("description", ""),
            "inputs": skill.inputs,
            "answer": skill.answer,
            "tools": list(dict.fromkeys([*self.tools, *skill.tools])),
            "skill": f"{self.spec['skill']}\n\n# Skill: {skill.name}\n\n{skill.spec['skill']}",
        }
        copied = ("model", "max_turns", "max_seconds")
        spec.update({key: skill.spec[key] for key in copied if skill.spec.get(key) is not None})
        joined = Agent(spec, self.book, self.above[:-1], self.memo)
        joined.parts = (self, skill)
        return joined

    def leaves(self) -> set[str]:
        """The roles that the agent can set and read, and those its helpers leave changed."""
        used = {name for name in self.own_roles(False) if roles[name].can_act and roles[name].can_read}
        return used.union(*(child.leaves() for child in self.children().values()))

    def own_roles(self, reading: bool) -> set[str]:
        return {name for name in self.tools if name in roles and not (reading and roles[name].can_act)}

    def own_tools(self) -> set[str]:
        return {name for name in self.tools if name not in roles and "." in name}

    def _problems(self) -> list[str]:
        bad = self._head_problems()
        shape = self._shape_problem({"inputs": dict, "answer": dict, "tools": list})
        if shape:
            return bad + [shape]
        if not isinstance(self.spec.get("skill"), str) or not self.spec["skill"].strip():
            bad.append("skill is empty; write in Markdown how the agent must do its task")
        elif len(self.spec["skill"]) > 20000:
            bad.append("skill may have at most 20000 characters")
        if not self.answer:
            bad.append("answer is empty; list the values the agent must give, each with a type")
        bad += rule_problems("input", self.inputs) + rule_problems("answer", self.answer)
        if any(
            isinstance(rule, dict) and rule.get("type") == ValueType.IMAGE for rule in self.answer.values()
        ):
            bad.append("an agent cannot answer with an image")
        if self.spec.get("max_turns") is not None and not is_whole(self.spec["max_turns"], 1, 100):
            bad.append("max_turns must be a whole number from 1 to 100")
        if self.spec.get("model") is not None and not isinstance(self.spec["model"], str):
            bad.append("model must be the name of a model")
        return bad + self._tool_problems()

    def _tool_problems(self) -> list[str]:
        """What is wrong with the tools, and the tool names that two tools would share."""
        bad = [f"tools: {problem}" for problem in map(self._tool_problem, self.tools) if problem]
        called = [seen for name in self.tools if isinstance(name, str) for seen in tool_names(name)]
        clashes = {name for name in called if called.count(name) > 1 or name in ("answer", "give_up")}
        for name in sorted(clashes):
            bad.append(
                f"tools: two tools would both be called {name}, "
                "or it is the name of answer or give_up; leave one out"
            )
        return bad

    def _tool_problem(self, name: Any) -> str:
        """What is wrong with one tool of the agent, or "" when it is right."""
        if not isinstance(name, str):
            return f"{name!r} is not a name"
        if name in roles:
            return ""
        if "." in name:
            known = self.book.tool(name)
            return "" if known else f"there is no role or connected tool {name!r}.{close_to(name, roles)}"
        if name in step_module.steps:
            return f"{name} is a step, and an agent can only use roles, connected tools, workflows and agents"
        inner = self.inner_problems(name, is_agent(self.book.spec(name)))
        if not inner:
            return ""
        names_it = inner[0].startswith(("there is no", f"{name} would"))
        return inner[0] if names_it else f"{name}: {inner[0]}"


class Workflow(Entry):
    """Nodes joined by edges, with inputs and outputs."""

    word = "workflow"
    keys = workflow_keys

    def __init__(
        self, spec: Spec, book: "Book | None" = None, above: tuple[str, ...] = (), memo: Memo | None = None
    ) -> None:
        super().__init__(spec, book, above, memo)
        self.nodes: dict[str, Spec] = self.spec.get("nodes") or {}
        self.edges: list = in_order(self.spec)
        self.outputs: Names = self.spec.get("outputs") or {}

    def children(self) -> dict[str, Entry]:
        found = {}
        for node in self.nodes.values():
            if NodeKind.WORKFLOW in node:
                found[node[NodeKind.WORKFLOW]] = self.child(node[NodeKind.WORKFLOW])
            if NodeKind.AGENT in node:
                name = node[NodeKind.AGENT]
                found[f"{name}+{node[SKILL]}" if SKILL in node else name] = self.agent_of(node)
        return found

    def agent_of(self, node: Spec) -> Agent:
        """The agent of an agent node, given the node's skill if it names one."""
        agent = cast(Agent, self.child(node[NodeKind.AGENT], True))
        return agent.taking(cast(Agent, self.child(node[SKILL], True))) if SKILL in node else agent

    def own_roles(self, reading: bool) -> set[str]:
        kinds = (NodeKind.READ,) if reading else (NodeKind.ACT, NodeKind.READ)
        used = {node[kind] for node in self.nodes.values() for kind in kinds if kind in node}
        return used | set(self.spec.get("restore") or [])

    def roles(self, reading: bool = False, inputs: Names | None = None) -> set[str]:
        if inputs is None:
            return super().roles(reading)
        near = reachable(self.spec, inputs)
        part = Workflow(
            {
                **self.spec,
                "nodes": {n: v for n, v in self.nodes.items() if n in near},
                "restore": restored(self.spec, inputs),
            },
            self.book,
            self.above,
            self.memo,
        )
        return part.own_roles(reading) | {
            role for child in part.children().values() for role in child.roles(reading)
        }

    def leaves(self) -> set[str]:
        """The roles that the act nodes set and that restore does not put back."""
        used = {
            node[NodeKind.ACT]
            for node in self.nodes.values()
            if NodeKind.ACT in node and roles[node[NodeKind.ACT]].can_read
        }
        for child in self.children().values():
            used |= child.leaves()
        return used - set(self.spec.get("restore") or [])

    def own_tools(self) -> set[str]:
        return {node[NodeKind.TOOL] for node in self.nodes.values() if NodeKind.TOOL in node}

    def wired_defaults(self) -> dict[str, Any]:
        """Defaults for inputs that have none but go whole, as {inputs.x}, into a node input that has one."""
        found: dict[str, Any] = {}
        if not isinstance(self.nodes, dict) or not isinstance(self.inputs, dict):
            return found
        for node in self.nodes.values():
            if not isinstance(node, dict):
                continue
            given = node.get("with")
            if not isinstance(given, dict):
                continue
            try:
                takes = self.ports(node)[0]
            except (KeyError, TypeError, ValueError):
                continue
            for key, value in given.items():
                name = value[len("{inputs.") : -1] if isinstance(value, str) else ""
                rule = self.inputs.get(name)
                if (
                    value == f"{{inputs.{name}}}"
                    and isinstance(rule, dict)
                    and "default" not in rule
                    and "default" in takes.get(key, {})
                ):
                    found.setdefault(name, takes[key]["default"])
        return found

    def ports(self, node: Spec) -> tuple[Rules, Rules]:
        """The rules of what a node takes and what it gives."""
        known = survey_ports(node) or base_ports(node)
        if known:
            return known
        if NodeKind.TOOL in node:
            return tool_inputs(self.book.tool(node[NodeKind.TOOL])), tool_outputs
        if NodeKind.AGENT in node:
            agent = self.agent_of(node)
            return agent.inputs, agent.answer
        child = self.child(node[NodeKind.WORKFLOW])
        return child.inputs, {name: {"type": ValueType.ANY} for name in child.outputs}

    def _problems(self) -> list[str]:
        bad = self._head_problems()
        shape = self._shape_problem(
            {"inputs": dict, "nodes": dict, "edges": list, "outputs": dict, "restore": list}
        )
        if shape:
            return bad + [shape]
        if not self.nodes:
            return bad + ["nodes is empty"]
        if len(self.nodes) > 60:
            bad.append("a workflow may have at most 60 nodes")
        bad += rule_problems("input", self.inputs)
        sound, node_problems = self._node_problems()
        bad += node_problems + self._restore_problems() + edge_problems(self.edges, self.nodes)
        try:
            links = list(arrows(self.edges))
        except Exception:
            return bad
        self.sound = sound
        for name, node in sound.items():
            bad += self._given_problems(name, node, links)
        bad += self._condition_problems(links) + self._output_problems(links)
        return list(dict.fromkeys(bad))

    def _restore_problems(self) -> list[str]:
        """The roles in restore that cannot be both read and set."""
        able = [role.name for role in roles.values() if role.can_act and role.can_read]
        return [
            f"restore: {role!r} is not a role that can be read and set; use {', '.join(able)}"
            for role in self.spec.get("restore") or []
            if role not in able
        ]

    def _condition_problems(self, links: list[Link]) -> list[str]:
        """What is wrong with the names that the edge conditions read."""
        bad = []
        for edge in routes(self.edges):
            if edge["when"] is not None:
                where = f"the edge from {edge['from']}"
                bad += self._reference_problems(where, condition(edge), edge["from"], links, after=True)
        return bad

    def _output_problems(self, links: list[Link]) -> list[str]:
        """What is wrong with the outputs of the workflow."""
        bad = []
        for name, value in self.outputs.items():
            texts = list(expressions_in(value))
            if not texts:
                bad.append(f'output {name} must be an expression such as "{{node.output}}"')
            for text in texts:
                bad += self._reference_problems(f"output {name}", text, LAST, links)
        return bad

    def _node_problems(self) -> tuple[dict[str, Spec], list[str]]:
        """The nodes whose target is right, and the problems of the others."""
        bad, sound = [], {}
        for name, node in self.nodes.items():
            if not name_rule.match(name) or name in taken:
                bad.append(
                    f"node name {name!r} is not allowed; use lowercase letters, digits and underscores, "
                    f"and none of {', '.join(sorted(taken))}"
                )
            if not isinstance(node, dict):
                bad.append(f"node {name} must be an object")
                continue
            allowed = {*node_kinds, "with", "collect"} | ({SKILL} if NodeKind.AGENT in node else set())
            extra = sorted(set(node) - allowed)
            if extra:
                bad.append(
                    f"node {name} has unknown keys {', '.join(extra)}; it has one of {kind_words}, "
                    f"then with and collect, and an agent node may name a {SKILL}"
                )
            kinds = [kind for kind in node_kinds if kind in node]
            if len(kinds) != 1:
                bad.append(f"node {name} needs exactly one of {kind_words}")
                continue
            problem = self._target_problem(kinds[0], node[kinds[0]]) or self._skill_problem(node)
            if problem:
                bad.append(f"node {name}: {problem}")
            else:
                sound[name] = node
        return sound, bad

    def _skill_problem(self, node: Spec) -> str:
        """What is wrong with the skill that an agent node names, or "" when it is right."""
        if SKILL not in node or NodeKind.AGENT not in node:
            return ""
        if node[SKILL] == node[NodeKind.AGENT]:
            return f"skill {node[SKILL]} is the node's own agent; leave skill out"
        inner = self.inner_problems(node[SKILL], True) or self.agent_of(node).problems()
        return f"skill {node[SKILL]}: {inner[0]}" if inner else ""

    def _target_problem(self, kind: NodeKind, target: Any) -> str:
        """What is wrong with the role, step, tool, agent or workflow that a node names."""
        if kind in (NodeKind.ACT, NodeKind.READ):
            return self._role_problem(kind, target)
        if kind is NodeKind.STEP:
            steps = step_module.steps
            if target not in steps:
                return f"there is no step {target!r}.{close_to(target, steps)} Steps: {', '.join(steps)}"
            return ""
        if kind is NodeKind.TOOL:
            if not self.book.tool(target):
                return f"there is no connected tool {target!r}; find its whole name, server.tool, with find_nodes"
            return ""
        inner = self.inner_problems(target, kind is NodeKind.AGENT)
        return inner[0] if inner else ""

    def _role_problem(self, kind: NodeKind, target: Any) -> str:
        """What is wrong with the role of an act or read node, or "" when it is right."""
        if target not in roles:
            return f"there is no role {target!r}.{close_to(target, roles)} Roles: {', '.join(roles)}"
        able = {NodeKind.ACT: roles[target].can_act, NodeKind.READ: roles[target].can_read}
        if not able[kind]:
            other = NodeKind.READ if kind is NodeKind.ACT else NodeKind.ACT
            return f"the role {target} cannot be used with {kind}; use {other}"
        return ""

    def _given_problems(self, name: str, node: Spec, links: list[Link]) -> list[str]:
        """What is wrong with the inputs that a node is given in with."""
        takes, _ = self.ports(node)
        given = node.get("with") or {}
        if not isinstance(given, dict):
            return [f"node {name}: with must be an object"]
        target = next(node[kind] for kind in node_kinds if kind in node)
        bad = [
            f"node {name}: {target} has no input {key!r}.{close_to(key, takes)} It takes {', '.join(takes) or 'nothing'}"
            for key in sorted(set(given) - set(takes))
        ]
        for key, rule in takes.items():
            if key not in given or (given[key] is None and "default" not in rule):
                if "default" not in rule:
                    about = f"{rule.get('type', 'any')} {rule.get('unit', '')}: {rule.get('doc', '')}"
                    bad.append(f"node {name}: {target} needs {key} ({about})")
            else:
                bad += self._value_problems(f"node {name} {key}", given[key], rule)
        for text in expressions_in(given):
            bad += self._reference_problems(f"node {name}", text, name, links)
        return bad

    def _value_problems(self, where: str, value: Any, rule: Rule) -> list[str]:
        """What is wrong with one value in with: a fixed value, or one that holds expressions."""
        unit = rule.get("unit", "")
        if not list(expressions_in(value)):
            bad = self._unbraced_problems(where, value, unit)
            try:
                check_value(where, value, rule)
            except ValueError as problem:
                bad.append(str(problem))
            return bad
        bad = self._type_problems(where, value, rule)
        if isinstance(value, (list, dict)):
            bad += self._unbraced_problems(where, value, unit)
        if isinstance(value, list) and len(value) < rule.get("min_items", 0):
            bad.append(f"{where} holds {len(value)} items; it needs {rule['min_items']} or more")
        return bad

    def _unbraced_problems(self, where: str, value: Any, unit: str = "") -> list[str]:
        """A text that names a node's output, such as "stage.z_m + 1e-6", stays text: only braces make it a value.
        Items of a list and fields of an object are read the same way. In a list with a unit, a number written as
        text, such as "0", is text too."""
        if isinstance(value, list):
            return [
                bad
                for i, item in enumerate(value)
                for bad in self._unbraced_problems(f"{where}[{i}]", item, unit)
            ]
        if isinstance(value, dict):
            return [
                bad for key, item in value.items() for bad in self._unbraced_problems(f"{where}.{key}", item)
            ]
        if not isinstance(value, str) or is_expression(value):
            return []
        if "{" in value:
            whole = value.replace("{", "").replace("}", "")
            return [f"{where} is the text {value!r}; only a whole value in braces is computed: {{{whole}}}"]
        if unit and re.fullmatch(r"\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?\s*", value):
            return [f"{where} is the text {value!r}; write the number without quotes"]
        named = [found for found in re.findall(r"\b([a-z_][a-z0-9_]*)\.[a-z_]", value) if found in self.nodes]
        if not named and "inputs." not in value:
            return []
        return [f"{where} is the text {value!r}; to compute it, put it in braces: {{{value}}}"]

    def _type_problems(self, where: str, value: Any, rule: Rule) -> list[str]:
        """What a run would refuse: value is one whole output or input, as "{node.output}", whose type the rule does
        not take, or a unit that is not the rule's. Only the types check_value enforces are compared, and a number may
        still be a whole number."""
        source = self._source_rule(value[1:-1]) if is_expression(value) else {}
        given, wanted = source.get("type"), rule.get("type")
        known = {*types, "image"}
        if given is None or given == wanted or given not in known or wanted not in known:
            return unit_problems(where, value, source, rule)
        if {given, wanted} <= {ValueType.NUMBER, ValueType.INTEGER}:
            return unit_problems(where, value, source, rule)
        article = "an" if str(given)[0] in "aeiou" else "a"
        return [f"{where} must be {wanted}, but {value} gives {article} {given}"]

    def _source_rule(self, text: str) -> Rule:
        """The rule of the node output or workflow input that the expression text is exactly, or {}."""
        try:
            tree = parse(text)
        except ValueError:
            return {}
        if isinstance(tree, ast.Name) and tree.id in self.sound and not self.sound[tree.id].get("collect"):
            return {"type": ValueType.OBJECT}
        if not (isinstance(tree, ast.Attribute) and isinstance(tree.value, ast.Name)):
            return {}
        owner, field = tree.value.id, tree.attr
        if owner == "inputs":
            rule = self.inputs.get(field)
        elif owner in self.sound:
            rule = self.ports(self.sound[owner])[1].get(field)
        else:
            rule = None
        return rule if isinstance(rule, dict) else {}

    def _reference_problems(
        self, where: str, text: str, at: str, links: list[Link], after: bool = False
    ) -> list[str]:
        """What is wrong with the names that an expression reads.

        at is the node that solves the expression, and after says that it does so once that node has run."""
        try:
            found = references(text)
        except ValueError as problem:
            return [f"{where}: {problem}"]
        bad = []
        for name, attributes, inside_first in found:
            first = attributes[0] if attributes else None
            if name == "inputs":
                if first and first not in self.inputs:
                    known = ", ".join(self.inputs) or "none"
                    bad.append(f"there is no input {first!r}.{close_to(first, self.inputs)} Inputs: {known}")
            elif name == "visits":
                if first and first not in self.nodes:
                    bad.append(f"visits.{first} does not name a node")
            elif name not in self.nodes:
                bad.append(f"{name!r} in {text!r} is not a node or inputs.{close_to(name, self.nodes)}")
            elif name in self.sound:
                bad += self._read_problems(name, first)
                early = at in reach(FIRST, links, without=name) or (name == at and not after)
                if early and not inside_first:
                    bad.append(self._early_read(name, first, at, links))
        return [f"{where}: {problem}" for problem in bad]

    @staticmethod
    def _early_read(name: str, output: str | None, at: str, links: list[Link]) -> str:
        """The fix for a read of a node that may not have run: the order when it never runs first, else first()."""
        if at not in reach(name, links):
            return (
                f"{name} runs after {at}, so it has no output yet. Give the run order as edges, from start to end, "
                f'with {name} before {at}, such as ["{name}", "{at}"]. The order of nodes can be lost on the way '
                "to the server; edges keep it"
            )
        read = f"{name}.{output}" if output else name
        return f"{name} may not have run yet; use first({read}, another value)"

    def _read_problems(self, name: str, output: str | None) -> list[str]:
        """The problem when node name has no such output."""
        _, gives = self.ports(self.nodes[name])
        offered = [*gives, "used", *(["all"] if self.nodes[name].get("collect") else [])]
        if not output or output in offered:
            return []
        collect = ' Add "collect": true to that node to use .all.'
        hint = collect if output == "all" else close_to(output, offered)
        return [f"node {name} has no output {output!r}.{hint} It gives {', '.join(offered) or 'nothing'}"]

    def graph(self, job: "Job | None" = None) -> CompiledStateGraph:
        """The workflow as a compiled LangGraph graph. Its nodes run through job."""
        graph = StateGraph(State)
        for name, node in self.nodes.items():
            graph.add_node(name, self._work(name, node, job))
        for edge in routes(self.edges):
            here = START if edge["from"] == FIRST else edge["from"]
            if edge["when"] is None and edge["max_visits"] is None:
                graph.add_edge(here, END if edge["to"] == LAST else edge["to"])
            else:
                targets = {t: END if t == LAST else t for t in (edge["to"], edge["otherwise"]) if t}
                graph.add_conditional_edges(here, self._router(edge), targets)
        return graph.compile()

    def mermaid(self) -> str:
        """The graph as a Mermaid diagram."""
        return self.graph().get_graph().draw_mermaid()

    def names(self, state: State) -> Names:
        """The names that an expression can read in this state: inputs, visits and node outputs."""
        visits = {**dict.fromkeys(self.nodes, 0), **(state.get("visits") or {})}
        return {"inputs": state.get("inputs") or {}, "visits": visits, **(state.get("outputs") or {})}

    def _router(self, edge: Edge) -> Callable[[State], str]:
        """The function that picks the next node after an edge that can choose."""

        def route(state: State) -> str:
            return next_node(edge, self.names(state))

        route.__name__ = "choose" if edge["when"] is None else condition(edge)
        return route

    def _work(self, name: str, node: Spec, job: "Job | None") -> Callable[[State], State]:
        """The function that runs one node in the graph."""

        def work(state: State) -> State:
            return job.node(self, name, node, state)

        return work


class Job(SurveyRunner):
    """A run through LangGraph, which can also hold agents and tools of other servers."""

    def __init__(
        self,
        scope: Any,
        max_seconds: float,
        on_event: Callable[[TraceEntry], None] | None = None,
        model: Any = None,
        remember: Remember | None = None,
        run_id: str = "",
    ) -> None:
        super().__init__(scope, max_seconds)
        self.on_event, self.model, self.remember, self.run_id = on_event, model, remember, run_id

    def report(self, entry: TraceEntry) -> None:
        """Write a trace entry to the event log and send it to on_event."""
        event_log.write(Event.NODE, **{key: value for key, value in entry.items() if key != "gave"})
        if self.on_event:
            self.on_event(entry)

    def ports(self, owner: "Workflow", node: Spec) -> tuple[Rules, Rules]:
        """The rules of what a node takes and gives."""
        return owner.ports(node)

    def call(self, owner: "Workflow", name: str, node: Spec, args: Names) -> Names:
        """Run one node. A tool node calls its connected server."""
        if NodeKind.TOOL in node:
            return self.scope.use(node[NodeKind.TOOL], args, self.left())
        return super().call(owner, name, node, args)

    def nested(self, owner: "Workflow", name: str, node: Spec, args: Names) -> Names:
        """Run the agent or workflow of a node."""
        child = owner.agent_of(node) if NodeKind.AGENT in node else owner.child(node[NodeKind.WORKFLOW])
        return self.inside(name, child, args)

    def node(self, workflow: "Workflow", name: str, node: Spec, state: State) -> State:
        """Run one node and give the change to the state: its outputs and its visit count."""
        got, visit = self.run_node(workflow, name, node, workflow.names(state))
        return {"outputs": {name: got}, "visits": {name: visit}}

    def spec_of(self, one: Entry) -> Spec:
        """The spec of an entry."""
        return one.spec

    def enter(self, one: Entry, inputs: Names) -> Names:
        """Run an entry. An agent talks with its model, and a workflow walks its graph."""
        if isinstance(one, Agent):
            return self.within(one.spec, lambda: converse(self, one, inputs))
        return super().enter(one, inputs)

    def walk(self, workflow: "Workflow", inputs: Names) -> Names:
        """Run the graph of a workflow and give its outputs."""
        state = workflow.graph(self).invoke(
            {"inputs": inputs, "outputs": {}, "visits": {}}, {"recursion_limit": step_limit(workflow.spec)}
        )
        names = workflow.names(state)
        return {name: fill(value, names) for name, value in workflow.outputs.items()}


def why_not(one: Entry, scope: Any, model: Any = None, inputs: Names | None = None) -> str:
    """Why this scope cannot run an entry with these inputs (by default, its defaults), or "" when it can."""
    inputs = one.defaults() if inputs is None else inputs
    missing = sorted(one.roles(inputs=inputs) - set(scope.available()))
    if missing:
        return f"this microscope cannot run {one.name}; it has nothing for {', '.join(missing)}"
    blind = sorted(one.roles(reading=True, inputs=inputs) & set(scope.unreadable))
    if blind:
        return f"this microscope cannot run {one.name}; it can set but not read {', '.join(blind)}"
    absent = sorted(one.outside() - set(scope.tools()))
    if absent:
        return f"{one.name} needs {', '.join(absent)}, and no connected server has it"
    if one.agents() and not model:
        return f"{one.name} uses the agents {', '.join(one.agents())}, and no model is set; give agent.model in the config"
    return ""


def run(
    workflow: Entry,
    scope: Any,
    inputs: Names | None = None,
    max_seconds: float | None = None,
    on_event: Callable[[TraceEntry], None] | None = None,
    run_id: str | None = None,
    model: Any = None,
    remember: Remember | None = None,
) -> RunRecord:
    """Run workflow on scope. remember, when given, hears how each agent in it ended."""
    workflow.check()
    inputs = workflow.check_inputs(inputs)
    problem = why_not(workflow, scope, model, inputs)
    if problem:
        raise ScopeError(problem)
    run_id = run_id or uuid.uuid4().hex[:12]
    scope = scope_for_workflow(scope, workflow)
    limit = float(max_seconds or workflow.spec.get("max_seconds") or 600)
    job = Job(scope, limit, on_event, model, remember, run_id)
    with event_log.during(run_id=run_id) as used:
        record = run_record(job, workflow, inputs, workflow.outside(), run_id, hash=workflow.hash())
        event_log.write(Event.RUN, **{key: record[key] for key in logged}, address=scope.address, **used)
    return record
