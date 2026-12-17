"""Test a draft on the connected server in use, as the notebooks score a candidate: one run per case, one reason per
run, a verdict, and what changed since the last test. No hidden scorer sees these runs. The author's expect, a condition
on the outputs, judges each run."""

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from ..core.expressions import evaluate, references
from ..core.scope import plain
from ..core.walk_workflow import Names, RunStatus, TraceEntry
from ..graph.graph import Entry
from ..library.library import Verdict
from ..library.node_cards import Reply, say
from .notebook import changes

most_runs = 10
least_structure = 0.1  # below this, neighbouring pixels hardly agree: the image shows no specimen
noise_note = (
    "{nodes} gave images with no detail, only noise or a flat field. Check the beam, the detector and the specimen "
    "before trusting these outputs"
)
Live = dict[str, Any]


def brief_step(entry: TraceEntry) -> Names:
    """A trace entry without its time, with its values cut short."""
    return {
        key: plain(value, 4) if key in ("given", "gave") else value
        for key, value in entry.items()
        if key != "seconds"
    }


def cases_of(inputs: Any, trials: int) -> list[Names]:
    """The inputs of each run: a list gives one run per object, an object or nothing gives trials runs of it."""
    if isinstance(inputs, list):
        cases = inputs
    else:
        cases = [inputs or {}] * max(1, int(trials))
    if not 0 < len(cases) <= most_runs or not all(isinstance(case, dict) for case in cases):
        raise ValueError(f"inputs must be an object, or a list of 1 to {most_runs} objects of name: value")
    return cases


def check_expect(expect: str, workflow: Entry) -> None:
    """Raise ValueError when expect is not an expression on the workflow's outputs and inputs."""
    if not expect:
        return
    known = {*workflow.spec.get("outputs", {}), *workflow.spec.get("inputs", {}), "outputs", "inputs"}
    unknown = sorted({name for name, _, _ in references(expect)} - known)
    if unknown:
        raise ValueError(f"expect reads {', '.join(unknown)}, which is not an output or input of {workflow.name}")


def noise_images(live: Live) -> list[str]:
    """The nodes of a run that gave an image with no detail: noise or a flat field, as when the beam is blanked."""
    found = []
    for entry in live.get("trace") or []:
        gave = entry.get("gave")
        for value in gave.values() if isinstance(gave, dict) else []:
            if isinstance(value, dict) and value.get("structure", 1.0) < least_structure:
                found.append(f"{entry['node']} (structure {value['structure']})")
    return found


def judge(expect: str, live: Live) -> tuple[bool, str]:
    """Whether one run passed, and why: it must end done and expect must hold on its outputs."""
    if live["status"] != RunStatus.DONE:
        return False, f"{live['status']}: {live['error'] or 'no error was given'}"
    outputs = live.get("outputs") or {}
    shown = f"outputs {plain(outputs, 4)}."
    if not expect:
        return False, f"{shown} No expect was given, so the outputs were not judged."
    names = {**live["inputs"], **outputs, "outputs": outputs, "inputs": live["inputs"]}
    try:
        held = bool(evaluate(expect, names))
    except Exception as problem:
        return False, f"{shown} expect could not be judged: {say(problem)}"
    return held, f"{shown} expect {expect}: {'holds' if held else 'fails'}."


@dataclass
class ServerTest:
    """One test of a draft on one server, with a live run record per case."""

    workflow: str
    server: str
    cases: list[Names]
    expect: str = ""
    spec: dict | None = None  # the spec as tested
    before: dict | None = None  # the spec of the last test of this workflow
    test_id: str = field(default_factory=lambda: "test_" + uuid.uuid4().hex[:8])
    runs: list[Live] = field(default_factory=list)
    problem: str = ""
    stopping: bool = False
    started: float = field(default_factory=time.time)
    ended: threading.Event = field(default_factory=threading.Event)

    def judged(self) -> list[tuple[bool, str]]:
        """The verdict and reason of each run that has ended."""
        return [judge(self.expect, live) for live in self.runs if live["ended"].is_set()]

    @property
    def passed(self) -> bool:
        """Every case ran to the end and passed expect."""
        found = self.judged()
        return bool(self.expect) and len(found) == len(self.cases) and all(ok for ok, _ in found)

    def noisy(self) -> list[tuple[int, list[str]]]:
        """Each ended run that gave an image with no detail, and its nodes that did."""
        found = [(i, noise_images(live)) for i, live in enumerate(self.runs, 1) if live["ended"].is_set()]
        return [(i, nodes) for i, nodes in found if nodes]

    def reasons(self) -> list[str]:
        """One line per run, then the problems and the outcome, as the notebook prints a trial."""
        lines = [
            f"Run {i} | {live.get('seconds')}s | expect {ok} | execution {live['status'] == RunStatus.DONE} | {why}"
            for i, (live, (ok, why)) in enumerate(zip(self.runs, self.judged()), 1)
        ]
        lines += [f"Run {i} | " + noise_note.format(nodes=", ".join(n)) for i, n in self.noisy()]
        lines += [self.problem] if self.problem else []
        if self.stopping:
            lines.append("The test was stopped.")
        lines.append("All runs passed." if self.passed else "Test pass not verified.")
        return lines

    def verdict(self) -> Verdict:
        """The test as a try the library keeps, so find_nodes shows it under failed_tries."""
        runs = [
            {
                "seed": i,
                "passed": ok,
                "clean": ok,
                "seconds": live.get("seconds") or 0.0,
                "error": live["error"],
                "measured": plain(live.get("outputs") or {}, 4),
            }
            for i, (live, (ok, _)) in enumerate(zip(self.runs, self.judged()), 1)
        ]
        return Verdict(f"test {self.workflow}", self.server, runs, 0.0, [self.problem] if self.problem else [])

    def reply(self, progress: dict | None = None) -> Reply:
        """What test_workflow and workflow_status say about the test."""
        going = not self.ended.is_set()
        out = {
            "ok": not self.problem,
            "test_id": self.test_id,
            "workflow": self.workflow,
            "server": self.server,
            "state": RunStatus.RUNNING if going else RunStatus.DONE,
            "expect": self.expect,
            "runs": [self.run_card(i, live) for i, live in enumerate(self.runs, 1)],
            "reasons": self.reasons(),
            "passed": self.passed,
            "changes": changes(self.before, self.spec),
        }
        if going:
            again = f"still testing. Call workflow_status with run_id {self.test_id}, or stop_workflow to end it"
            return {**out, "progress": progress or {}, "next": again}
        if self.passed:
            done = (
                f"every run passed expect on {self.server}. Tell the user the results. It stays a draft: "
                "only a task's judge admits a workflow to the library"
            )
            if self.noisy():
                done = (
                    f"every run passed expect on {self.server}, but its images showed no specimen. Tell the user the "
                    "results and that the images were only noise; do not call it working until a run sees detail"
                )
            return {**out, "next": done}
        repair = (
            f"repair it. Read the reasons and each run's trace, patch {self.workflow} with draft_workflow and say in reason "
            "what these runs show. Keep the nodes that work. Do not fit constants to these runs. Then call test_workflow "
            "again with the same inputs and expect"
        )
        return {**out, "next": repair if self.expect else f"give expect, the goal as a condition on the outputs, and {repair}"}

    @staticmethod
    def run_card(number: int, live: Live) -> Reply:
        """One run of the test: its result, and its trace, in full steps where it failed."""
        trace = list(live.get("trace") or [])
        card = {
            "run": number,
            "run_id": live["run_id"],
            "state": live["status"],
            "seconds": live.get("seconds"),
            "inputs": plain(live["inputs"], 4),
            "outputs": plain(live.get("outputs") or {}, 4),
        }
        if live["error"]:
            card["error"] = live["error"]
        if live["status"] in (RunStatus.FAILED, RunStatus.STOPPED, RunStatus.REFUSED):
            card["last_steps"] = [brief_step(entry) for entry in trace[-4:]]
        else:
            card["trace"] = [entry["node"] for entry in trace]
        return card
