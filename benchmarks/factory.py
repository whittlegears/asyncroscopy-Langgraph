"""A seven-stage factory for workflows that a model writes.

A candidate is a library workflow: the model may only wire roles, steps and saved workflows, and no generated Python runs.
Gather -> Author -> Validate -> Export/evaluate (development seeds) -> Repair or freeze -> Holdout (once) -> Record.
The organisers' scorer runs the exported file in its own process; only development results go back to the author.
"""

import argparse
import asyncio
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from argparse import Namespace
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

sys.path.insert(0, str(Path(__file__).parent))
from write_workflows_with_model import author as make_author  # noqa: E402

from workflow_server.challenge import Task  # noqa: E402
from workflow_server.export import assemble  # noqa: E402
from workflow_server.library import Drafts, Library, Verdict, shipped_specs  # noqa: E402
from workflow_server.proving import miss  # noqa: E402
from workflow_server.roles import TextEnum  # noqa: E402
from workflow_server.save_training_data import TrainingLog  # noqa: E402
from workflow_server.server import make_server  # noqa: E402
from workflow_server.settings import from_raw  # noqa: E402


class Status(TextEnum):
    AUTHORING = "authoring"
    DEVELOPMENT_PASSED = "development_passed"
    HOLDOUT_PASSED = "holdout_passed"
    HOLDOUT_FAILED = "holdout_failed"
    EXHAUSTED = "exhausted"
    INFRASTRUCTURE_ERROR = "infrastructure_error"


class Campaign(TypedDict, total=False):
    task: Task
    brief: str
    attempt: int
    name: str
    problems: list[str]
    development: list[dict[str, Any]]
    frozen: str
    holdout: list[dict[str, Any]]
    status: Status
    history: list[dict[str, Any]]


class Factory:
    """One campaign per task. Override author, evaluate or the budgets to change how candidates are made or judged."""

    attempts = 8
    development_seeds = range(1, 6)
    holdout_seeds = range(101, 106)

    def __init__(self, options: Namespace) -> None:
        self.options = options
        self.out = Path(options.out)
        self.out.mkdir(parents=True, exist_ok=True)

    def gather(self, state: Campaign) -> Campaign:
        request = json.loads(Path(self.options.requests).read_text(encoding="utf-8"))[state["task"]]
        return {"brief": request, "attempt": 0, "history": [], "status": Status.AUTHORING}

    def author(self, state: Campaign) -> Campaign:
        attempt, name = state["attempt"] + 1, f"factory_{state['task']}_v{state['attempt'] + 1}"
        text = re.sub(r"named agent_\w+", f"named {name}", state["brief"])
        if attempt > 1:
            best = self.best(state["history"])
            text += f"\n\nThis is repair {attempt - 1} of {self.attempts - 1}."
            if best:
                text += (
                    f" The best candidate so far is {best['name']}. Improve it; do not start again. View it before you change anything, and keep the "
                    f"nodes that work. Its development results:\n{json.dumps(best['development'], indent=1)[:4000]}"
                )
            if not best or best["name"] != state["name"]:
                text += (
                    f"\nThe last candidate, {state['name']}, {'did no better' if best else 'failed'}. Its results:\n"
                    f"{json.dumps(state.get('problems') or state.get('development'), indent=1)[:2000]}"
                )
            text += f"\nSave the improved workflow as {name}."
        began = time.time()
        talk = asyncio.run(make_author(self.options).write(text))
        entry = {
            "attempt": attempt,
            "name": name,
            "seconds": round(time.time() - began, 1),
            "tool_calls": len(talk["calls"]),
            **talk.get("usage", {}),
            "summary": talk["report"][:600],
            "conversation": talk.get("conversation", ""),
        }
        return {"attempt": attempt, "name": name, "history": [*state["history"], entry]}

    def best(self, history: list[dict[str, Any]]) -> dict[str, Any] | None:
        """The candidate that came nearest on the development seeds; of two that are as good, the later one."""
        scored = [entry for entry in history if entry.get("development")]
        return max(
            reversed(scored),
            key=lambda entry: Verdict(
                "",
                "",
                [
                    {**case, "clean": case["passed"], "measured": json.loads(case.get("result") or "{}")}
                    for case in entry["development"]
                ],
            ).rank(),
            default=None,
        )

    def validate(self, state: Campaign) -> Campaign:
        library = Drafts.beside(Library(self.options.db))
        try:
            if not library.latest(state["name"]):
                return {"problems": [f"no workflow named {state['name']} was saved"]}
            problems = library.workflow(state["name"]).problems()
            if not problems:
                assemble(state["task"], library, state["name"])
        except ValueError as problem:
            problems = [str(problem)]
        finally:
            library.close()
            library.library.close()
        history = [*state["history"][:-1], {**state["history"][-1], "validation_problems": problems}]
        return {"problems": problems, "history": history}

    def evaluate(self, task: Task, name: str, seeds: range) -> list[dict[str, Any]]:
        """Export the candidate and run the organisers' scorer on it, in its own process."""
        library = Drafts.beside(Library(self.options.db))
        try:
            text, report = assemble(task, library, name)
        finally:
            library.close()
            library.library.close()
        folder = self.out / f"{task}_{name}_{seeds.start}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{task}.py").write_text(text, encoding="utf-8", newline="\n")
        began = time.time()
        with self.fresh_twin():
            done = self.score(folder, task, seeds)
        self.twin_seconds = round(time.time() - began, 1)
        (folder / "scorer.txt").write_text(done.stdout + done.stderr, encoding="utf-8")
        scored = folder / "result.json"
        runs = (
            json.loads(scored.read_text(encoding="utf-8"))["tasks"][task].get("runs", [])
            if scored.exists()
            else []
        )
        cases = [
            {
                "miss": miss(task, run),
                "seed": run.pop("seed"),
                "passed": bool(run.pop("ok")) and not run.get("error"),
                "seconds": run.pop("seconds"),
                "error": run.pop("error") or "",
                "result": json.dumps(run),
                "export_hash": report.export_hash,
            }
            for run in runs
        ]
        if len(cases) != len(seeds):
            raise RuntimeError(
                f"the scorer gave {len(cases)} results for {len(seeds)} seeds: {(done.stdout + done.stderr)[-600:]}"
            )
        return cases

    def score(self, folder: Path, task: Task, seeds: range) -> subprocess.CompletedProcess:
        command = [
            self.options.scorer_python,
            "-m",
            "mlm3.skills",
            str(folder.resolve()),
            "--seeds",
            str(len(seeds)),
            "--first-seed",
            str(seeds.start),
            "--port",
            str(self.options.port),
            "--tasks",
            str(task),
        ]
        return subprocess.run(
            command,
            cwd=self.options.challenges,
            capture_output=True,
            text=True,
            timeout=3600,
            env={**os.environ, "PYTHONPATH": self.options.client, "PYTHONUNBUFFERED": "1"},
        )

    @contextmanager
    def fresh_twin(self) -> Iterator[None]:
        """Start the twin anew for one evaluation, so no candidate inherits another's stage or optics state."""
        if not self.options.twin:
            yield
            return
        twin = subprocess.Popen(
            shlex.split(self.options.twin, posix=False),
            cwd=self.options.twin_dir or None,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(180):
                with socket.socket() as probe:
                    if probe.connect_ex(("127.0.0.1", self.options.port)) == 0:
                        break
                time.sleep(1)
            else:
                raise RuntimeError("the twin did not start")
            yield
        finally:
            twin.terminate()
            twin.wait(timeout=60)

    def develop(self, state: Campaign) -> Campaign:
        try:
            cases = self.evaluate(state["task"], state["name"], self.development_seeds)
        except (RuntimeError, subprocess.TimeoutExpired) as problem:
            return {"status": Status.INFRASTRUCTURE_ERROR, "problems": [str(problem)]}
        history = [
            *state["history"][:-1],
            {
                **state["history"][-1],
                "development": cases,
                "twin_seconds": getattr(self, "twin_seconds", None),
            },
        ]
        self.grade(state["history"][-1].get("conversation", ""), state["task"], state["name"], cases)
        return {"development": cases, "problems": [], "history": history}

    def grade(self, conversation: str, task: Task, name: str, cases: list[dict[str, Any]]) -> None:
        """Label the saved conversation with its development results only; holdout results never reach training data."""
        if conversation and self.options.training_data:
            TrainingLog(self.options.training_data).label(
                conversation,
                {
                    "task": str(task),
                    "workflow": name,
                    "seeds": [case["seed"] for case in cases],
                    "passed": sum(case["passed"] for case in cases),
                    "of": len(cases),
                },
            )

    def freeze(self, state: Campaign) -> Campaign:
        return {"frozen": state["development"][0]["export_hash"], "status": Status.DEVELOPMENT_PASSED}

    def holdout(self, state: Campaign) -> Campaign:
        try:
            cases = self.evaluate(state["task"], state["name"], self.holdout_seeds)
        except (RuntimeError, subprocess.TimeoutExpired) as problem:
            return {"status": Status.INFRASTRUCTURE_ERROR, "problems": [str(problem)]}
        if cases[0]["export_hash"] != state["frozen"]:
            return {
                "status": Status.INFRASTRUCTURE_ERROR,
                "problems": ["the holdout file is not the frozen one"],
            }
        self.holdout_twin_seconds = getattr(self, "twin_seconds", None)
        return {
            "holdout": cases,
            "status": Status.HOLDOUT_PASSED if all(c["passed"] for c in cases) else Status.HOLDOUT_FAILED,
        }

    def record(self, state: Campaign) -> Campaign:
        status = state["status"] if state["status"] != Status.AUTHORING else Status.EXHAUSTED
        kept = {key: value for key, value in state.items() if key != "brief"}
        history = state.get("history") or []
        kept["totals"] = {
            "candidates": len(history),
            "model_calls": sum(h.get("model_calls", 0) for h in history),
            "tokens_read": sum(h.get("tokens_read", 0) for h in history),
            "tokens_written": sum(h.get("tokens_written", 0) for h in history),
            "author_seconds": round(sum(h.get("seconds", 0) for h in history), 1),
            "twin_seconds": round(
                sum(h.get("twin_seconds") or 0 for h in history)
                + (getattr(self, "holdout_twin_seconds", None) or 0),
                1,
            ),
        }
        (self.out / f"{state['task']}.json").write_text(
            json.dumps({**kept, "status": status}, indent=1, default=str), encoding="utf-8"
        )
        return {"status": status}

    def after_validate(self, state: Campaign) -> str:
        if not state["problems"]:
            return "develop"
        return "author" if state["attempt"] < self.attempts else "record"

    def after_develop(self, state: Campaign) -> str:
        if state.get("status") == Status.INFRASTRUCTURE_ERROR:
            return "record"
        if all(case["passed"] for case in state["development"]):
            return "freeze"
        return "author" if state["attempt"] < self.attempts else "record"

    def graph(self) -> Any:
        made = StateGraph(Campaign)
        for name in ("gather", "author", "validate", "develop", "freeze", "holdout", "record"):
            made.add_node(name, getattr(self, name))
        made.add_edge(START, "gather")
        made.add_edge("gather", "author")
        made.add_edge("author", "validate")
        made.add_conditional_edges("validate", self.after_validate, ["develop", "author", "record"])
        made.add_conditional_edges("develop", self.after_develop, ["freeze", "author", "record"])
        made.add_edge("freeze", "holdout")
        made.add_edge("holdout", "record")
        made.add_edge("record", END)
        return made.compile()


def server_from_scratch(options: Namespace) -> Any:
    """The library server in this process, with every proven workflow for the tasks hidden, and the workflows that use
    them, so the model must write its own. It keeps its drafts in the file beside --db, which validate reads."""
    drafts = Drafts.beside(Library(options.db))

    def take_out(name: str) -> None:
        for user in drafts.parents(name):
            take_out(user["name"])
        if drafts.latest(name):
            drafts.delete(name)
            print("hidden from the model:", name, flush=True)

    for task in options.tasks:
        for one in drafts.library.proven(task):
            take_out(one["name"])
        take_out(task)
    if options.only_roles_and_steps:  # every workflow written by a person; the factory's own stay
        for name in shipped_specs():
            take_out(name)
    settings = from_raw(
        {"microscope": "twin", "servers": {"twin": {"autoscript": f"127.0.0.1:{options.port}"}}}
    )
    return make_server(drafts, settings)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the seven-stage factory for challenge tasks with a local model."
    )
    parser.add_argument("challenges", help="folder of the MLM3_Challenges repository")
    parser.add_argument("--tasks", nargs="+", default=[str(Task.TEM_AUTOFOCUS)])
    parser.add_argument("--db", required=True, help="library file that the library server at --server writes")
    parser.add_argument("--server", default="http://127.0.0.1:8016/mcp")
    parser.add_argument("--requests", default=str(Path(__file__).with_name("requests_tasks.json")))
    parser.add_argument("--port", type=int, default=7524, help="the twin's AutoScript port")
    parser.add_argument("--scorer-python", default=sys.executable)
    parser.add_argument("--client", default="", help="PYTHONPATH with the AutoScript client the twin expects")
    parser.add_argument(
        "--twin",
        default="",
        help="command that starts the twin; the factory starts it anew for every evaluation",
    )
    parser.add_argument("--twin-dir", default="", help="folder to start the twin in")
    parser.add_argument("--out", default="outputs/factory")
    parser.add_argument(
        "--training-data",
        default="outputs/training/factory.jsonl",
        help="JSON lines file for each conversation, labelled with its development results",
    )
    parser.add_argument("--model", default="gemma4:31b")
    parser.add_argument(
        "--url", default="http://127.0.0.1:11434", help="Ollama, or an OpenAI-compatible API ending in /v1"
    )
    parser.add_argument("--key-env", default="", help="environment variable that holds the API key")
    parser.add_argument("--turns", type=int, default=30)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--reply-limit", type=int, default=12000)
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="run the library server here and hide the proven workflows for the tasks; --server is then not used",
    )
    parser.add_argument(
        "--only-roles-and-steps",
        action="store_true",
        help="with --from-scratch, also hide every workflow in the repository, so the model wires roles and steps",
    )
    options = parser.parse_args()
    if options.from_scratch:
        options.server = server_from_scratch(options)
    factory = Factory(options)
    graph = factory.graph()
    for task in options.tasks:
        end = graph.invoke({"task": Task(task)}, {"recursion_limit": 6 * Factory.attempts + 10})
        print(f"{task}: {end['status']} after {end['attempt']} candidates", flush=True)


if __name__ == "__main__":
    main()
