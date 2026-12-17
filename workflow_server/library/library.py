"""The database of workflows: the proven ones in Library, and those being written in Drafts."""

import json
import os
import sqlite3
import threading
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..core.roles import TextEnum
from ..core.scope import plain
from ..core.walk_workflow import NodeKind, RunRecord, RunStatus, Spec, same_spec
from ..graph.graph import SKILL, Entry, Shelf, entry, name_rule
from .search import common, words

shipped = Path(__file__).parent / "workflows"
shipped_proofs = Path(__file__).parent / "proofs.json"
least_seeds = 3  # a proof needs a clean pass on at least this many seeds
tables = """
create table if not exists versions(
  name text, version integer, hash text, spec text, guide text, author text, request text, created real, deleted integer default 0,
  primary key(name, version));
create table if not exists runs(
  run_id text primary key, workflow text, hash text, backend text, inputs text, outputs text, status text, error text,
  started real, seconds real, role_calls integer, trace text, bench text default '', checked text default '');
create table if not exists tools(name text primary key, server text, card text, seen real);
create table if not exists vectors(item text, model text, hash text, vector blob, primary key(item, model));
create table if not exists lessons(id integer primary key, workflow text, problem text, fix text, created real);
create table if not exists proofs(name text, hash text, via text, task text, bench text, verdict text, created real, primary key(name, hash, via));
create table if not exists trials(id integer primary key, task text, workflow text, hash text, spec text, verdict text, created real);
create index if not exists runs_by_workflow on runs(workflow, started);
"""
Row = dict[str, Any]


class Author(TextEnum):
    """Who saved a version of a workflow."""

    SHIPPED = "shipped"
    AGENT = "agent"
    PERSON = "person"
    SKILL = "skill"


@dataclass(frozen=True)
class Verdict:
    """What a judge found when it ran a workflow as a task's skill on some seeds. Only a clean pass on every seed proves it."""

    task: str
    bench: str  # the twin or microscope that judged it, such as edmore-twin
    runs: list[Row] = field(default_factory=list)
    score: float = 0.0
    problems: list[str] = field(default_factory=list)  # why it could not be judged at all

    @property
    def proven(self) -> bool:
        """Whether the verdict proves the workflow: a clean pass on enough seeds."""
        return not self.problems and len(self.runs) >= least_seeds and all(run["clean"] for run in self.runs)

    def summary(self) -> str:
        """The verdict in one line."""
        if self.problems:
            return f"could not be judged on {self.bench}: {'; '.join(self.problems)}"
        passed, clean = sum(run["passed"] for run in self.runs), sum(run["clean"] for run in self.runs)
        return f"{passed}/{len(self.runs)} seeds passed, {clean} of them without a skill error, on {self.bench}; score {self.score:.3f}"

    def rank(self) -> tuple[int, int, int, bool, float]:
        """Larger is better: clean passes, then passes, then runs that finished, then whether it moved anything, then how near it came."""
        if self.problems or not self.runs:
            return (0, 0, -1, False, float("-inf"))
        misses = [run["miss"] for run in self.runs if run.get("miss") is not None]
        return (
            sum(run["clean"] for run in self.runs),
            sum(run["passed"] for run in self.runs),
            sum(not run["error"] for run in self.runs),
            not self.still(),
            -sum(misses) / len(misses) if misses else float("-inf"),
        )

    def still(self) -> bool:
        """Whether every seed ended where it started. Such a workflow can end nearer the goal than one that tries, so it ranks below it."""
        return bool(self.runs) and all(unmoved(run.get("measured") or {}) for run in self.runs)

    def details(self) -> str:
        """One line per seed, with what the judge measured."""
        if self.problems:
            return "could not be judged: " + "; ".join(self.problems)
        lines = []
        for run in self.runs:
            far = f", {run['miss']:.3g} times the limit" if run.get("miss") is not None else ""
            measured = f", measured {json.dumps(run['measured'])}" if run.get("measured") else ""
            lines.append(
                f"seed {run['seed']}: {'passed' if run['passed'] else 'FAILED'}{far}{measured}"
                + (f", error: {run['error'][:300]}" if run["error"] else "")
            )
        if self.still():
            lines.append(
                "Every seed ended exactly where it started. Either the workflow never set the value, or its restore list put it back."
            )
        return "\n".join(lines)

    def errors(self, most: int = 3) -> list[str]:
        """The first few different errors of the runs."""
        return list(dict.fromkeys(run["error"][:300] for run in self.runs if run["error"]))[:most]


def unmoved(measured: dict[str, Any]) -> bool:
    """Whether the judge measured the same value at the start and at the end, as with start_um and end_um."""
    ends = [
        (measured.get("start" + key[3:]), value) for key, value in measured.items() if key.startswith("end")
    ]
    return bool(ends) and all(start == end for start, end in ends)


def tried(spec: Spec | None, most: int = 1500) -> str:
    """The nodes of a workflow in one line each, to tell a later author what was tried."""
    lines = []
    for name, node in ((spec or {}).get("nodes") or {}).items():
        kind = next((kind for kind in NodeKind if kind in node), "?")
        given = f" with {json.dumps(node['with'])}" if node.get("with") else ""
        lines.append(f"{name}: {kind} {node.get(kind, '')}{given}"[:200])
    text = "\n".join(lines)
    return text if len(text) <= most else text[:most] + "\n[cut]"


def shipped_specs() -> dict[str, tuple[Spec, str]]:
    """Each workflow in the repository with its guide, by name.

    The folders only sort them. A workflow in one folder can use the roles and workflows of the other."""
    found = {}
    for path in sorted(shipped.rglob("*.json")):
        guide = path.with_suffix(".md")
        spec = json.loads(path.read_text(encoding="utf-8"))
        found[spec["name"]] = (spec, guide.read_text(encoding="utf-8") if guide.exists() else "")
    return found


def default_path() -> Path:
    """The library file: WORKFLOW_SERVER_DB, or workflows.db in ~/.workflow_server."""
    return Path(os.environ.get("WORKFLOW_SERVER_DB") or Path.home() / ".workflow_server" / "workflows.db")


def in_new_order(old: dict[str, Any], sent: dict[str, Any], merged: dict[str, Any]) -> dict[str, Any]:
    """The merged nodes in run order. Nodes run in the order listed, so a patch that lists every node gives the order,
    and one that adds a node without listing them all is refused: the new node would have no place."""
    listed = [name for name, node in sent.items() if node is not None]
    if set(listed) >= set(merged):
        return {name: merged[name] for name in listed}
    if set(merged) - set(old):
        raise ValueError(
            "a new node needs its place in the run order: send nodes with every node, in the order they run"
        )
    return merged


class Library:
    """The workflows that have been proven to work, with their runs, proofs and the tries that failed.

    It serves a version of a workflow only when a proof names it. New workflows are written in Drafts over a library,
    and admit copies one in when a judge saw it pass cleanly on every seed."""

    writable = False  # only Drafts takes new workflows

    def __init__(self, path: str | Path | None = None, seed: bool = True) -> None:
        self.home: Library = self  # where runs, tools, vectors, lessons, proofs and tries are kept
        self.path = str(path or default_path())
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        with self.lock, self.db:
            self.db.execute("pragma journal_mode=wal")
            self.db.executescript(tables)
            known = {row[1] for row in self.db.execute("pragma table_info(runs)")}
            for column in ("bench", "checked"):
                if column not in known:
                    self.db.execute(f"alter table runs add column {column} text default ''")
        if seed:
            self.seed()

    def close(self) -> None:
        """Close the database."""
        self.db.close()

    def rows(self, query: str, values: tuple | list = ()) -> list[Row]:
        """The rows of a query, as dicts."""
        with self.lock:
            return [dict(row) for row in self.db.execute(query, values).fetchall()]

    def seed(self) -> None:
        """Admit each shipped workflow whose proof in proofs.json still matches it, with the workflows it uses.

        A version held here before stays out, so a demoted or deleted workflow is not admitted again.
        In a library from before proofs existed, only a deleted version stays out."""
        proofs = json.loads(shipped_proofs.read_text(encoding="utf-8")) if shipped_proofs.exists() else {}
        if not proofs:
            return
        unmarked = self.rows("pragma user_version")[0]["user_version"] < 1
        before_proofs = unmarked and not self.rows("select 1 from proofs limit 1")
        source = Drafts(self, shipped=True)
        try:
            for found in proofs.values():
                name = found["workflow"]
                if (
                    source.latest(name)
                    and source.workflow(name).hash() == found["hash"]
                    and not self.held(name, found["hash"], deleted_only=before_proofs)
                ):
                    self.admit(source, name, Verdict(**found["verdict"]))
            with self.lock, self.db:
                self.db.execute("pragma user_version=1")
        finally:
            source.close()

    def served(self, alias: str) -> str:
        """The SQL test for a version that this library serves: one that a proof names."""
        return f"exists(select 1 from proofs p where p.name={alias}.name and p.hash={alias}.hash)"

    def held(self, name: str, workflow_hash: str, deleted_only: bool = False) -> bool:
        """Whether this library has held that version of name, or only a deleted one with deleted_only."""
        query = "select 1 from versions where name=? and hash=?" + (" and deleted=1" if deleted_only else "")
        return bool(self.rows(query, (name, workflow_hash)))

    def latest(self, name: str, version: int | None = None) -> Row | None:
        """The newest served version of name, or the given version. None when there is none."""
        query = f"select * from versions v where name=? and {self.served('v')} " + (
            "and version=?" if version else "order by version desc limit 1"
        )
        found = self.rows(query, (name, version) if version else (name,))
        if not found or (found[0]["deleted"] and not version):
            return None
        return {**found[0], "spec": json.loads(found[0]["spec"])}

    def spec(self, name: str) -> Spec | None:
        """The spec of the newest version of name, or None."""
        found = self.latest(name)
        return found["spec"] if found else None

    def workflow(self, name: str, version: int | None = None) -> Entry:
        """The workflow or agent name, ready to check and run."""
        found = self.latest(name, version)
        if not found:
            raise KeyError(
                f"there is no workflow {name!r}; workflows: {', '.join(s['name'] for s in self.all())}"
            )
        return entry(found["spec"], self)

    def all(self) -> list[Row]:
        """The newest served version of every workflow that is not deleted, by name."""
        return [
            {**row, "spec": json.loads(row["spec"])}
            for row in self.rows(
                f"select * from versions v where deleted=0 and {self.served('v')} "
                f"and version=(select max(version) from versions w where w.name=v.name and {self.served('w')}) order by name"
            )
        ]

    def record(self, name: str) -> dict[str, Any]:
        """How the runs of the newest version of name went, in all and on each bench."""
        workflow_hash = self.workflow(name).hash()
        rows = self.home.rows(
            "select status, seconds, backend, bench, checked from runs where workflow=? and hash=?",
            (name, workflow_hash),
        )
        done = [row for row in rows if row["status"] == RunStatus.DONE]
        benches: dict[str, dict[str, int]] = {}
        for row in rows:
            one = benches.setdefault(row["bench"] or row["backend"], {"runs": 0, "finished": 0, "checked": 0})
            one["runs"] += 1
            one["finished"] += row["status"] == RunStatus.DONE
            one["checked"] += bool(row["checked"])
        return {
            "hash": workflow_hash,
            "runs": len(rows),
            "finished": len(done),
            "benches": benches,
            "mean_seconds": round(sum(row["seconds"] for row in done) / len(done), 1) if done else None,
        }

    def tool(self, name: str) -> Spec | None:
        """The card of a connected tool, or None."""
        found = self.home.rows("select card from tools where name=?", (name,))
        return json.loads(found[0]["card"]) if found else None

    def tools(self) -> dict[str, Spec]:
        """The cards of every known connected tool, by name."""
        return {
            row["name"]: json.loads(row["card"])
            for row in self.home.rows("select name, card from tools order by name")
        }

    def save_tools(self, server: str, cards: dict[str, Spec]) -> None:
        """Replace the tool cards of server."""
        with self.home.lock, self.home.db:
            self.home.db.execute("delete from tools where server=?", (server,))
            self.home.db.executemany(
                "insert or replace into tools values(?,?,?,?)",
                [(name, server, json.dumps(card), time.time()) for name, card in cards.items()],
            )

    def vectors(self, model: str) -> dict[str, tuple[str, np.ndarray]]:
        """The kept search vectors of model, by item, with the hash of the text each was made from."""
        return {
            row["item"]: (row["hash"], np.frombuffer(row["vector"], np.float32))
            for row in self.home.rows("select item, hash, vector from vectors where model=?", (model,))
        }

    def save_vectors(self, model: str, rows: list[tuple[str, str, bytes]]) -> None:
        """Keep search vectors of model, as rows of item, text hash and vector bytes."""
        with self.home.lock, self.home.db:
            self.home.db.executemany(
                "insert or replace into vectors values(?,?,?,?)",
                [(item, model, text_hash, vector) for item, text_hash, vector in rows],
            )

    def history(self, name: str) -> dict[str, Any] | None:
        """The runs of a .md skill, from its timeline: how many, and the latest lines. None when name is no skill here."""
        return None

    def must_be_writable(self) -> None:
        """Refuse a change, unless this is Drafts."""
        if not self.writable:
            raise ValueError(
                "the library holds only proven workflows. Write the workflow in Drafts(library), then prove it: "
                f"a clean pass on {least_seeds} seeds admits it"
            )

    def create(
        self, spec: Spec, guide: str = "", author: Author = Author.AGENT, request: str = ""
    ) -> dict[str, Any]:
        """Save a new workflow, refused when the name is taken or the workflow has problems."""
        self.must_be_writable()
        workflow = entry(spec, self)
        if self.latest(workflow.name):
            raise ValueError(
                f"there is already a workflow named {workflow.name}; patch it or choose another name"
            )
        return self._store(workflow.check(), guide, author, request)

    def merged(self, name: str, changes: Spec | None = None) -> Spec:
        """The spec of name with changes put in. A key set to None is removed, also inside nodes and inputs."""
        spec = self.spec(name)
        if not spec:
            raise KeyError(f"there is no workflow {name!r}")
        for key, value in (changes or {}).items():
            if key == "name" and value != name:
                raise ValueError("patch cannot rename a workflow; create a new one")
            if key in ("nodes", "inputs", "outputs", "answer") and isinstance(value, dict):
                before = spec.get(key) or {}
                kept = {k: v for k, v in {**before, **value}.items() if v is not None}
                spec[key] = in_new_order(before, value, kept) if key == "nodes" else kept
            elif value is None:
                spec.pop(key, None)
            else:
                spec[key] = value
        return spec

    def breaks(self, workflow: Entry) -> list[str]:
        """The problems that this new version of workflow gives the workflows that use it."""
        book = Shelf({workflow.name: workflow.spec}, self)
        found = [
            (parent["name"], entry(parent["spec"], book).problems()) for parent in self.parents(workflow.name)
        ]
        return [
            f"this change breaks the workflow {name}, which uses it: {bad[0]}" for name, bad in found if bad
        ]

    def patch(
        self,
        name: str,
        changes: Spec | None = None,
        guide: str | None = None,
        author: Author = Author.AGENT,
        request: str = "",
    ) -> dict[str, Any]:
        """Save changes to name as a new version. A changed shipped workflow is saved under a new name."""
        self.must_be_writable()
        workflow = entry(self.merged(name, changes), self).check()
        now = self.latest(name)
        text = now["guide"] if guide is None else guide
        if same_spec(workflow.spec, now["spec"]) and text == now["guide"] and not changes:
            raise ValueError("the patch changes nothing")
        if author != Author.SHIPPED and self.is_shipped(name):
            return self.fork(workflow, text, author, request)
        for problem in self.breaks(workflow):
            raise ValueError(problem)
        return self._store(workflow, text, author, request)

    def is_shipped(self, name: str) -> bool:
        """True when name is a workflow that comes with the repository (workflow_server/workflows)."""
        return name in shipped_specs()

    def free_name(self, name: str) -> str:
        """The first name_2, name_3, ... that no workflow here has ever used."""
        used = {row["name"] for row in self.rows("select distinct name from versions")} | {
            row["name"] for row in self.all()
        }
        count = 2
        while f"{name[:60]}_{count}" in used:
            count += 1
        return f"{name[:60]}_{count}"

    def fork(self, workflow: Entry, guide: str, author: Author, request: str) -> dict[str, Any]:
        """Save a changed shipped workflow under a new name, so that the shipped one stays as the repository has it."""
        new = self.free_name(workflow.name)
        made = self._store(entry({**workflow.spec, "name": new}, self).check(), guide, author, request)
        return {
            **made,
            "kept": workflow.name,
            "note": f"{workflow.name} is a shipped workflow, so it was not changed; this version was saved as {new}. Run {new}",
        }

    def parents(self, name: str) -> list[Row]:
        """The workflows and agents that use name as a node, skill or tool."""
        return [
            row
            for row in self.all()
            if name in (row["spec"].get("tools") or [])
            or any(
                name in (node.get(NodeKind.WORKFLOW), node.get(NodeKind.AGENT), node.get(SKILL))
                for node in (row["spec"].get("nodes") or {}).values()
            )
        ]

    def delete(self, name: str) -> dict[str, Any]:
        """Mark the newest version of name deleted, refused while another workflow uses it."""
        if not self.latest(name):
            raise KeyError(f"there is no workflow {name!r}")
        users = [row["name"] for row in self.parents(name)]
        if users:
            raise ValueError(f"{name} is used by {', '.join(users)}")
        with self.lock, self.db:
            self.db.execute(
                "update versions set deleted=1 where name=? and version=(select max(version) from versions where name=?)",
                (name, name),
            )
        return {"name": name, "deleted": True}

    def _store(self, workflow: Entry, guide: str, author: Author, request: str) -> dict[str, Any]:
        """Save workflow as its next version, and give its name, version and hash."""
        if not name_rule.match(workflow.name):
            raise ValueError("bad name")
        if len(guide) > 100_000:
            raise ValueError("the guide may have at most 100000 characters")
        with self.lock, self.db:
            last = self.db.execute(
                "select coalesce(max(version), 0) from versions where name=?", (workflow.name,)
            ).fetchone()[0]
            made = {"name": workflow.name, "version": last + 1, "hash": workflow.hash()}
            self.db.execute(
                "insert into versions values(?,?,?,?,?,?,?,?,0)",
                (
                    workflow.name,
                    last + 1,
                    made["hash"],
                    json.dumps(workflow.spec),
                    guide,
                    author,
                    request,
                    time.time(),
                ),
            )
        return made

    def save_run(self, record: RunRecord) -> None:
        """Keep the record of a run."""
        columns = "run_id, workflow, hash, backend, inputs, outputs, status, error, started, seconds, role_calls, trace, bench"
        values = [
            record["run_id"],
            record["workflow"],
            record["hash"],
            record["backend"],
            json.dumps(plain(record["inputs"], None)),
            json.dumps(plain(record["outputs"], None)),
            record["status"],
            record["error"],
            record["started"],
            record.get("seconds"),
            record.get("role_calls"),
            json.dumps(record.get("trace", [])),
            record.get("bench") or "",
        ]
        with self.home.lock, self.home.db:
            self.home.db.execute(
                f"insert or replace into runs({columns}) values({','.join('?' * len(values))})", values
            )

    def save_progress(self, run_id: str, trace: list, seconds: float) -> None:
        """Keep the trace of a run that is still going, and the time it was last heard from."""
        with self.home.lock, self.home.db:
            self.home.db.execute(
                "update runs set trace=?, seconds=? where run_id=? and status=?",
                (json.dumps(plain(trace, None)), round(seconds, 2), run_id, RunStatus.RUNNING),
            )

    def end_lost_runs(self, quiet_s: float = 600.0) -> None:
        """Mark as failed the saved runs that are still running but were not heard from for quiet_s seconds:
        the server that ran them stopped."""
        with self.home.lock, self.home.db:
            self.home.db.execute(
                "update runs set status=?, error=? where status=? and started + coalesce(seconds, 0) < ?",
                (
                    RunStatus.FAILED,
                    "the workflow server stopped during this run, so it has no outputs; the trace shows how far it got",
                    RunStatus.RUNNING,
                    time.time() - quiet_s,
                ),
            )

    def check_run(self, run_id: str, person: str, note: str = "") -> Row:
        """Record that a person checked a finished run and found its result right, where no scorer can, as on a real microscope."""
        if not person.strip():
            raise ValueError("a check needs the name of the person who checked the run")
        run = self.home.run_record(run_id)
        if run["status"] != RunStatus.DONE:
            raise ValueError(f"run {run_id} ended {run['status']}; only a run that finished can be checked")
        checked = person.strip() + (f": {note.strip()}" if note.strip() else "")
        with self.home.lock, self.home.db:
            self.home.db.execute("update runs set checked=? where run_id=?", (checked, run_id))
        return {key: run[key] for key in ("run_id", "workflow", "hash", "bench")} | {"checked": checked}

    def runs(self, workflow: str | None = None, limit: int = 20) -> list[Row]:
        """The latest runs, of one workflow or of all, newest first, without their traces."""
        query = "select run_id, workflow, hash, backend, bench, checked, inputs, outputs, status, error, started, seconds, role_calls from runs "
        found = self.home.rows(
            query + ("where workflow=? " if workflow else "") + "order by started desc limit ?",
            (workflow, limit) if workflow else (limit,),
        )
        return [
            {**row, "inputs": json.loads(row["inputs"]), "outputs": json.loads(row["outputs"])}
            for row in found
        ]

    def versions(self, name: str) -> list[Row]:
        """The latest 20 versions that were saved here, newest first."""
        return self.rows(
            "select version, author, request, deleted from versions where name=? order by version desc limit 20",
            (name,),
        )

    def spec_of_run(self, run: Row) -> Spec | None:
        """The spec that a run used. A hash also covers the workflows inside, so the time of the run is the second way."""
        query = "select spec from versions where name=? and {} order by version desc limit 1"
        found = self.rows(query.format("hash=?"), (run["workflow"], run["hash"])) or self.rows(
            query.format("created<=?"), (run["workflow"], run["started"])
        )
        return json.loads(found[0]["spec"]) if found else None

    def run_record(self, run_id: str) -> Row:
        """The whole record of one run, with its trace."""
        found = self.home.rows("select * from runs where run_id=?", (run_id,))
        if not found:
            raise KeyError(f"there is no run {run_id!r}")
        return {**found[0], **{key: json.loads(found[0][key]) for key in ("inputs", "outputs", "trace")}}

    def add_lesson(self, workflow: str, problem: str, fix: str) -> None:
        """Keep a lesson: a problem and the fix that a run confirmed. A lesson kept before is not kept again."""
        if not problem.strip() or not fix.strip():
            raise ValueError("a lesson needs a problem and the fix that a run confirmed")
        with self.home.lock, self.home.db:
            if not self.home.db.execute(
                "select 1 from lessons where workflow=? and problem=? and fix=?", (workflow, problem, fix)
            ).fetchone():
                self.home.db.execute(
                    "insert into lessons(workflow, problem, fix, created) values(?,?,?,?)",
                    (workflow, problem, fix, time.time()),
                )

    def lessons(self, workflow: str = "", text: str = "") -> list[Row]:
        """The 10 newest lessons, for one workflow or all, that share a word with text when text is given."""
        found = self.home.rows(
            "select workflow, problem, fix from lessons where ?='' or workflow=? order by id desc",
            (workflow, workflow),
        )
        wanted = set(words(text)) - common
        return [row for row in found if not wanted or wanted & set(words(" ".join(row.values())))][:10]

    def admit(self, source: "Library", name: str, verdict: Verdict) -> list[str]:
        """Copy workflow name from source into this library with every workflow it uses, proven by verdict.

        Returns the names that got a new version. A proven workflow that others here use keeps its version,
        because their proofs were for that version; a change to it must take a new name."""
        if not verdict.proven:
            raise ValueError(f"{name} is not proven: {verdict.summary()}")
        members = {one.name: one for one in source.workflow(name).check().tree() if source.latest(one.name)}
        self._refuse_changed_in_use(members)
        stored = []
        for member, one in members.items():
            now = self.latest(member)
            if not now or now["hash"] != one.hash():
                row = source.latest(member)
                self._store(one, row["guide"], Author(row["author"]), row["request"] or "")
                stored.append(member)
            self._add_proof(member, one.hash(), name, verdict)
        return stored

    def _refuse_changed_in_use(self, members: dict[str, Entry]) -> None:
        """Refuse members that differ from the proven version that other workflows here use."""
        for member, one in members.items():
            now = self.latest(member)
            if not now or now["hash"] == one.hash():
                continue
            users = [row["name"] for row in self.parents(member) if row["name"] not in members]
            if users:
                raise ValueError(
                    f"{member} differs from the proven version that {', '.join(users)} use. Save the change under a new name"
                )

    def _add_proof(self, name: str, workflow_hash: str, via: str, verdict: Verdict) -> None:
        """Keep the proof that verdict gives this version of name, as a member of the workflow via."""
        with self.home.lock, self.home.db:
            self.home.db.execute(
                "insert or replace into proofs values(?,?,?,?,?,?,?)",
                (
                    name,
                    workflow_hash,
                    via,
                    verdict.task,
                    verdict.bench,
                    json.dumps(asdict(verdict)),
                    time.time(),
                ),
            )

    def demote(self, name: str) -> list[str]:
        """Take away every proof that workflow name earned. Returns the workflows this library no longer serves."""
        before = {row["name"] for row in self.all()}
        with self.home.lock, self.home.db:
            self.home.db.execute("delete from proofs where via=?", (name,))
        return sorted(before - {row["name"] for row in self.all()})

    def proof(self, name: str) -> Row | None:
        """How the version of name that is served here was proven, or None for a draft.

        The hash is that of the workflow as it would run now, so a changed workflow or skill inside it makes it a draft."""
        try:
            now_hash = self.workflow(name).hash() if self.latest(name) else ""
        except (KeyError, ValueError):
            return None
        found = (
            self.home.rows(
                "select via, task, bench, verdict from proofs where name=? and hash=? order by via=name desc",
                (name, now_hash),
            )
            if now_hash
            else []
        )
        if not found:
            return None
        verdict = Verdict(**json.loads(found[0]["verdict"]))
        return {
            "task": verdict.task,
            "bench": verdict.bench,
            "via": found[0]["via"],
            "found": verdict.summary(),
        }

    def proven(self, task: str) -> list[Row]:
        """The workflows proven as the skill for task, best score first."""
        served = {row["name"]: row["hash"] for row in self.all()}
        rows = self.home.rows("select name, hash, verdict from proofs where task=? and via=name", (task,))
        found = [
            {"name": row["name"], "verdict": Verdict(**json.loads(row["verdict"]))}
            for row in rows
            if served.get(row["name"]) == row["hash"]
        ]
        return sorted(found, key=lambda one: -one["verdict"].score)

    def add_trial(self, source: "Library", name: str, verdict: Verdict) -> None:
        """Keep a try that did not prove itself: what it was and what the judge found. It is a note, not a workflow."""
        row = source.latest(name)
        with self.home.lock, self.home.db:
            self.home.db.execute(
                "insert into trials(task, workflow, hash, spec, verdict, created) values(?,?,?,?,?,?)",
                (
                    verdict.task,
                    name,
                    row["hash"] if row else "",
                    json.dumps(row["spec"] if row else None),
                    json.dumps(asdict(verdict)),
                    time.time(),
                ),
            )

    def tries(self, task: str, name: str) -> list[tuple[Spec, Verdict]]:
        """Each failed try at task that was saved as workflow name, oldest first, as it was written."""
        found = self.home.rows(
            "select spec, verdict from trials where task=? and workflow=? and spec!='null' order by id",
            (task, name),
        )
        return [(json.loads(row["spec"]), Verdict(**json.loads(row["verdict"]))) for row in found]

    def trials(self, task: str = "", text: str = "", most: int = 3) -> list[Row]:
        """The latest tries that failed, for task or with words of text, newest first."""
        found = self.home.rows(
            "select task, workflow, spec, verdict, created from trials where ?='' or task=? order by id desc limit 200",
            (task, task),
        )
        wanted = set(words(text)) - common
        tries = []
        for row in found:
            spec, verdict = json.loads(row["spec"]), Verdict(**json.loads(row["verdict"]))
            if wanted and not wanted & set(
                words(f"{row['task']} {row['workflow']} {(spec or {}).get('description', '')}")
            ):
                continue
            tries.append(
                {
                    "task": row["task"],
                    "workflow": row["workflow"],
                    "tried": tried(spec),
                    "found": verdict.summary(),
                    "errors": verdict.errors(),
                }
            )
            if len(tries) == most:
                break
        return tries


class Drafts(Library):
    """Workflows being written, over a library of proven ones. Each proven workflow can be a node of a draft.

    Drafts stay out of the library; prove one to admit it. delete here only hides a proven workflow from these drafts."""

    writable = True

    def __init__(self, library: Library, path: str | Path = ":memory:", shipped: bool = False) -> None:
        self.library, self.hidden = library, set[str]()
        self.skill_cards: dict[str, dict[str, Any]] = {}
        self.broken_skills: dict[str, str] = {}
        self.skills_lock = threading.Lock()
        super().__init__(path, seed=False)
        self.home = library.home
        if shipped:
            self.add_shipped()

    @classmethod
    def beside(cls, library: Library, shipped: bool = False) -> "Drafts":
        """The drafts that the MCP server keeps in a file next to the library, so they last until they are proven."""
        return cls(
            library,
            ":memory:" if library.path == ":memory:" else Path(library.path).with_suffix(".drafts.db"),
            shipped,
        )

    def served(self, alias: str) -> str:
        """Drafts serves every version, proven or not."""
        return "1"

    def add_shipped(self) -> None:
        """Each workflow in the repository that the library does not serve as it is there, to work on and prove."""
        specs = shipped_specs()
        book = Shelf({name: spec for name, (spec, _) in specs.items()}, self)
        for name, (spec, guide) in specs.items():
            mine = self.own(name)
            if mine and mine["author"] != Author.SHIPPED:
                try:
                    moved = self.fork(
                        entry(mine["spec"], self),
                        mine["guide"],
                        Author(mine["author"]),
                        mine["request"] or "",
                    )
                    note = f"its patched version is now {moved['name']}"
                except (KeyError, ValueError) as problem:
                    note = (
                        f"its patched version could not be moved ({problem}); it stays in the version history"
                    )
                self._store(entry(spec, book).check(), guide, Author.SHIPPED, "")
                warnings.warn(f"{name} is shipped again as the repository has it; {note}", stacklevel=2)
                continue
            now = mine or self.library.latest(name)
            if not now or now["spec"] != spec or now["guide"] != guide:
                self._store(entry(spec, book).check(), guide, Author.SHIPPED, "")

    def add_skills(self, cards: list[dict[str, Any]], broken: dict[str, str] | None = None) -> list[str]:
        """Make the skill drafts match the skill files, one caller at a time. Give why each skill was left out."""
        with self.skills_lock:
            return self._add_skills(cards, broken)

    def _add_skills(self, cards: list[dict[str, Any]], broken: dict[str, str] | None = None) -> list[str]:
        """Make the skill drafts match the files: store new specs and drop skills whose file is gone.

        Drafts of the broken files stay as they were. Give why each skill that stayed out was left out."""
        self.skill_cards = {str(card["spec"].get("name", "")): card for card in cards}
        self.broken_skills = dict(broken or {})
        problems = {name: f"skill {why}" for name, why in self.broken_skills.items()}
        self._store_skills(problems)
        self._drop_gone_skills(problems)
        return [problems[name] for name in sorted(problems)]

    def _store_skills(self, problems: dict[str, str]) -> None:
        """Store each skill spec that changed, and put the reason in problems for each one left out.

        A skill may name a skill that comes after it, so the skills are tried again while more get in."""
        waiting = {name: card["spec"] for name, card in self.skill_cards.items()}
        while waiting:
            before = len(waiting)
            for name, spec in list(waiting.items()):
                now = self.latest(name)
                if self.is_shipped(name):
                    problems[name] = f"skill {name} has the name of a shipped entry, so it was left out"
                    continue
                if now and now["author"] != Author.SKILL:
                    problems[name] = (
                        f"skill {name} has the name of a {now['author']} entry, so it was left out"
                    )
                    continue
                if not now or now["spec"] != spec:
                    try:
                        self._store(entry(spec, self).check(), now["guide"] if now else "", Author.SKILL, "")
                    except (KeyError, TypeError, ValueError) as problem:
                        problems[name] = f"skill {name}: {problem.args[0] if problem.args else problem}"
                        continue
                problems.pop(name, None)
                del waiting[name]
            if len(waiting) == before:
                break

    def _drop_gone_skills(self, problems: dict[str, str]) -> None:
        """Delete the skills whose file is gone. A skill that another skill uses stays, with the reason in problems."""
        on_disk = {*self.skill_cards, *self.broken_skills}
        gone = [
            row["name"]
            for row in super().all()
            if row["author"] == Author.SKILL and row["name"] not in on_disk
        ]
        while gone:
            used = []
            for name in gone:
                try:
                    self.delete(name)
                except ValueError as problem:
                    used.append(name)
                    problems[name] = f"the file of skill {name} is gone, but {problem}"
            if len(used) == len(gone):
                break
            for name in set(gone) - set(used):
                problems.pop(name, None)
            gone = used

    def history(self, name: str) -> dict[str, Any] | None:
        """The run count and timeline of the .md skill name, or None."""
        card = self.skill_cards.get(name)
        return {"runs": card["runs"], "timeline": card["timeline"]} if card else None

    def go_back(self, spec: Spec) -> None:
        """Make spec, an earlier version of a draft, the newest version again."""
        now = self.own(spec["name"])
        if not now or now["spec"] != spec:
            self._store(
                entry(spec, self).check(), now["guide"] if now else "", Author.AGENT, "the best try so far"
            )

    def own(self, name: str) -> Row | None:
        """The newest draft of name, and not the proven workflow."""
        return None if name in self.hidden else super().latest(name)

    def latest(self, name: str, version: int | None = None) -> Row | None:
        """The newest draft of name, or else the proven version in the library."""
        if name in self.hidden:
            return None
        return super().latest(name, version) or self.library.latest(name, version)

    def all(self) -> list[Row]:
        """The drafts and the proven workflows, a draft in place of a proven workflow of the same name."""
        rows = {row["name"]: row for row in self.library.all()} | {row["name"]: row for row in super().all()}
        return [rows[name] for name in sorted(rows) if name not in self.hidden]

    def delete(self, name: str) -> dict[str, Any]:
        """Delete the draft of name and hide the proven workflow name from these drafts."""
        done = super().delete(name)
        self.hidden.add(name)
        return done

    def _store(self, workflow: Entry, guide: str, author: Author, request: str) -> dict[str, Any]:
        """Save a draft and show its name again if it was hidden."""
        self.hidden.discard(workflow.name)
        return super()._store(workflow, guide, author, request)
