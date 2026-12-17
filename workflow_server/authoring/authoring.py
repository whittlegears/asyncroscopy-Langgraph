"""What the server's tools find_nodes, view_workflow and draft_workflow answer, and the lessons that runs leave.

Each answer is a Reply that a model reads. It has ok, and next says what to do with it. A refusal has problems.
"""

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

from ..core.roles import TextEnum
from ..core.scope import plain
from ..core.walk_workflow import RunRecord, RunStatus, Spec, same_spec
from ..graph.graph import Agent, Entry, Workflow, entry, is_agent
from ..graph.graph_checks import close_to
from ..library import units
from ..library.library import Author, Library, Row
from ..library.node_cards import FoundKind, Here, Reply, entry_card, items, proven, say, show_item, tests
from ..library.search import Finder, Item
from .read_spec import read_spec

if TYPE_CHECKING:
    from .skill_source import Skills

manual_name = "write_a_workflow"
manual = Path(__file__).parent / "guides" / f"{manual_name}.md"
manual_marker = "<!-- The parts below are read one at a time. -->"
shares = (((FoundKind.WORKFLOW, FoundKind.AGENT), 3), ((FoundKind.ROLE,), 2), ((FoundKind.STEP,), 2))
parts = ("guide", "spec", "mermaid", "lessons", "runs", "versions", "timeline")
longest_guide = 6000

after_find = (
    "closest first, not always a fit. Run a fitting workflow with run_workflow; check inputs_from_request, "
    "the request's lengths in metres. Cards give names only: view_workflow with a workflow's name gives units and "
    "defaults, and find_nodes with the exact name of a step, role or tool gives its units and docs. "
    'Nodes: {"act": role, "with": {...}}, {"read": role}, {"step": name}, {"tool": name}, {"agent": name}, '
    f'{{"workflow": name}}. The manual is view_workflow with name {manual_name}'
)
after_save = (
    "saved as a draft. Test it with test_workflow and an expect that states the goal. "
    "If the run fails, patch the workflow and say in reason what was wrong. "
    "It joins the library only when it passes a task's judge without an error on every seed"
)
or_use_similar = ". If one of the similar ones already does this task, delete yours and use that one"
after_skill = (
    "It is also saved as a .md skill. Each run of it adds a line to its timeline: read them with view_workflow part timeline, "
    "and patch its skill with a ## Lessons section that says what the failures and successes teach. A changed skill must be proven again"
)


class Action(TextEnum):
    """What draft_workflow can do."""

    CREATE = "create"
    PATCH = "patch"
    DELETE = "delete"
    CHECK = "check"


def fail(problems: str | Iterable[str], next: str) -> Reply:
    """A refusal: the problems, and what to do next."""
    return {
        "ok": False,
        "problems": [problems] if isinstance(problems, str) else list(problems),
        "next": next,
    }


empty_library = (
    "the library has no workflows yet. Write one from roles and steps: call find_nodes with the task in plain words "
    "and leave kind empty"
)


def find(
    library: Library,
    finder: Finder,
    query: str = "",
    kind: str = "",
    limit: int = 10,
    here: Here = None,
) -> Reply:
    """Answer find_nodes: everything when query is empty, else the cards that fit it best."""
    kind = str(kind or "").strip().lower().rstrip("s")
    if kind and kind not in list(FoundKind):
        return fail(f"there is no kind {kind!r}", f"use one of {', '.join(FoundKind)}, or leave kind empty")
    everything = [item for item in items(library) if kind in ("", item["kind"])]
    query = str(query or "").strip()
    if not query:
        return list_all(library, everything, here)
    chosen, how = choose(finder, query, everything, limit)
    if not chosen:
        again = (
            empty_library
            if kind and not library.all()
            else "search again in other words, or leave the query empty to list all names"
        )
        return fail(f"nothing matches {query!r}", f"{again}. Search was {how}")
    reply = {"ok": True, "best": [f"{item['kind']} {item['name']}" for item in chosen], "search": how}
    named = set(re.findall(r"[\w.]+", query))
    for word in FoundKind:
        shown = [
            with_request(show_item(library, item, here, short=item["name"] not in named), item, query)
            for item in chosen
            if item["kind"] == word
        ]
        if shown or word is FoundKind.WORKFLOW:
            reply[f"{word}s"] = shown
    lessons, tries = library.lessons(text=query)[:3], library.trials(text=query)
    reply.update(about_here(here))
    if lessons:
        reply["lessons"] = lessons
    if tries:
        reply["failed_tries"] = tries
    return {**reply, "next": after_find}


def list_all(library: Library, everything: list[Item], here: Here) -> Reply:
    """The names of everything, with full cards for the workflows, those that can run now first."""
    cards = [
        entry_card(library, item["row"], here) for item in everything if item["kind"] == FoundKind.WORKFLOW
    ]
    reply = {"ok": True, **about_here(here), "workflows": sorted(cards, key=ready_first)}
    for word in (FoundKind.AGENT, FoundKind.ROLE, FoundKind.STEP):
        reply[f"{word}s"] = {item["name"]: item["about"] for item in everything if item["kind"] == word}
    tools: dict[str, list[str]] = {}
    for item in everything:
        if item["kind"] == FoundKind.TOOL:
            tools.setdefault(item["card"]["server"], []).append(item["card"]["tool"])
    reply = {
        key: value
        for key, value in {**reply, "tools": tools}.items()
        if value not in ({}, []) or key == "workflows"
    }
    if not cards and not library.all():
        return {**reply, "next": empty_library}
    return {
        **reply,
        "next": 'call find_nodes with the task, or with exact names such as "optics.focus contrast", '
        "to see inputs and outputs",
    }


def choose(finder: Finder, query: str, everything: list[Item], limit: int) -> tuple[list[Item], str]:
    """The items whose exact names are in the query. If it has other words too, then also the items that fit it best."""
    by_name: dict[str, list[Item]] = {}
    for item in everything:
        by_name.setdefault(item["name"], []).append(item)
    asked = re.split(r"[\s,]+", query)
    named = list(dict.fromkeys(word for word in asked if word in by_name))
    chosen = [item for word in named for item in by_name[word]]
    if named and len(named) >= len(asked):
        return chosen, "by name"
    order, how = finder.rank(query, everything)
    ranked = fitted_first(query, [everything[i] for i in order if everything[i] not in chosen])
    sure = [
        item for kinds, places in shares for item in [one for one in ranked if one["kind"] in kinds][:places]
    ]
    room = max(0, limit - len(chosen) - len(sure))
    others = [item for item in ranked if item not in sure][:room]
    return chosen + [item for item in ranked if item in sure or item in others], how


def about_here(here: Here) -> Reply:
    """What the config says an author must know about the connected microscope, such as its backlash."""
    if not here or not here.get("notes"):
        return {}
    return {"this_microscope": f"{here.get('bench') or 'the microscope'}: {here['notes']}"}


def ready_first(card: Reply) -> tuple[int, int, str]:
    """Sort key: workflows that can run now first, then by how many servers they need."""
    return ({True: 0, None: 1, False: 2}[card["can_run"]], len(card.get("servers") or ()), card["name"])


def fitted_first(query: str, ranked: list[Item]) -> list[Item]:
    """Of the top three workflows and agents, the first whose length inputs take exactly the lengths in the request goes first."""
    runs = [item for item in ranked if item["kind"] in (FoundKind.WORKFLOW, FoundKind.AGENT)][:3]
    best = next(
        (item for item in runs if units.fit(query, item["row"]["spec"].get("inputs") or {}) is not None), None
    )
    return (
        ranked if best is None or best is runs[0] else [best] + [item for item in ranked if item is not best]
    )


def with_request(card: Reply, item: Item, query: str) -> Reply:
    """A workflow card gets the inputs read from the request, in metres, when they fit it."""
    if item["kind"] not in (FoundKind.WORKFLOW, FoundKind.AGENT) or not query:
        return card
    found = units.fit(query, item["row"]["spec"].get("inputs") or {})
    return {**card, "inputs_from_request": found} if found else card


def view(library: Library, name: str, part: str = "", skills: "Skills | None" = None) -> Reply:
    """Answer view_workflow: a summary of one workflow or agent, or one part of it."""
    name, part = str(name or "").strip(), str(part or "").strip()
    if name == manual_name:
        return view_manual(part)
    row = library.latest(name)
    if not row:
        names = [found["name"] for found in library.all()]
        return fail(
            f"there is no workflow {name!r}.{close_to(name, names)}",
            f"workflows: {', '.join(names) or 'none'}. The authoring manual is {manual_name}",
        )
    if not part:
        return summary(library, row)
    found = view_part(library, row, part, skills)
    if found is None:
        known = [*parts, *(row["spec"].get("nodes") or {})]
        return fail(f"{name} has no part {part!r}", f"use one of: {', '.join(known)}")
    return {"ok": True, "name": name, "version": row["version"], **found}


def view_part(library: Library, row: Row, part: str, skills: "Skills | None" = None) -> Reply | None:
    """One part of a workflow or agent, or None when it has no such part."""
    name, spec = row["name"], row["spec"]
    if part in (spec.get("nodes") or {}):
        return {"part": part, "node": spec["nodes"][part]}
    if part == "timeline":
        if not skills or row["author"] != Author.SKILL:
            return {
                "timeline": [],
                "note": f"{name} is not a .md skill, so it keeps no timeline; see part runs",
            }
        try:
            return {"timeline": skills.timeline(name)}
        except Exception as problem:
            return {"timeline": [], "note": f"the skills server did not answer: {problem}"}
    if part == "guide":
        return {"guide": row["guide"]}
    if part == "spec":
        return {"spec": spec}
    if part == "lessons":
        return {"lessons": library.lessons(name)}
    if part == "versions":
        return {"versions": library.versions(name)}
    if part == "runs":
        shown = ("run_id", "status", "inputs", "outputs", "error", "seconds", "backend", "bench", "checked")
        runs = [{**run, "outputs": plain(run["outputs"], 6)} for run in library.runs(name, 5)]
        return {"runs": [{key: run[key] for key in shown} for run in runs]}
    if part == "mermaid" and not is_agent(spec):
        try:
            return {"mermaid": entry(spec, library).mermaid()}
        except (KeyError, ValueError):
            return None
    return None


def summary(library: Library, row: Row) -> Reply:
    """What view_workflow shows of a workflow or agent when no part is asked for."""
    name, spec, guide = row["name"], row["spec"], row["guide"]
    try:
        record, workflow_hash = tests(library, name), entry(spec, library).hash()
    except (KeyError, ValueError) as problem:
        record, workflow_hash = say(problem), row["hash"]
    if len(guide) > longest_guide:
        guide = guide[:longest_guide] + "\n[cut; view part guide for all of it]"
    reply = {
        "ok": True,
        "name": name,
        "version": row["version"],
        "hash": workflow_hash,
        "description": spec["description"],
        "proven": proven(library, name),
        "inputs": spec.get("inputs") or {},
        "guide": guide,
        "tests": record,
    }
    if is_agent(spec):
        shown = ("skill", "tools", "answer", "model", "max_turns")
        reply.update({key: spec[key] for key in shown if spec.get(key)}, kind=FoundKind.AGENT)
    else:
        shown = {key: spec[key] for key in ("nodes", "edges", "outputs", "restore") if spec.get(key)}
        reply.update(shown)
    lessons = library.lessons(name)[:3]
    if lessons:
        reply["lessons"] = lessons
    more = f"start it with run_workflow. For more, give part: {', '.join(parts)} or a node name"
    return {**reply, "next": more}


def sections(text: str) -> dict[str, str]:
    """The parts of a Markdown text, by the title of their heading."""
    found = re.split(r"^## (.+)$", text, flags=re.M)
    return dict(zip([title.strip() for title in found[1::2]], [body.strip() for body in found[2::2]]))


def view_manual(part: str) -> Reply:
    """The core of the manual, or one part of it. The parts after the marker come only when asked for, to save context."""
    text = manual.read_text(encoding="utf-8")
    if part.lower() in ("", "guide", "spec"):
        return {"ok": True, "name": manual_name, "guide": text.split(manual_marker)[0].strip()}
    for title, body in sections(text).items():
        if part.lower() in title.lower():
            return {"ok": True, "name": manual_name, "part": title, "guide": body}
    return fail(f"the manual has no part {part!r}", f"use one of: {', '.join(sections(text))}")


def manage(
    library: Library,
    action: str,
    name: str = "",
    spec: Any = None,
    guide: str | None = None,
    reason: str = "",
    author: Author = Author.AGENT,
    finder: Finder | None = None,
    skills: "Skills | None" = None,
) -> Reply:
    """Answer draft_workflow: create, patch, delete or check one workflow or agent.

    With skills, a new agent, or a change to a .md skill, is written to the skills server as well."""
    action, name = str(action or "").strip().lower(), str(name or "").strip()
    if action not in list(Action):
        return fail(f"there is no action {action!r}", f"use one of: {', '.join(Action)}")
    try:
        spec = read_spec(spec, name)
    except ValueError as problem:
        return fail(say(problem), "nothing was saved. Send spec again as one JSON object")
    inside = spec.pop("guide", None)
    guide = guide if guide is not None else inside if isinstance(inside, str) else None
    name = name or str(spec.get("name", ""))
    if name == manual_name:
        return fail(f"{manual_name} is the manual's name", "choose another name")
    if skills and library.writable:
        skills.sync(library)
    if not name and action in (Action.PATCH, Action.DELETE):
        return fail(
            f"name is missing: give name, the workflow to {action}",
            f"call draft_workflow {action} again with name",
        )
    if action == Action.DELETE:
        return remove(library, name)
    exists = library.latest(name)
    refused = refuse(library, action, name, spec, guide, bool(exists)) or refuse_skill(
        library, action, name, exists, skills
    )
    if refused:
        return refused
    workflow, bad = build_draft(library, name, spec, exists)
    if bad:
        return fail(bad, how_to_fix(action, bool(exists)))
    notes = draft_notes(library, workflow, None if exists else finder)
    if action == Action.CHECK:
        return checked(workflow, notes, bool(exists))
    if exists and same_spec(workflow.spec, exists["spec"]) and guide in (None, exists["guide"]):
        return fail(
            "the patch changes nothing",
            "send the nodes, edges, inputs, outputs or guide that must be different",
        )
    return save_draft(library, name, workflow, spec, guide, reason, author, exists, notes, skills)


def build_draft(
    library: Library, name: str, spec: Spec, exists: Row | None
) -> tuple[Entry | None, list[str]]:
    """The draft as a workflow or agent, and its problems. A patch is merged into the latest version first."""
    try:
        workflow = entry(library.merged(name, spec) if exists else {"name": name, **spec}, library)
        defaults = workflow.wired_defaults() if isinstance(workflow, Workflow) else {}
        if defaults:
            inputs = {
                key: {**rule, "default": defaults[key]} if key in defaults else rule
                for key, rule in workflow.inputs.items()
            }
            workflow = entry({**workflow.spec, "inputs": inputs}, library)
        bad = workflow.problems() or (
            library.breaks(workflow) if exists and not library.is_shipped(name) else []
        )
    except (KeyError, TypeError, ValueError) as problem:
        return None, [say(problem)]
    return workflow, bad


def checked(workflow: Entry, notes: Reply, exists: bool) -> Reply:
    """Answer draft_workflow check for a valid draft, which is not saved."""
    save = Action.PATCH if exists else Action.CREATE
    more = f"it is valid but not saved. Call draft_workflow with action {save} to save it"
    return {
        "ok": True,
        "name": workflow.name,
        "hash": workflow.hash(),
        "saved": False,
        **notes,
        "next": more,
    }


def save_draft(
    library: Library,
    name: str,
    workflow: Entry,
    spec: Spec,
    guide: str | None,
    reason: str,
    author: Author,
    exists: Row | None,
    notes: Reply,
    skills: "Skills | None",
) -> Reply:
    """Save a valid draft as a new workflow or a new version. An agent is also written as a .md skill when it can be."""
    as_skill = (
        bool(skills) and isinstance(workflow, Agent) and (not exists or exists["author"] == Author.SKILL)
    )
    if as_skill:
        if not exists and library.is_shipped(name):
            return fail(f"{name} is the name of a shipped entry", "nothing was saved. Choose another name")
        if not skills.synced:
            return fail(
                "the skills server did not answer, so no skill file can change now",
                "nothing was saved. Try again when the skills server is back",
            )
        try:
            spec = skills.save(workflow.spec)["spec"]
        except Exception as problem:
            return fail(say(problem), "nothing was saved")
        spec = replacing(exists["spec"], spec) if exists else spec
        author = Author.SKILL
    try:
        if exists:
            made = library.patch(name, spec, guide, author, reason)
        else:
            made = library.create(spec if as_skill else workflow.spec, guide or "", author, reason)
    except (KeyError, ValueError) as problem:
        return fail(say(problem), "nothing was saved")
    if made.get("kept"):
        return {
            "ok": True,
            **made,
            **notes,
            "next": f"saved as {made['name']}; the shipped {made['kept']} is unchanged. "
            f"Test it with test_workflow and name {made['name']}, and patch {made['name']} from now on",
        }
    more = (or_use_similar if notes.get("similar") else "") + (f". {after_skill}" if as_skill else "")
    return {"ok": True, **made, **notes, "next": after_save + more}


def refuse(library: Library, action: str, name: str, spec: Spec, guide: Any, exists: bool) -> Reply | None:
    """The answer to a request that cannot be done whatever the workflow holds, or None."""
    if action == Action.PATCH and not exists:
        names = [row["name"] for row in library.all()]
        return fail(
            f"there is no workflow {name!r} to patch.{close_to(name, names)}",
            f"use action create for a new workflow. Workflows: {', '.join(names) or 'none'}",
        )
    if action == Action.CREATE and exists:
        return fail(
            f"there is already a workflow named {name}",
            "use action patch to change it, or choose another name",
        )
    if guide is not None and not isinstance(guide, str):
        return fail("guide must be Markdown text", "nothing was saved. Send guide as text")
    if guide is not None and len(guide) > 100_000:
        return fail("the guide may have at most 100000 characters", "nothing was saved. Send a shorter guide")
    if not spec and guide is None:
        return fail(
            "spec is missing",
            f"send the workflow as an object in spec. Call view_workflow with name {manual_name} for the format",
        )
    return None


def replacing(old: Spec, new: Spec) -> Spec:
    """The changes that turn old into new. Library.merged keeps what a patch leaves out, so each removal is a None."""
    merged_keys = ("nodes", "inputs", "outputs", "answer")
    changes: Spec = {key: None for key in old if key not in new}
    for key, value in new.items():
        if key in merged_keys and isinstance(value, dict) and isinstance(old.get(key), dict):
            value = {**{part: None for part in old[key] if part not in value}, **value}
        changes[key] = value
    return changes


def refuse_skill(
    library: Library, action: str, name: str, exists: Row | None, skills: "Skills | None"
) -> Reply | None:
    """The answer when a change would lose a .md skill file or part of it, or None."""
    if action == Action.CHECK:
        return None
    if exists and exists["author"] == Author.SKILL and not skills:
        return fail(
            f"{name} is a .md skill in agent_skills, and the skills server is not connected",
            "nothing was saved. Start the skills server, or a person edits its file",
        )
    broken = getattr(library, "broken_skills", {}).get(name)
    card = getattr(library, "skill_cards", {}).get(name)
    if exists and exists["author"] == Author.SKILL and (broken or (card and card["spec"] != exists["spec"])):
        why = (
            f"could not be read: {broken}"
            if broken
            else "is not valid here; find_nodes says why under skills"
        )
        return fail(
            f"the file of skill {name} was changed by hand and {why}",
            "nothing was saved, so that edit stays. A person fixes the file",
        )
    if exists and exists["author"] == Author.SKILL and skills and skills.synced and not broken and not card:
        return fail(
            f"the file of skill {name} was deleted, and a workflow still uses it",
            "nothing was saved. A person puts the file back, or changes the workflows that use it",
        )
    on_disk = broken or card
    if action == Action.CREATE and on_disk:
        why = (
            f"could not be read: {broken}"
            if broken
            else "is not valid here yet; find_nodes says why under skills"
        )
        return fail(
            f"there is already a skill file named {name}, which {why}",
            "nothing was saved. A person fixes that file, or choose another name",
        )
    return None


def how_to_fix(action: str, exists: bool) -> str:
    """What to do after a draft with problems."""
    send = (
        "Send only what changes, but every changed node complete and all edges"
        if exists
        else "Send the whole spec"
    )
    return (
        f"nothing was saved. Fix these and call draft_workflow with action {action} again. {send}. "
        "Call find_nodes with the names for the inputs and outputs of a role, step or tool, "
        f"or view_workflow with name {manual_name} for the format"
    )


def draft_notes(library: Library, workflow: Entry, finder: Finder | None) -> Reply:
    """What the author should see of a valid draft: its graph, the settings it leaves changed, and similar entries."""
    notes = {} if isinstance(workflow, Agent) else {"mermaid": workflow.mermaid()}
    left = sorted(workflow.leaves())
    if left:
        notes["leaves_changed"] = (
            f"{', '.join(left)}. After a run these stay at the last value that the workflow set. "
            "If one must come back to its start, also after an error, "
            f'name it in restore, for example "restore": ["{left[0]}"]'
        )
    needed = sorted(
        name for name, rule in (workflow.spec.get("inputs") or {}).items() if "default" not in rule
    )
    if needed:
        notes["caller_must_give"] = (
            f"{', '.join(needed)}. A run without these is refused. Keep an input only if the request names it; "
            "give anything else a default, or measure it with a node"
        )
    if not isinstance(workflow, Agent):
        changed_by_nodes = {role for child in workflow.children().values() for role in child.leaves()}
        undone = sorted(changed_by_nodes & set(workflow.spec.get("restore") or []))
        if undone:
            notes["restore_undoes"] = (
                f"restore puts back {', '.join(undone)}, which a workflow node in this draft changes. "
                f"If that change is the result the user asked for, take {undone[0]} out of restore, or the run ends where it started"
            )
    if finder:
        kind = FoundKind.AGENT if isinstance(workflow, Agent) else FoundKind.WORKFLOW
        near = [item for item in items(library) if item["kind"] == kind]
        order, _ = finder.rank(workflow.spec["description"], near)
        notes["similar"] = {near[i]["name"]: near[i]["about"] for i in order[:3]}
    return notes


def remove(library: Library, name: str) -> Reply:
    """Answer draft_workflow delete. Shipped workflows and .md skills are refused."""
    row = library.latest(name)
    if row and library.is_shipped(name):
        return fail(f"{name} is a shipped workflow, so an agent cannot delete it", "nothing was deleted")
    if row and row["author"] == Author.SKILL:
        return fail(
            f"{name} is a .md skill in agent_skills, so a person deletes its file", "nothing was deleted"
        )
    try:
        return {
            "ok": True,
            **library.delete(name),
            "next": "deleted. Its old versions and runs stay in the database",
        }
    except KeyError as problem:
        return fail(say(problem), f"workflows: {', '.join(row['name'] for row in library.all()) or 'none'}")
    except ValueError as problem:
        return fail(say(problem), "first patch or delete the workflows that use it")


def learn(library: Library, record: RunRecord) -> dict[str, str] | None:
    """Keep a lesson when this run worked and the one before it failed, with the same inputs and another version.

    The lesson is the error of the failed run, and what changed in the workflow since."""
    name = record["workflow"]
    if record["status"] != RunStatus.DONE:
        return None
    before = next((run for run in library.runs(name, 2) if run["run_id"] != record["run_id"]), None)
    if not before or not is_fixed_by(before, record):
        return None
    now, old = library.latest(name), library.spec_of_run(before)
    if not now or not old or library.workflow(name).hash() != record["hash"]:
        return None
    changed = changes_between(old, now["spec"])
    if not changed:
        return None
    what = f"changed {', '.join(changed)}"
    fix = f"{now['request']} ({what})" if now["request"] else what
    library.add_lesson(name, before["error"], fix)
    return {"problem": before["error"], "fix": fix}


def is_fixed_by(failed: Row, record: RunRecord) -> bool:
    """Whether record is a run of another version on the same backend, with the inputs of the run that failed."""
    return (
        failed["status"] == RunStatus.FAILED
        and failed["hash"] != record["hash"]
        and failed["backend"] == record["backend"]
        and all(
            record["inputs"][key] == value
            for key, value in failed["inputs"].items()
            if key in record["inputs"]
        )
    )


def changes_between(old: Spec, new: Spec) -> list[str]:
    """The parts of a spec that differ, such as nodes.shot or edges."""
    changed = []
    for key in sorted(set(old) | set(new)):
        before, after = old.get(key), new.get(key)
        if before == after:
            if key == "nodes" and isinstance(before, dict) and list(before) != list(after):
                changed.append("nodes order")
            continue
        if isinstance(before, dict) and isinstance(after, dict):
            changed += [
                f"{key}.{part}"
                for part in sorted(set(before) | set(after))
                if before.get(part) != after.get(part)
            ]
        else:
            changed.append(key)
    return changed
