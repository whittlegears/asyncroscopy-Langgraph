"""A model authors and tests a workflow through the workflow server's own MCP tools, on any instrument server.

The server's instructions are the system prompt, then one user request. The model calls tools until it answers.
Nothing here edits a draft: the model sees only what the tools return. Every message goes to session.jsonl, and a
readable copy to session.md, in the session's folder.
"""

import json
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import httpx
from fastmcp import Client

from ..graph.graph import why_not
from ..library.library import Drafts, Library
from ..microscopes.device_matrix import Survey
from ..microscopes.servers import Connected
from ..server import make_server
from ..settings import Settings, read_settings, server_settings

ROOT = Path(__file__).resolve().parents[2]  # the repository: relative paths in a config start here


def target(config: str | Path = "", address: str = "", bench: str = "", database: str = "") -> Settings:
    """The settings for one instrument: a YAML config, or a bare address.

    address is an MCP URL, a port on this computer (its MCP at /mcp), or HOST:PORT of an AutoScript server.
    A bare address becomes the only server, named microscope, as `python -m workflow_server --backend ... --address`.
    """
    if bool(config) == bool(address):
        raise ValueError("give a config or an address, not both")
    if config:
        settings = read_settings(config)
    else:
        if address.isdigit():
            address = f"http://127.0.0.1:{address}/mcp"
        key = "url" if address.startswith(("http://", "https://")) else "autoscript"
        given = {key: address, **({"bench": bench} if bench else {})}
        settings = replace(Settings(), servers=(server_settings("microscope", given),), microscope="microscope")
    database = database or settings.database or f"outputs/authoring/{bench or settings.microscope or 'none'}/workflows.db"
    return replace(settings, database=str(ROOT / database))


def survey(settings: Settings, drafts: Drafts) -> Survey:
    """Which roles the instrument has, and which workflows of drafts it can run. A Survey for device_matrix.table."""
    scope = Connected(settings, drafts.home)
    try:
        found = Survey("", scope.bench, str(scope.kind), scope.problem, sorted(scope.available()))
        if scope.microscope:
            found.missing = dict(sorted(getattr(scope.microscope.scope, "missing", {}).items()))
        for row in drafts.all():
            workflow = drafts.workflow(row["name"])
            found.workflows[row["name"]] = {
                "roles": sorted(workflow.roles()),
                "why_not": why_not(workflow, scope) if scope.microscope else found.problem,
                "hash": workflow.hash(),
                "run": None,
            }
        return found
    finally:
        scope.close()


def ready_edmore(address: str, sample: str = "Au_on_holey_carbon") -> str:
    """Put a specimen in an EDMORE twin, open its column valves and switch the beam on. Twins only.

    A fresh twin starts with the valves closed and the beam off. Its vacuum state afterwards.
    """
    from autoscript_tem_microscope_client import TemMicroscopeClient

    host, port = address.rsplit(":", 1)
    scope = TemMicroscopeClient()
    scope.connect(host, int(port))
    try:
        settings = scope.service.autoscript.server.configuration
        settings.get_value("twin.holder=in")
        began = time.time()
        while scope.vacuum.state != "Ready" and time.time() - began < 180:
            time.sleep(2)
        settings.get_value("twin.msample=" + sample)
        scope.vacuum.column_valves.open()
        scope.optics.unblank()
        return str(scope.vacuum.state)
    finally:
        scope.disconnect()


def tool_spec(tool: Any) -> dict[str, Any]:
    """One MCP tool as an Ollama tool."""
    return {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description or "", "parameters": getattr(tool, "input_schema", None) or tool.inputSchema},
    }


def shown(event: dict[str, Any], width: int = 400) -> None:
    """Print one event, cut to width characters."""
    text = event["text"] if isinstance(event["text"], str) else json.dumps(event["text"])
    seconds = f" ({event['seconds']} s)" if "seconds" in event else ""
    print(f"[{event['time']}] {event['role']}{seconds}: {text[:width]}", flush=True)


@dataclass
class Session:
    """One request to a model, with the workflow server of settings as its tools."""

    settings: Settings
    folder: Path
    model: str = "gemma4:31b"
    ollama: str = "http://127.0.0.1:11434/api/chat"
    context: int = 65536
    events: list[dict[str, Any]] = field(default_factory=list)

    def note(self, role: str, text: Any, on_event: Callable[[dict[str, Any]], None], **extra: Any) -> None:
        """Keep one event, write it to the logs and pass it to on_event."""
        event = {"time": time.strftime("%H:%M:%S"), "role": role, "text": text, **extra}
        self.events.append(event)
        with open(self.folder / "session.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(event, default=str) + "\n")
        body = text if isinstance(text, str) else "```json\n" + json.dumps(text, indent=1, default=str) + "\n```"
        with open(self.folder / "session.md", "a", encoding="utf-8") as md:
            md.write(f"## {role} · {event['time']}\n\n{body}\n\n")
        on_event(event)

    async def run(self, request: str, most: int = 40, on_event: Callable[[dict[str, Any]], None] = shown) -> str:
        """Send request and carry out the model's tool calls until it answers or most calls are made. The answer."""
        self.folder.mkdir(parents=True, exist_ok=True)
        library = Library(self.settings.database)
        drafts = Drafts.beside(library, shipped=True)
        server = make_server(drafts, self.settings)
        try:
            async with Client(server) as client, httpx.AsyncClient(timeout=900) as http:
                tools = [tool_spec(one) for one in await client.list_tools()]
                messages = [{"role": "system", "content": server.instructions}, {"role": "user", "content": request}]
                self.note("user", request, on_event)
                calls = 0
                while calls < most:
                    began = time.time()
                    reply = await http.post(self.ollama, json={"model": self.model, "messages": messages, "tools": tools,
                                                               "stream": False, "options": {"num_ctx": self.context}})
                    answer = reply.json()
                    if "message" not in answer:
                        self.note("ollama error", json.dumps(answer)[:2000], on_event)
                        break
                    message = answer["message"]
                    messages.append(message)
                    thought = round(time.time() - began, 1)
                    if message.get("content"):
                        self.note("assistant", message["content"], on_event, seconds=thought)
                    wanted = message.get("tool_calls") or []
                    if not wanted:
                        break
                    for call in wanted:
                        calls += 1
                        name, args = call["function"]["name"], call["function"].get("arguments") or {}
                        self.note(f"call {name}", args, on_event, seconds=thought)
                        began = time.time()
                        got = await client.call_tool(name, args, raise_on_error=False)
                        text = "\n".join(getattr(one, "text", str(one)) for one in got.content)
                        self.note(f"result {name}", text, on_event, seconds=round(time.time() - began, 1))
                        messages.append({"role": "tool", "tool_name": name, "content": text})
                else:
                    self.note("harness", f"stopped after {calls} tool calls", on_event)
        finally:
            server.runner.close()
            drafts.close()
            library.close()
        return self.answer()

    def answer(self) -> str:
        """The model's last words."""
        return next((one["text"] for one in reversed(self.events) if one["role"] == "assistant"), "")

    def pairs(self, tool: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Each call of tool with its parsed result."""
        found = []
        for call, result in zip(self.events, self.events[1:]):
            if call["role"] == f"call {tool}" and result["role"] == f"result {tool}":
                try:
                    got = json.loads(result["text"])
                except json.JSONDecodeError:
                    got = {"ok": False, "text": result["text"]}
                found.append((call, got))
        return found

    def summary(self) -> dict[str, Any]:
        """The drafts saved, what the draft check refused, each test's verdict, and the answer."""
        drafts, refusals, tests = [], [], []
        for call, got in self.pairs("draft_workflow"):
            action = call["text"].get("action", "")
            if not got.get("ok"):
                refusals.append({"time": call["time"], "action": action, "problems": got.get("problems") or got})
            elif action in ("create", "patch"):
                drafts.append({"time": call["time"], "action": action, "name": got.get("name"),
                               "version": got.get("version"), "reason": call["text"].get("reason", "")})
        for call, got in self.pairs("test_workflow"):
            runs = got.get("runs") or []
            tests.append({"time": call["time"], "name": call["text"].get("name"), "expect": call["text"].get("expect"),
                          "ok": got.get("ok"), "state": got.get("state"),
                          "runs": [{key: run.get(key) for key in ("state", "seconds", "outputs", "error") if key in run}
                                   for run in runs],
                          "reasons": got.get("reasons") or got.get("problems") or got.get("next")})
        calls = [one["role"][5:] for one in self.events if one["role"].startswith("call ")]
        return {"calls": calls, "drafts": drafts, "refusals": refusals, "tests": tests, "answer": self.answer()}


def folder_for(settings: Settings, base: Path = ROOT / "outputs" / "authoring") -> Path:
    """A new folder for one session, named by bench and time."""
    bench = next((one.bench or one.name for one in settings.servers if one.name == settings.microscope), "none")
    return base / re.sub(r"[^a-z0-9_-]", "_", bench) / time.strftime("session_%Y%m%d_%H%M%S")
