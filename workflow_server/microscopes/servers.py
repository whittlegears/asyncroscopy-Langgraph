"""All the servers in the config, and those an app adds, as one scope. One of them is the microscope.

The roles go to the microscope. The tools of every other server are nodes named server.tool.
"""

import os
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable
from urllib.parse import urlsplit

from ..core.roles import ScopeError, TextEnum, roles
from ..core.scope import Scope, Values, connect
from ..graph.tools import Card, cards
from ..settings import ServerSettings, Settings, is_loopback
from .call_mcp_server import Link, content, pictures, refused, shown
from .edmore_scope import open_scope

if TYPE_CHECKING:
    from ..library.library import Library

reserved = {name.split(".")[0] for name in roles}


class ServerState(TextEnum):
    """Where a server's connection stands."""

    WAITING = "waiting"
    CONNECTED = "connected"
    REFUSED = "refused"
    FAILED = "failed"


class Origin(TextEnum):
    """Who named a server: the config file, or the app that pushed its list."""

    CONFIG = "config"
    APP = "app"


@dataclass
class Server:
    """One server: its settings, its connection, and the tools and roles it offers."""

    settings: ServerSettings
    origin: Origin = Origin.CONFIG
    state: ServerState = ServerState.WAITING
    problem: str = ""
    link: Link | None = None
    scope: Scope | None = None
    tools: dict[str, Card] = field(default_factory=dict)
    instrument: bool = False

    @property
    def address(self) -> str:
        """Where the server is, safe to show."""
        return shown(self.settings.url) if self.settings.url else self.settings.autoscript


def place(url: str) -> tuple[str | None, int, str]:
    """Where a URL leads, so that two ways to write one address are equal."""
    parts = urlsplit(url)
    host = "localhost" if is_loopback(parts.hostname or "") else parts.hostname
    return host, parts.port or (443 if parts.scheme == "https" else 80), parts.path.rstrip("/")


def slug(name: Any, used: Iterable[str] | set[str]) -> str:
    """A server name made from what an app calls it, which no other server has."""
    base = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")[:30] or "server"
    base = base if base[0].isalpha() else f"s_{base}"
    made, count = base, 2
    while made in used or made in reserved:
        made, count = f"{base}_{count}", count + 1
    return made


def angstrom_database(app: str) -> Path:
    """The file of the Angstrom app's database. app is angstrom or a path."""
    if app.lower() == "angstrom":
        return Path(os.environ.get("APPDATA", Path.home())) / "com.sciagentgui.app" / "em-agent-gui.db"
    return Path(app)


def saved_in_angstrom(app: str) -> list[dict[str, str]]:
    """The servers in the database of the Angstrom app, which is only read."""
    path = angstrom_database(app)
    if not path.exists():
        raise ValueError(f"Angstrom's database is not at {path}")
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        rows = db.execute(
            "select name, host, port, transport from mcp_server_configs order by name"
        ).fetchall()
    finally:
        db.close()
    return [
        {"name": name, "url": f"http://{host}:{port}/{'sse' if transport == 'sse' else 'mcp'}"}
        for name, host, port, transport in rows
        if host
        and isinstance(port, int)
        and 0 < port < 65536
        and transport in (None, "", "sse", "http", "streamable_http", "streamable-http")
    ]


def check_listed(one: Any) -> tuple[str, bool]:
    """What is wrong with a server in an app's list, and whether it can be used. Some are left out without a word."""
    if not isinstance(one, dict):
        return "an entry that is not an object with name and url", False
    url = str(one.get("url") or "")
    try:
        parts, _ = urlsplit(url), place(url)
    except ValueError:
        return f"{shown(url) if url else one!r}: not a valid address", False
    if parts.username or parts.password:
        return (
            f"{shown(url)}: an address may not hold a password; "
            "add the server under servers in the config with token_env",
            False,
        )
    return "", one.get("role") != "operator" and parts.scheme in ("http", "https") and bool(parts.hostname)


class Connected(Scope):
    """Every server in the config, and those an app adds, as one scope whose roles go to the microscope."""

    def __init__(self, settings: Settings, library: "Library", instance: str = "") -> None:
        """Connect the servers in settings. instance is this server's own id, so it never connects to itself."""
        super().__init__()
        self.settings, self.library, self.instance = settings, library, instance
        self.servers = {one.name: Server(one) for one in settings.servers}
        self.pushed = False
        self.problem = ""
        self.microscope: Server | None = None
        self.chosen = ""  # a server chosen with use_server: with roles it is the microscope, without, its tools are offered
        self.skipped: list[str] = []
        self.refresh()

    @property
    def kind(self) -> str:
        """The backend of the microscope, or none."""
        return self.microscope.scope.kind if self.microscope else "none"

    @property
    def bench(self) -> str:
        """Which twin or microscope the microscope is, from the config."""
        return (self.microscope.settings.bench or self.microscope.settings.name) if self.microscope else ""

    @property
    def address(self) -> str:
        return self.microscope.address if self.microscope else ""

    @property
    def notes(self) -> str:
        """What the config says an author must know about the microscope."""
        return self.microscope.settings.notes if self.microscope else ""

    @property
    def unreadable(self) -> frozenset[str] | set[str]:
        """The microscope's roles that can be set but not read back."""
        return self.microscope.scope.unreadable if self.microscope else frozenset()

    def available(self) -> set[str]:
        """The microscope's roles."""
        return self.microscope.scope.available() if self.microscope else set()

    def info(self) -> Values:
        """What a run record keeps about the microscope."""
        if not self.microscope:
            return {"backend": "none", "roles": []}
        return {**self.microscope.scope.info(), "bench": self.bench}

    def tools(self) -> dict[str, Card]:
        """The tools a workflow can use, by server.tool name. The tools of a microscope not in use are left out."""
        return {
            name: card
            for server in list(self.servers.values())
            if not self.other_microscope(server)
            for name, card in server.tools.items()
        }

    def other_microscope(self, server: Server) -> bool:
        """Whether a server is a microscope that is not in use. Its tools are not offered."""
        return (
            (server.instrument or bool(server.scope and server.scope.available()))
            and server is not self.microscope
            and server.settings.name != self.chosen
        )

    def adopt(self, listed: list[Any], pushed: bool = True) -> None:
        """Take the list of servers of an app, in place of the list it gave before. The config's own servers stay."""
        self.pushed = self.pushed or pushed
        kept = {name: server for name, server in self.servers.items() if server.origin == Origin.CONFIG}
        taken = {place(server.settings.url) for server in kept.values() if server.settings.url}
        old = {
            place(server.settings.url): server
            for server in self.servers.values()
            if server.origin == Origin.APP
        }
        self.skipped = []
        for one in listed[:50]:
            problem, usable = check_listed(one)
            if problem:
                self.skipped.append(problem)
            if not usable or place(one["url"]) in taken:
                continue
            spot = place(one["url"])
            taken.add(spot)
            server = old.pop(spot, None)
            if not server:
                names = {*kept, *(other.settings.name for other in old.values())}
                server = Server(ServerSettings(slug(one.get("name"), names), one["url"]), Origin.APP)
            if one.get("needs_token") and server.state != ServerState.CONNECTED:
                server.problem = "it needs a token; add it under servers in the config with token_env"
            kept[server.settings.name] = server
        self.servers = kept
        for server in old.values():
            self._drop(server)

    def refresh(self, needed: Any = None) -> None:
        """Connect the servers that are not connected, or only the microscope and those in needed, and choose the microscope."""
        app_problem = self._read_app()
        servers = list(self.servers.values())
        wanted = [
            server
            for server in servers
            if needed is None or server.settings.name in needed or server is self.microscope
        ]
        if wanted:
            with ThreadPoolExecutor(min(8, len(wanted)), "connect") as pool:
                list(pool.map(self._connect, wanted))
        self.microscope, problem = self._choose_microscope(servers)
        left_out = f"servers left out: {'; '.join(self.skipped)}" if self.skipped else ""
        self.problem = "; ".join(part for part in (problem, app_problem, left_out) if part)
        for server in servers:
            if server.state == ServerState.CONNECTED:
                tools = {} if self.other_microscope(server) else server.tools
                self.library.save_tools(server.settings.name, tools)

    def _read_app(self) -> str:
        """Take the servers saved in the app, unless the app has pushed its list itself. Returns what went wrong."""
        if self.settings.app and not self.pushed:
            try:
                self.adopt(saved_in_angstrom(self.settings.app), pushed=False)
            except (ValueError, OSError, sqlite3.Error) as problem:
                return f"the servers saved in Angstrom could not be read: {problem}"
        return ""

    def _choose_microscope(self, servers: list[Server]) -> tuple[Server | None, str]:
        """The one server that is the microscope, or None and the reason."""
        chosen = self.servers.get(self.chosen)
        has_roles = bool(chosen and chosen.scope and chosen.scope.available())
        named = self.chosen if has_roles else self.settings.microscope
        able = [server for server in servers if server.scope and server.scope.available()]
        chosen = [server for server in able if not named or server.settings.name == named]
        if len(chosen) == 1:
            return chosen[0], ""
        if chosen:
            names = ", ".join(server.settings.name for server in chosen)
            return None, (
                f"more than one connected server can be the microscope: {names}. "
                "Set microscope in the config to one of them"
            )
        if named:
            why = self.servers[named].problem if named in self.servers else "it is not in the list of servers"
            return None, f"the microscope {named} is not available: {why or 'it offers no microscope roles'}"
        failed = [f"{server.settings.name}: {server.problem}" for server in servers if server.problem]
        return None, "; ".join(["no connected server is a microscope", *failed])

    def _alive(self, server: Server) -> bool:
        """Whether a connected server still answers."""
        if server.state != ServerState.CONNECTED:
            return False
        if server.link:
            return server.link.alive()
        try:
            server.scope.refresh()
            return True
        except Exception:
            return False

    def _connect(self, server: Server) -> None:
        """Connect one server again unless it still answers, and record its state."""
        if self._alive(server):
            return
        told = server.problem if server.state == ServerState.WAITING else ""
        self._drop(server)
        try:
            if server.settings.autoscript:
                server.scope = connect(server.settings.autoscript)
            else:
                server.link = Link(server.settings.url, server.settings.token())
                refusal = self._refusal(server.link)
                if refusal:
                    self._drop(server)
                    server.state, server.problem = ServerState.REFUSED, refusal
                    return
            server.state, server.problem = ServerState.CONNECTED, ""
            if server.link:
                self._map(server)
        except Exception as problem:
            self._drop(server)
            server.state, server.problem = ServerState.FAILED, told or str(problem) or type(problem).__name__

    def _refusal(self, link: Link) -> str:
        """Why a server that answers must not be used."""
        if self.instance and link.about.get("instance") == self.instance:
            return "it is this server itself"
        if link.about.get("role") == "operator":
            return "it is an operator endpoint, whose tools are for people"
        return ""

    def _map(self, server: Server) -> None:
        """Find the roles and the tools that an MCP server offers."""
        one, declared = server.settings, {}
        try:
            server.scope = open_scope(server.link, one.device or None, one.scan_size or None)
            declared = server.scope.declared
        except ScopeError as problem:
            server.instrument = True
            server.problem = f"it cannot be the microscope: {problem}"
        server.tools = cards(one.name, server.link.offered, declared, one.exclude)

    def _drop(self, server: Server) -> None:
        """Close one server's connection and forget its tools."""
        for part in (server.scope, server.link):
            try:
                if part:
                    part.close()
            except Exception:
                continue
        server.link, server.scope, server.tools = None, None, {}
        server.state, server.instrument = ServerState.WAITING, False

    def close(self) -> None:
        """Close every server's connection."""
        for server in self.servers.values():
            self._drop(server)

    def begin(self, run_id: str, what: str, tools: Any = ()) -> None:
        """Take the turn of the microscope and of each server whose tools the run uses."""
        used = {name.split(".")[0] for name in tools}
        for server in self.servers.values():
            if server.link and (server is self.microscope or server.settings.name in used):
                server.link.take_turn(run_id, f"workflow {what}", self.stop_flag)

    def finish(self) -> None:
        """End the run on the microscope and give back every turn. Raises ScopeError with all that failed."""
        problems = []
        steps = [self.microscope.scope.finish] if self.microscope else []
        for step in [*steps, *(server.link.give_turn for server in self.servers.values() if server.link)]:
            try:
                step()
            except Exception as problem:
                problems.append(str(problem))
        if problems:
            raise ScopeError("; ".join(problems))

    def _do(self, role: str, args: Values) -> Values:
        """Do one role on the microscope."""
        return self.microscope.scope._do(role, args)

    def _get(self, role: str) -> Values:
        """Read one role from the microscope."""
        return self.microscope.scope._get(role)

    def _use(self, name: str, args: Values, limit: float) -> Values:
        """Call the tool named server.tool, and return its value and images."""
        card = self.tools()[name]
        server = self.servers[card["server"]]
        got = server.link.ask(
            card["tool"],
            {key: value for key, value in args.items() if value is not None},
            acts=True,
            limit=limit,
            stop=self.stop_flag,
        )
        value = refused(name, content(got))
        return {"value": value, "images": pictures(got)}

    def status(self) -> list[dict[str, Any]]:
        """The state of each server, for connected_servers."""
        return [self._status_of(server) for server in list(self.servers.values())]

    def _status_of(self, server: Server) -> dict[str, Any]:
        """The state of one server."""
        unused = self.other_microscope(server)
        return {
            "name": server.settings.name,
            "address": server.address,
            "origin": server.origin,
            "state": server.state,
            "problem": server.problem,
            "tools": 0 if unused else len(server.tools),
            "in_use": server.state == ServerState.CONNECTED and not unused,
            "roles": sorted(server.scope.available()) if server.scope else [],
        }
