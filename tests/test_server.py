import json
import socket
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import anyio
import pytest
from conftest import BenchScope
from fastmcp import Client

from workflow_server import server as serving
from workflow_server.library.library import Drafts, Library
from workflow_server.settings import from_raw

with socket.create_server(("127.0.0.1", 0)) as free:
    port = free.getsockname()[1]
quiet = from_raw({"search": {"url": "http://127.0.0.1:9", "model": "none"}})
address = f"http://127.0.0.1:{port}/mcp"
hidden_in_angstrom = {
    "endpoint_info",
    "action_space",
    "list_skills",
    "skills_for",
    "skill_text",
    "save_skill",
    "delete_skill",
    "switch_skill",
    "call_tool",
}


class SlowScope(BenchScope):
    def __init__(self):
        super().__init__()
        self.pause = 0.0
        self.dropped = False

    def _do(self, role, args):
        time.sleep(self.pause)
        return super()._do(role, args)

    def _get(self, role):
        if self.dropped:
            raise ConnectionError("the line dropped")
        return super()._get(role)


class Bench:
    def __init__(self):
        self.scopes = []
        self.refuse = False

    def open(self):
        if self.refuse:
            raise ConnectionError("nobody answers")
        self.scopes.append(SlowScope())
        return self.scopes[-1]

    def raw(self, tool, **arguments):
        async def go():
            async with Client(address) as client:
                return await client.call_tool(tool, arguments, raise_on_error=False)

        return anyio.run(go)

    def call(self, tool, **arguments):
        result = self.raw(tool, **arguments)
        assert not result.is_error, result.content
        assert json.loads(result.content[0].text) == result.structured_content
        return result.structured_content


def listen(library, open_scope):
    made = serving.make_server(library, quiet, open_scope)
    thread = threading.Thread(
        daemon=True,
        target=lambda: anyio.run(
            lambda: made.run_http_async(
                host="127.0.0.1", port=port, show_banner=False, host_origin_protection="auto", sockets=[plug]
            )
        ),
    )
    plug = socket.create_server(("127.0.0.1", port))
    thread.start()
    return made


@pytest.fixture(scope="module")
def line(tmp_path_factory):
    bench = Bench()
    library = Drafts(Library(tmp_path_factory.mktemp("server") / "library.db", seed=False))
    made = listen(library, bench.open)
    bench.server, bench.library = made, library
    yield bench
    made.runner.close()


@pytest.fixture
def bench(line, sweep):
    if not line.library.latest("contrast_sweep"):
        assert line.call("draft_workflow", action="create", spec=json.dumps(sweep), reason="please focus")[
            "ok"
        ]
    if line.scopes:
        line.scopes[-1].pause = 0.0
    return line


def agent_may_call(info, tool, tools):
    offered = {name for group in ("workflows", "skills") for name in info["services"][group].values()}
    return info["role"] == "agent_server" and "query_agent" not in tools and tool in offered


def test_a_json_string_spec_is_saved_and_runs(bench):
    reply = bench.call("run_workflow", name="contrast_sweep", inputs=json.dumps({"count": 5}), wait_s=20)
    assert reply["state"] == "done" and reply["calls"] == 12 and "defocus_m" in reply["outputs"], reply
    assert bench.library.run_record(reply["run_id"])["status"] == "done"
    assert bench.call("workflow_status", run_id=reply["run_id"])["state"] == "done"
    assert bench.call("find_nodes", query="focus")["workflows"][0]["can_run"] is True


def test_a_stop_ends_a_run_and_puts_settings_back(bench):
    bench.call("draft_workflow", action="patch", name="contrast_sweep", spec={"restore": ["optics.focus"]})
    scope = bench.scopes[-1]
    before, scope.pause = scope.state["optics.focus"]["defocus_m"], 0.2
    started = bench.call("run_workflow", name="contrast_sweep", wait_s=0.5)
    assert started["state"] == "running" and started["progress"]["tool_calls"] and started["at_node"]
    listed = bench.call("list_runs")["runs"][0]
    assert listed["run_id"] == started["run_id"] and listed["state"] == "running"
    saved = bench.library.run_record(started["run_id"])
    assert saved["status"] == "running" and saved["workflow"] == "contrast_sweep"
    ended = bench.call("stop_workflow", run_id=started["run_id"])
    assert ended["state"] == "stopped" and ended["seconds"] < 3
    assert ended["outputs"].startswith("none") and "give no result" in ended["next"]
    assert scope.state["optics.focus"]["defocus_m"] == before
    assert bench.library.run_record(started["run_id"])["status"] == "stopped"
    assert (
        bench.call("run_workflow", name="contrast_sweep", inputs={"count": 3}, wait_s=20)["state"] == "done"
    )


def test_two_runs_at_once_give_one_run(bench):
    bench.scopes[-1].pause = 0.05
    with ThreadPoolExecutor(2) as pool:
        replies = list(
            pool.map(lambda _: bench.call("run_workflow", name="contrast_sweep", wait_s=20), range(2))
        )
    assert sorted(reply["state"] for reply in replies) == ["done", "refused"]
    refused = next(reply for reply in replies if reply["state"] == "refused")
    done = next(reply for reply in replies if reply["state"] == "done")
    assert done["run_id"] in refused["problems"][0] and "run_id" not in refused


def test_mistakes_are_answers_and_not_errors(bench):
    bad = bench.call("draft_workflow", action="check", name="other", spec="{'nodes': 1}")
    assert not bad["ok"] and "not valid JSON" in bad["problems"][0]
    bad = bench.call(
        "draft_workflow",
        action="create",
        name="other",
        spec={"description": "x", "nodes": {"a": {"act": "acquire.picture"}}, "edges": []},
    )
    assert "Did you mean" in bad["problems"][0]
    assert bench.call("run_workflow", name="nothing")["state"] == "refused"
    assert (
        "above its maximum"
        in bench.call("run_workflow", name="contrast_sweep", inputs={"count": 99})["problems"][0]
    )
    assert "wait_s" in bench.call("run_workflow", name="contrast_sweep", wait_s="long")["problems"][0]
    assert "speed" in bench.call("run_workflow", name="contrast_sweep", speed=3)["problems"][0]
    assert "no run" in bench.call("workflow_status", run_id="x")["problems"][0]
    assert "no run" in bench.call("stop_workflow", run_id="x")["problems"][0]
    wrong = bench.call("draft_workflow", action="create", name="other", nodes={}, edges=[])
    assert (
        "takes only action, name, spec" in wrong["next"] and "Put nodes, edges inside spec" in wrong["next"]
    )


def test_a_failed_run_says_where(bench):
    bench.scopes[-1].fail_on = "acquire.image"
    reply = bench.call("run_workflow", name="contrast_sweep", wait_s=20)
    bench.scopes[-1].fail_on = None
    assert (
        reply["state"] == "failed"
        and reply["at_node"] == "shot"
        and "broken on purpose" in reply["last_steps"][-1]["error"]
    )
    assert len(json.dumps(reply)) < 3000


def test_a_dropped_microscope_is_opened_again(bench):
    count = len(bench.scopes)
    bench.scopes[-1].dropped = True
    assert bench.call("run_workflow", name="contrast_sweep", wait_s=20)["state"] == "done"
    assert len(bench.scopes) == count + 1
    bench.scopes[-1].dropped, bench.refuse = True, True
    reply = bench.call("run_workflow", name="contrast_sweep", wait_s=20)
    bench.refuse = False
    assert reply["state"] == "refused" and "nobody answers" in reply["error"]
    assert bench.call("run_workflow", name="contrast_sweep", wait_s=20)["state"] == "done"


def test_angstrom_lets_its_agent_call_every_tool(bench):
    async def go():
        async with Client(address) as client:
            return await client.list_tools()

    tools = {tool.name: tool for tool in anyio.run(go)}
    info = bench.call("endpoint_info")
    for name in set(tools) - {"endpoint_info", "set_connected_servers"}:
        assert agent_may_call(info, name, tools), name
        assert name not in hidden_in_angstrom
    assert not agent_may_call(info, "endpoint_info", tools) and not agent_may_call(
        info, "set_connected_servers", tools
    )
    assert {name for group in info["services"].values() for name in group.values()} <= set(tools)
    assert "propose" not in info["services"]["workflows"] and "separate approval" in info["approvals"]
    sizes = sum(len(json.dumps(tool.input_schema)) + len(tool.description) for tool in tools.values())
    assert sizes < 7000
    assert tools["draft_workflow"].input_schema["properties"]["spec"]["type"] == "object"


def test_a_page_from_another_site_is_refused(bench):
    request = urllib.request.Request(
        address, b"{}", {"Host": "evil.example", "Content-Type": "application/json"}
    )
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(request, timeout=5)
    assert refused.value.code in (403, 421)


def test_writing_works_without_a_microscope(library, sweep):
    made = serving.make_server(library, quiet)

    async def go():
        async with Client(made) as client:
            saved = await client.call_tool("draft_workflow", {"action": "create", "spec": sweep})
            ran = await client.call_tool("run_workflow", {"name": "contrast_sweep"})
            found = await client.call_tool("find_nodes", {})
            return saved.structured_content, ran.structured_content, found.structured_content

    saved, ran, found = anyio.run(go)
    made.runner.close()
    assert saved["ok"] and ran["state"] == "refused" and "no connected server is a microscope" in ran["error"]
    assert found["workflows"][0]["can_run"] is False and "no connected server" in found["microscope"]


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "microscope.lab", "::"])
def test_only_this_computer_may_connect(host):
    with pytest.raises(ValueError, match="no login"):
        from_raw({"mcp": {"http_host": host}})


def test_a_run_the_server_lost_in_a_restart_is_marked_failed(tmp_path):
    library = Library(tmp_path / "library.db", seed=False)
    started = time.time() - 700
    record = {"run_id": "lost", "workflow": "w", "hash": "h", "backend": "bench", "inputs": {}, "outputs": {}}
    library.save_run({**record, "status": "running", "error": "", "started": started})
    library.save_progress("lost", [{"node": "scan"}], 30.0)
    library.end_lost_runs(600)
    lost = library.run_record("lost")
    assert lost["status"] == "failed" and "server stopped" in lost["error"] and lost["trace"] == [{"node": "scan"}]
    library.save_run({**record, "run_id": "going", "status": "running", "error": "", "started": time.time()})
    library.end_lost_runs(600)
    assert library.run_record("going")["status"] == "running"
