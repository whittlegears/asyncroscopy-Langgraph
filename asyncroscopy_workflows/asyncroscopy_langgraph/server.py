import argparse
import asyncio
import inspect
import sys
import time
import uuid
from typing import Any

from fastmcp import FastMCP
from langgraph.graph import END, START

import yaml

from asyncroscopy_langgraph.workflows import config, list_workflows as listed, run_workflow as run, workflows

mcp = FastMCP("langgraph_server")
runs: dict[str, dict] = {}
tasks: dict[str, asyncio.Task] = {}
graph_ends = {START: "START", END: "END"}
services = {"list": "list_workflows", "get": "get_workflow", "run": "run_workflow", "status": "workflow_status",
            "stop": "stop_workflow", "list_runs": "list_runs"}


@mcp.tool()
def endpoint_info() -> dict[str, Any]:
    """Tells apps this server's role, which tool does each workflow service and which instrument endpoints the
    workflows run on. Models do not need it."""
    return {"role": "agent_server", "services": {"workflows": services}, "workflow_instruments": [config["instrument"]]}


@mcp.tool()
def list_workflows() -> dict[str, Any]:
    """List the workflows you can run. Each has its inputs as JSON schema types and the names of the required inputs."""
    return {"workflows": [{"name": w["name"], "status": "shipped", "inputs": w["inputs"], "required": w["required"]} for w in listed()]}


@mcp.tool()
def get_workflow(name: str) -> dict[str, Any]:
    """Show one workflow in full. Returns its LangGraph nodes and edges and the Python source that builds it."""
    builds = workflows()
    if name not in builds:
        return {"error": f"no workflow {name!r}. There are {sorted(builds)}"}
    graph = builds[name]().get_graph()
    nodes = {node: {} for node in graph.nodes if node not in graph_ends}
    edges = [[graph_ends.get(e.source, e.source), graph_ends.get(e.target, e.target)] for e in graph.edges]
    source = inspect.getsource(sys.modules[builds[name].__module__])
    return {"name": name, "status": "shipped", "graph": {"nodes": nodes, "edges": edges}, "source": source}


async def execute(run_id: str) -> None:
    record = runs[run_id]
    try:
        outputs = await run(record["workflow"], url=record["instrument_url"], **record["inputs"])
        record.update(state="done", outputs={k: v for k, v in outputs.items() if k not in record["inputs"]})
    except asyncio.CancelledError:
        record.update(state="stopped")
    except Exception as error:
        record.update(state="failed", error=f"{type(error).__name__}: {error}")
    record["ended"] = time.time()


async def waited(run_id: str, wait_s: float) -> dict[str, Any]:
    if run_id not in runs:
        return {"error": f"no run {run_id!r} on this server"}
    await asyncio.wait([tasks[run_id]], timeout=max(0.0, min(float(wait_s), 100.0)))
    return runs[run_id]


@mcp.tool()
async def run_workflow(name: str, inputs: dict | None = None, wait_s: float = 60.0, instrument_url: str | None = None) -> dict[str, Any]:
    """Run a workflow by name. Give its inputs as a dict of name to value. The run goes on in the background. This tool
    waits up to wait_s seconds, at most 100, then returns the run. The run state is running, done, failed or
    refused. Use its run_id with workflow_status. instrument_url must be one of the workflow_instruments in
    endpoint_info. Leave it out to use the first one."""
    url = instrument_url or config["instrument"]
    if name not in workflows():
        return {"state": "refused", "problems": [f"no workflow {name!r}. There are {sorted(workflows())}"]}
    if url != config["instrument"]:
        return {"state": "refused", "workflow": name, "problems": [f"{url} is not one of this server's workflow_instruments: {[config["instrument"]]}"]}
    run_id = uuid.uuid4().hex[:12]
    runs[run_id] = {"run_id": run_id, "workflow": name, "state": "running", "inputs": dict(inputs or {}),
                    "instrument_url": url, "started": time.time(), "ended": None}
    tasks[run_id] = asyncio.create_task(execute(run_id))
    return await waited(run_id, wait_s)


@mcp.tool()
async def workflow_status(run_id: str, wait_s: float = 100.0) -> dict[str, Any]:
    """Show how a workflow run is going. It first waits up to wait_s seconds, at most 100, for the run to end. The
    state is running, done, stopped or failed. When the run is done, outputs hold its final state."""
    return await waited(run_id, wait_s)


@mcp.tool()
async def stop_workflow(run_id: str) -> dict[str, Any]:
    """Stop a running workflow. The instrument call in progress is abandoned. The beam is blanked and the optics are
    restored. You cannot continue a stopped run."""
    if run_id not in runs:
        return {"error": f"no run {run_id!r} on this server"}
    tasks[run_id].cancel()
    return await waited(run_id, 15.0)


@mcp.tool()
def list_runs(limit: int = 10) -> dict[str, Any]:
    """List the latest workflow runs on this server since it started, newest first, with their state."""
    newest = sorted(runs.values(), key=lambda record: record["started"], reverse=True)[: max(1, int(limit))]
    return {"runs": [{k: r[k] for k in ("run_id", "workflow", "state", "started", "ended")} for r in newest]}


def main() -> None:
    parser = argparse.ArgumentParser(description="The workflow server: list and run this repository's LangGraph workflows over MCP")
    parser.add_argument("--yaml", help="Config file. The default is configs/langgraph.yaml")
    args = parser.parse_args()
    if args.yaml:
        config.update(yaml.safe_load(open(args.yaml))["langgraph"])
    mcp.run(transport=config["transport"], host=config["host"], port=config["port"])


if __name__ == "__main__":
    main()
