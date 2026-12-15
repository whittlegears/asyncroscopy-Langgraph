import asyncio
import json
import socket
from urllib.parse import urlparse

import pytest
from fastmcp import Client

from asyncroscopy_langgraph.instrument import Instrument
from asyncroscopy_langgraph.workflows import config, list_workflows, run_workflow

mcp_url, map_url = config["instrument"], config["maps"]


def listening(url: str) -> bool:
    address = urlparse(url)
    with socket.socket() as probe:
        probe.settimeout(1.0)
        return probe.connect_ex((address.hostname, address.port)) == 0


needs_twin = pytest.mark.skipif(not listening(mcp_url), reason=f"no asyncroscopy endpoint at {mcp_url}")
needs_maps = pytest.mark.skipif(not listening(map_url), reason=f"no map server at {map_url}")


async def snapshot() -> dict:
    async with Instrument(mcp_url) as instrument:
        parameters = await instrument.read("parameters")
        return {"fov": await instrument.read("fov"), "image_shift": await instrument.read("image_shift"),
                **(json.loads(parameters) if isinstance(parameters, str) else parameters)}


@needs_twin
@needs_maps
async def test_map_stitches_every_tile_and_puts_the_optics_back():
    before = await snapshot()
    result = await run_workflow("map", tiles_per_side=2, fov_m=2e-7, overlap=0.3)
    after = await snapshot()
    assert len(set(result["tiles"])) == 4
    assert result["map"]["map"]
    assert after["fov"] == pytest.approx(before["fov"]) and after["image_shift"] == pytest.approx(before["image_shift"])
    assert after["beam_blanked"] is True


@needs_twin
async def test_without_a_map_server_the_tiles_are_kept_and_the_map_is_none_with_the_reason(monkeypatch):
    monkeypatch.setitem(config, "maps", "http://127.0.0.1:1/mcp")
    result = await run_workflow("map", tiles_per_side=2, fov_m=2e-7, overlap=0.3)
    assert len(set(result["tiles"])) == 4
    assert result["map"] is None and "127.0.0.1:1" in result["map_error"]


@needs_twin
async def test_a_map_beyond_the_image_shift_is_refused_before_anything_moves():
    async with Instrument(mcp_url) as instrument:
        limit = float(await instrument.read("image_shift_limit"))
    before = await snapshot()
    with pytest.raises(ValueError, match="over the limit"):
        await run_workflow("map", tiles_per_side=5, fov_m=limit, overlap=0.3)
    assert await snapshot() == before


@needs_twin
async def test_spectra_at_two_points_leave_the_beam_blanked():
    result = await run_workflow("spectra_at_points", points=[[0.25, 0.25], [0.75, 0.5]], detector="eds")
    after = await snapshot()
    assert len(set(result["spectra"])) == 2
    assert after["beam_blanked"] is True and after["beam_position"] == pytest.approx([0.75, 0.5])


def test_every_workflow_is_listed_with_its_inputs():
    listed = {w["name"]: w for w in list_workflows()}
    assert set(listed) == {"map", "spectra_at_points"}
    assert listed["map"]["required"] == ["tiles_per_side", "fov_m", "overlap"]
    assert listed["spectra_at_points"]["required"] == ["points", "detector"]


@needs_twin
@pytest.mark.parametrize("name, inputs, problem", [
    ("nope", {}, "no workflow"),
    ("map", {"tiles_per_side": 2}, "needs"),
    ("map", {"tiles_per_side": 2, "fov_m": 2e-7, "overlap": 1.0}, "overlap"),
    ("map", {"tiles_per_side": 0, "fov_m": 2e-7, "overlap": 0.3}, "tiles_per_side"),
    ("spectra_at_points", {"points": [], "detector": "eds"}, "points is empty"),
])
async def test_bad_inputs_are_refused_before_the_instrument_moves(name, inputs, problem):
    with pytest.raises(ValueError, match=problem):
        await run_workflow(name, **inputs)


@needs_twin
async def test_a_stopped_map_blanks_the_beam_and_puts_the_optics_back():
    before = await snapshot()
    run = asyncio.create_task(run_workflow("map", tiles_per_side=3, fov_m=1e-7, overlap=0.3))
    await asyncio.sleep(3)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    after = await snapshot()
    assert after["fov"] == pytest.approx(before["fov"]) and after["image_shift"] == pytest.approx(before["image_shift"])
    assert after["beam_blanked"] is True


@needs_twin
async def test_while_a_run_holds_the_instrument_another_client_cannot_act_and_a_second_run_waits():
    first = asyncio.create_task(run_workflow("map", tiles_per_side=2, fov_m=2e-7, overlap=0.3))
    await asyncio.sleep(2)
    async with Client(mcp_url) as other:
        refused = await other.call_tool("DigitalTwin_unblank_beam", {}, raise_on_error=False)
    second = asyncio.create_task(run_workflow("spectra_at_points", points=[[0.5, 0.5]], detector="eds"))
    mapped = await first
    measured = await second
    assert "instrument_busy" in str(refused.content)
    assert len(mapped["tiles"]) == 4 and len(measured["spectra"]) == 1


@needs_twin
async def test_a_map_of_more_tiles_than_the_graph_step_limit_finishes():
    result = await run_workflow("map", tiles_per_side=6, fov_m=5e-8, overlap=0.3)
    assert len(set(result["tiles"])) == 36
