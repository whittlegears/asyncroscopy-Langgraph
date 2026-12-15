from fastmcp import Client
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from typing_extensions import NotRequired, TypedDict

from asyncroscopy_langgraph.instrument import Instrument
from asyncroscopy_langgraph.workflows import config


class Input(TypedDict):
    tiles_per_side: int
    fov_m: float
    overlap: float


class State(Input):
    shifts: NotRequired[list[list[float]]]
    start: NotRequired[dict]
    tiles: NotRequired[list[str]]
    map: NotRequired[dict | None]
    map_error: NotRequired[str]


async def plan(state: State, runtime: Runtime[Instrument]) -> State:
    instrument = runtime.context
    if state["tiles_per_side"] < 1 or not 0 <= state["overlap"] < 1:
        raise ValueError("tiles_per_side must be at least 1 and overlap from 0 up to but not including 1")
    step = state["fov_m"] * (1 - state["overlap"])
    offsets = [(i - (state["tiles_per_side"] - 1) / 2) * step for i in range(state["tiles_per_side"])]
    shifts = [[x, y] for y in offsets for x in offsets]
    limit = float(await instrument.read("image_shift_limit"))
    if offsets[-1] > limit:
        raise ValueError(f"this map needs an image shift of {offsets[-1]:.3g} m, over the limit of {limit:.3g} m")
    start = {"fov_m": await instrument.read("fov"), "shift": await instrument.read("image_shift")}
    return {"shifts": shifts, "start": start}


async def acquire_tiles(state: State, runtime: Runtime[Instrument]) -> State:
    instrument = runtime.context
    await instrument.act("optics.fov", fov=state["fov_m"])
    tiles = []
    for shift in state["shifts"]:
        await instrument.act("optics.shift", shift=shift)
        await instrument.act("beam.unblank")
        try:
            tiles.append(await instrument.act("acquire.image", detector_list=[]))
        finally:
            await instrument.act("beam.blank")
        print(f"[acquire_tiles] {len(tiles)}/{len(state['shifts'])} -> {tiles[-1]}")
    return {"tiles": tiles}


async def restore(state: State, instrument: Instrument) -> None:
    if "start" in state:
        await instrument.act("optics.fov", fov=state["start"]["fov_m"])
        await instrument.act("optics.shift", shift=state["start"]["shift"])


async def stitch(state: State, runtime: Runtime[Instrument]) -> State:
    try:
        async with Client(config["maps"]) as client:
            result = await client.call_tool("assemble_map", {"image_keys": state["tiles"]})
    except Exception as error:
        return {"map": None, "map_error": f"no map from {config['maps']}: {error}"}
    return {"map": result.structured_content}


def build():
    graph = StateGraph(State, input_schema=Input, context_schema=Instrument)
    graph.add_node(plan)
    graph.add_node(acquire_tiles)
    graph.add_node(stitch)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "acquire_tiles")
    graph.add_edge("acquire_tiles", "stitch")
    graph.add_edge("stitch", END)
    return graph.compile()
