from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from typing_extensions import NotRequired, TypedDict

from asyncroscopy_langgraph.instrument import Instrument

in_image = {"position": "fraction of the last image"}


class Input(TypedDict):
    points: list[list[float]]
    detector: str


class State(Input):
    image: NotRequired[str]
    spectra: NotRequired[list[str]]


async def acquire_image(state: State, runtime: Runtime[Instrument]) -> State:
    instrument = runtime.context
    if not state["points"]:
        raise ValueError("points is empty. Give at least one [x, y] point")
    await instrument.act("beam.unblank")
    try:
        image = await instrument.act("acquire.image", detector_list=[])
    finally:
        await instrument.act("beam.blank")
    return {"image": image}


async def acquire_spectra(state: State, runtime: Runtime[Instrument]) -> State:
    instrument = runtime.context
    spectra = []
    for point in state["points"]:
        await instrument.act("beam.place", units=in_image, position=point)
        await instrument.act("beam.unblank")
        try:
            spectra.append(await instrument.act("acquire.spectrum", detector_name=state["detector"]))
        finally:
            await instrument.act("beam.blank")
    return {"spectra": spectra}


def build():
    graph = StateGraph(State, input_schema=Input, context_schema=Instrument)
    graph.add_node(acquire_image)
    graph.add_node(acquire_spectra)
    graph.add_edge(START, "acquire_image")
    graph.add_edge("acquire_image", "acquire_spectra")
    graph.add_edge("acquire_spectra", END)
    return graph.compile()
