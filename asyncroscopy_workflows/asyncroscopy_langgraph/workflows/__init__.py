import importlib
import pkgutil
from pathlib import Path

import yaml

from asyncroscopy_langgraph.instrument import Instrument

config = yaml.safe_load((Path(__file__).parents[3] / "configs" / "langgraph.yaml").read_text())["langgraph"]


def workflows() -> dict:
    return {module.name: importlib.import_module(f"{__name__}.{module.name}").build
            for module in pkgutil.iter_modules(__path__)}


def list_workflows() -> list[dict]:
    listed = []
    for name, build in workflows().items():
        schema = build().get_input_jsonschema()
        listed.append({"name": name, "inputs": schema.get("properties", {}), "required": schema.get("required", [])})
    return listed


async def run_workflow(name: str, url: str | None = None, **inputs):
    builds = workflows()
    if name not in builds:
        raise ValueError(f"no workflow {name!r}. There are {sorted(builds)}")
    missing = sorted(set(builds[name]().get_input_jsonschema().get("required", [])) - set(inputs))
    if missing:
        raise ValueError(f"workflow {name!r} needs {missing}")
    restore = getattr(importlib.import_module(f"{__name__}.{name}"), "restore", None)
    async with Instrument(url or config["instrument"]) as instrument:
        state = dict(inputs)
        try:
            async for state in builds[name]().astream(inputs, context=instrument, stream_mode="values"):
                pass
        finally:
            if restore:
                await restore(state, instrument)
        return state
