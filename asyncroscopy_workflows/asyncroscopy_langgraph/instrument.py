import asyncio
import json
import uuid
from typing import Any

from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

class InstrumentError(RuntimeError):
    pass

def value_of(result: Any) -> Any:
    content = result.structured_content
    if isinstance(content, dict):
        return content["result"] if set(content) == {"result"} else content
    text = "".join(getattr(block, "text", "") for block in result.content)
    try:
        return json.loads(text)
    except ValueError:
        return text


class Instrument:

    def __init__(self, url: str) -> None:
        self.client = Client(StreamableHttpTransport(url, headers={"X-Asyncroscopy-Run": uuid.uuid4().hex}))
        self.space: dict = {}
        self.device = ""
        self.renewing: asyncio.Task | None = None

    async def __aenter__(self) -> "Instrument":
        await self.client.__aenter__()
        self.space = await self.call("action_space")
        images = [a for a in self.space["actions"] if a["role"] == "acquire.image"]
        main = [a for a in images if a.get("primary")] or images
        if not main:
            raise InstrumentError("this endpoint has no acquire.image action")
        self.device = main[0]["device"]
        while (await self.take_turn())["state"] != "held":
            await asyncio.sleep(2)
        self.renewing = asyncio.create_task(self.renew())
        return self

    async def __aexit__(self, *exc_info) -> None:
        if self.renewing:
            self.renewing.cancel()
        try:
            await self.call("give_turn")
        finally:
            await self.client.__aexit__(*exc_info)

    async def take_turn(self) -> dict:
        return await self.call("take_turn", {"what": "langgraph workflow", "lease_s": 60})

    async def renew(self) -> None:
        while True:
            await asyncio.sleep(15)
            await self.take_turn()

    async def call(self, tool: str, arguments: dict | None = None) -> Any:
        result = await self.client.call_tool(tool, arguments or {}, raise_on_error=False)
        if result.is_error:
            raise InstrumentError(f"{tool}: {value_of(result)}")
        return value_of(result)

    def action(self, role: str, names: set[str] | None = None, units: dict[str, str] | None = None) -> dict:
        found = []
        for action in self.space["actions"]:
            if action["role"] != role or action["device"] != self.device:
                continue
            required = {a["name"] for a in action["args"] if a.get("required")}
            allowed = {a["name"] for a in action["args"]}
            reported = {a["name"]: a.get("units") for a in action["args"]}
            if names is not None and not required <= names <= allowed:
                continue
            if units and any(reported.get(name) != unit for name, unit in units.items()):
                continue
            found.append(action)
        if len(found) != 1:
            tools = [a["tool"] for a in found]
            raise InstrumentError(
                f"{self.device} has {len(found)} {role} actions taking {sorted(names or [])} in {units or 'any units'}: {tools}")
        return found[0]

    async def act(self, role: str, units: dict[str, str] | None = None, **arguments: Any) -> Any:
        return await self.call(self.action(role, set(arguments), units)["tool"], arguments)

    async def read(self, name: str) -> Any:
        found = [s for s in self.space["state"] if s["name"] == name and s["source"] == "tool" and s["device"] == self.device]
        if len(found) != 1:
            raise InstrumentError(f"{self.device} has {len(found)} tools reading {name}")
        value = await self.call(found[0]["tool"])
        return dict(zip(found[0]["elements"], value)) if found[0].get("elements") else value
