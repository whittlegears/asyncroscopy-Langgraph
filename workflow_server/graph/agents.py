"""The model behind an agent node: how it is asked, what tools it gets, and the loop until it answers."""

import base64
import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable

import httpx2
import numpy as np
from imageio.v3 import imwrite
from skimage.transform import resize

from ..core.expressions import Names
from ..core.roles import Rule, Rules, ScopeError, Stopped, ValueType, check_args, roles
from ..core.scope import plain
from ..settings import AgentSettings
from ..utils import event_log
from ..utils.event_log import Event
from .tools import tool_inputs

if TYPE_CHECKING:
    from .graph import Agent, Job

rules = (
    "You do one task inside a running microscope workflow. Follow the skill below. Use only the tools you are given, and use them for every fact. "
    "Never invent a value. When the task is done, call the tool answer with the result. If you cannot do the task, call the tool give_up with the reason."
)
call_a_tool = "Call a tool. Call answer when the task is done, or give_up when it cannot be done."
widest = 896
longest_reply = 8000
Message = dict[str, Any]
Call = dict[str, Any]
Offer = tuple[str, Rules, Callable[[Names], Names]]


class GaveUp(ScopeError):
    """The agent called give_up."""


class NotJson(ValueError):
    """The model wrote a tool call whose arguments cannot be read."""


def arguments(call: Call) -> dict[str, Any]:
    """The arguments of a tool call, read from JSON text when the model sent text."""
    args = call["args"]
    try:
        return json.loads(args or "{}") if isinstance(args, str) else args or {}
    except json.JSONDecodeError as problem:
        raise NotJson(f"the arguments are not JSON: {problem}") from None


def picture(image: np.ndarray) -> str:
    """The image as a PNG in base64, stretched to its contrast and made small enough for a model."""
    image = np.asarray(image, dtype=float)
    low, high = np.nanpercentile(image, [0.5, 99.5])
    shown = np.clip((np.nan_to_num(image, nan=low) - low) / ((high - low) or 1.0), 0, 1)
    if max(shown.shape[:2]) > widest:
        scale = widest / max(shown.shape[:2])
        shown = resize(
            shown,
            (round(shown.shape[0] * scale), round(shown.shape[1] * scale), *shown.shape[2:]),
            anti_aliasing=True,
        )
    file = io.BytesIO()
    imwrite(file, (shown * 255).astype(np.uint8), extension=".png")
    return base64.b64encode(file.getvalue()).decode()


def schema(rule: Rule) -> dict[str, Any]:
    """A rule as a JSON schema for the model."""
    kind = rule.get("type")
    made = (
        {"type": {ValueType.LIST: "array"}.get(kind, kind)}
        if kind not in (None, ValueType.ANY, ValueType.IMAGE)
        else {}
    )
    about = " ".join(
        part for part in (rule.get("doc", ""), f"In {rule['unit']}." if rule.get("unit") else "") if part
    )
    for ours, theirs in (("min", "minimum"), ("max", "maximum"), ("choices", "enum")):
        if rule.get(ours) is not None:
            made[theirs] = rule[ours]
    return {**made, **({"description": about} if about else {})}


def function(name: str, doc: str, takes: Rules) -> dict[str, Any]:
    """A tool as the model sees it: its name, what it does and its parameters."""
    needed = [key for key, rule in takes.items() if "default" not in rule]
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": doc,
            "parameters": {
                "type": "object",
                "properties": {key: schema(rule) for key, rule in takes.items()},
                "required": needed,
            },
        },
    }


@dataclass(frozen=True)
class Turn:
    """One reply of the model: its text, its tool calls and the tokens the server counted."""

    text: str
    calls: list[Call]
    tokens_read: int
    tokens_written: int


def openai_messages(messages: list[Message]) -> list[Message]:
    """Our messages in the OpenAI chat format. Images become image parts, and tool calls carry JSON text arguments."""
    sent = []
    for message in messages:
        one: Message = {"role": message["role"], "content": message["content"]}
        if message.get("images"):
            one["content"] = [
                {"type": "text", "text": message["content"]},
                *(
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}}
                    for image in message["images"]
                ),
            ]
        if message.get("calls"):
            one["tool_calls"] = [openai_call(call) for call in message["calls"]]
        if message.get("tool"):
            one["tool_call_id"] = message["id"]
        sent.append(one)
    return sent


def openai_call(call: Call) -> dict[str, Any]:
    """One tool call in the OpenAI chat format, with its arguments as JSON text."""
    args = call["args"] if isinstance(call["args"], str) else json.dumps(call["args"])
    return {"id": call["id"], "type": "function", "function": {"name": call["name"], "arguments": args}}


def ollama_messages(messages: list[Message]) -> list[Message]:
    """Our messages in the Ollama chat format. Images stay as a list, and a tool reply names its tool."""
    sent = []
    for message in messages:
        one = {"role": message["role"], "content": message["content"]}
        if message.get("images"):
            one["images"] = message["images"]
        if message.get("calls"):
            one["tool_calls"] = [
                {"function": {"name": call["name"], "arguments": call["args"]}} for call in message["calls"]
            ]
        if message.get("tool"):
            one["tool_name"] = message["tool"]
        sent.append(one)
    return sent


class Model:
    """A language model on an Ollama server, or on a server with an OpenAI-compatible /v1 API."""

    def __init__(self, settings: AgentSettings) -> None:
        self.settings, self.secret = (
            settings,
            os.environ.get(settings.key_env, "") if settings.key_env else "",
        )
        # Ollama's own API, unless the URL is an OpenAI-compatible one: .../v1, or Google AI Studio's .../openai
        self.native = not settings.url.rstrip("/").endswith(("/v1", "/openai"))
        self.anthropic = settings.url.rstrip("/") == "https://api.anthropic.com/v1"
        self.google = settings.url.rstrip("/").endswith("/openai")  # Google AI Studio takes no seed
        self.worker = ThreadPoolExecutor(1, "model")

    def name(self, agent: "Agent") -> str:
        """The model that agent uses: its own, or the one in the settings."""
        return agent.spec.get("model") or self.settings.model

    def ask(
        self, name: str, messages: list[Message], tools: list[dict[str, Any]], job: "Job"
    ) -> tuple[str, list[Call]]:
        """One turn of the model. It waits in a worker thread, so a stop of the run ends the wait."""
        limit = min(self.settings.timeout_s, job.left())
        future = self.worker.submit(copy_context().run, self.chat, name, messages, tools, limit)
        while True:
            try:
                return future.result(0.2)
            except TimeoutError:
                if future.done():
                    raise ScopeError(f"the model {name} gave no answer in time") from None
                if job.scope.stop_flag.is_set():
                    raise Stopped("the run was stopped while the model was thinking") from None
            except httpx2.HTTPError as problem:
                raise ScopeError(
                    f"the model {name} at {self.settings.url} did not answer: {str(problem) or type(problem).__name__}"
                ) from problem

    def chat(
        self, name: str, messages: list[Message], tools: list[dict[str, Any]], limit: float
    ) -> tuple[str, list[Call]]:
        """One turn: the model's text and its tool calls. The log gets the tokens that the server counted."""
        with event_log.timed(Event.MODEL, model=name, messages=len(messages)) as facts:
            turn = (self._native if self.native else self._open)(name, messages, tools, limit)
            facts.update(tokens_read=turn.tokens_read, tokens_written=turn.tokens_written)
            facts["calls"] = [call["name"] for call in turn.calls]
            event_log.count(turn.tokens_read, turn.tokens_written)
            return turn.text, turn.calls

    def _post(self, path: str, body: dict[str, Any], limit: float) -> dict[str, Any]:
        """Send body to the model server and give its JSON reply."""
        headers = {"Authorization": f"Bearer {self.secret}"} if self.secret else {}
        if self.anthropic:
            headers["anthropic-version"] = "2023-06-01"
            if self.settings.workspace:
                headers["anthropic-workspace-id"] = self.settings.workspace
        # A hosted model that is busy (429, 502, 503, 504) is asked again after a pause, so the author does not read a busy
        # server as a refused call.
        for pause in (5, 15, 30, 60, 120, 0):
            got = httpx2.post(self.settings.url.rstrip("/") + path, json=body, headers=headers, timeout=limit)
            if got.status_code not in (429, 502, 503, 504) or not pause:
                break
            time.sleep(pause)
        if got.status_code != 200:
            raise ScopeError(f"the model {body['model']} refused: {got.status_code} {got.text[:300]}")
        return got.json()

    def _native(self, name: str, messages: list[Message], tools: list[dict[str, Any]], limit: float) -> Turn:
        """One turn through the Ollama /api/chat endpoint."""
        got = self._post(
            "/api/chat",
            {
                "model": name,
                "messages": ollama_messages(messages),
                "tools": tools,
                "stream": False,
                "think": False,
                "keep_alive": "30m",
                "options": {"num_ctx": self.settings.context, "temperature": 0, "seed": 1},
            },
            limit,
        )
        said = got["message"]
        calls = [
            {"id": f"call_{i}", "name": call["function"]["name"], "args": call["function"]["arguments"]}
            for i, call in enumerate(said.get("tool_calls") or [])
        ]
        return Turn(
            said.get("content") or "", calls, got.get("prompt_eval_count") or 0, got.get("eval_count") or 0
        )

    def _open(self, name: str, messages: list[Message], tools: list[dict[str, Any]], limit: float) -> Turn:
        """One turn through an OpenAI-compatible /chat/completions endpoint."""
        sent = openai_messages(messages)
        options = (
            {"max_tokens": 8192}
            if self.anthropic
            else {"temperature": 0}
            if self.google
            else {"temperature": 0, "seed": 1}
        )
        got = self._post(
            "/chat/completions",
            {"model": name, "messages": sent, "tools": tools, **options},
            limit,
        )
        said, used = got["choices"][0]["message"], got.get("usage") or {}
        calls = [
            {"id": call["id"], "name": call["function"]["name"], "args": call["function"]["arguments"]}
            for call in said.get("tool_calls") or []
        ]
        return Turn(
            said.get("content") or "",
            calls,
            used.get("prompt_tokens") or 0,
            used.get("completion_tokens") or 0,
        )


def offers(job: "Job", agent: "Agent") -> dict[str, Offer]:
    """The tools of an agent, by the name the model sees: its description, its inputs, and what runs it."""
    offered: dict[str, Offer] = {}
    for name in agent.tools:
        safe = re.sub(r"[^a-zA-Z0-9_]", "_", name)
        if name in roles:
            offered.update(role_offers(job, name, safe))
        elif "." in name:
            card = agent.book.tool(name)
            work = partial(use_tool, job, name)
            offered[safe] = (card["description"][:1000], tool_inputs(card), work)
        else:
            child = agent.helper(name)
            offered[safe] = (child.spec["description"], child.inputs, partial(job.inside, name, child))
    return offered


def role_offers(job: "Job", name: str, safe: str) -> dict[str, Offer]:
    """The tools of one role: a tool to set it, a tool to read it, or both."""
    role, offered = roles[name], {}
    if role.can_act:
        seen = f"set_{safe}" if role.can_read else safe
        offered[seen] = (role.doc, role.sets, lambda args: job.scope.act(name, **args))
    if role.can_read and name not in job.scope.unreadable:
        offered[f"read_{safe}"] = (f"Read: {role.doc}", {}, lambda args: job.scope.read(name))
    return offered


def use_tool(job: "Job", name: str, args: Names) -> Names:
    """Call a connected tool in the time the run has left."""
    return job.scope.use(name, args, job.left())


def images_in(value: Any) -> list[np.ndarray]:
    """The images among the values of a result, also those in a list."""
    found = value.values() if isinstance(value, dict) else []
    parts = [item for one in found for item in (one if isinstance(one, list) else [one])]
    return [item for item in parts if getattr(item, "ndim", 0) in (2, 3) and min(item.shape[:2]) > 1]


def attempt(job: "Job", offered: dict[str, Offer], call: Call, turn: int) -> Names:
    """Run one tool call of the model, as an entry in the trace of the run."""
    args = arguments(call)
    if call["name"] == "give_up":
        raise GaveUp(str(args.get("reason") or "no reason given"))
    if call["name"] not in offered:
        raise ValueError(
            f"there is no tool {call['name']}; tools: {', '.join([*offered, 'answer', 'give_up'])}"
        )
    _, takes, work = offered[call["name"]]
    label = "/".join([*job.path, call["name"]])
    return job.logged(
        {"node": label, "visit": turn + 1, "given": plain(args)},
        lambda entry: work(check_args(call["name"], args, takes)),
    )


def converse(job: "Job", agent: "Agent", inputs: Names) -> Names:
    """Give the agent its task, and let the model call tools until it answers, gives up or runs out of turns."""
    name = job.model.name(agent)
    if not name:
        raise ScopeError(f"the agent {agent.name} has no model; give agent.model in the config")
    offered = offers(job, agent)
    functions = agent_functions(agent, offered)
    messages = first_messages(agent, inputs)
    turns = agent.spec.get("max_turns") or job.model.settings.max_turns
    outcome = {"agent": agent.name, "status": "failed"}
    try:
        for turn in range(turns):
            text, calls = job.model.ask(name, messages, functions, job)
            messages.append({"role": "assistant", "content": text, "calls": calls})
            if not calls:
                messages.append({"role": "user", "content": call_a_tool})
            answer = take_turn(job, agent, offered, calls, turn, messages)
            if answer is not None:
                outcome.update(status="answered", answer=plain(answer))
                return answer
        raise ScopeError(f"the agent {agent.name} gave no answer in {turns} turns")
    except (ScopeError, ValueError) as problem:
        status = {Stopped: "stopped", GaveUp: "gave_up"}.get(type(problem), "failed")
        outcome.update(status=status, error=str(problem))
        raise
    finally:
        if job.remember:
            job.remember(agent, f"run {job.run_id} | {'/'.join(job.path) or agent.name}", outcome)


def agent_functions(agent: "Agent", offered: dict[str, Offer]) -> list[dict[str, Any]]:
    """The agent's tools, and the two that end its task."""
    why = {"reason": {"type": ValueType.STRING, "doc": "what stopped you"}}
    return [
        *(function(name, doc, takes) for name, (doc, takes, _) in offered.items()),
        function("answer", "Give the result and end the task.", agent.answer),
        function("give_up", "End the task without a result.", why),
    ]


def first_messages(agent: "Agent", inputs: Names) -> list[Message]:
    """The system message with the rules and skill, and the user message with the task and inputs."""
    given = json.dumps(plain(inputs), ensure_ascii=False)
    return [
        {"role": "system", "content": f"{rules}\n\n# Skill: {agent.name}\n\n{agent.spec['skill']}"},
        {
            "role": "user",
            "content": f"{agent.spec['description']}\n\nInputs: {given}",
            "images": [picture(image) for image in images_in(inputs)],
        },
    ]


def take_turn(
    job: "Job",
    agent: "Agent",
    offered: dict[str, Offer],
    calls: list[Call],
    turn: int,
    messages: list[Message],
) -> Names | None:
    """Do the calls of one turn and add each reply to messages. Give the answer when the model gave it.

    A failed call is told to the model, so it can try again. A stop or give_up ends the conversation."""
    pictures = []
    for call in calls:
        job.left()
        try:
            if call["name"] == "answer":
                return check_args("answer", arguments(call), agent.answer)
            got = attempt(job, offered, call, turn)
            pictures += [(call["name"], image) for image in images_in(got)[:4]]
            said = json.dumps(plain(got), ensure_ascii=False)
        except (Stopped, GaveUp):
            raise
        except (ScopeError, ValueError) as problem:
            said = f"error: {problem}"
        reply = {"role": "tool", "tool": call["name"], "id": call["id"], "content": said[:longest_reply]}
        messages.append(reply)
    for tool, image in pictures:
        messages.append({"role": "user", "content": f"The picture from {tool}.", "images": [picture(image)]})
    return None
