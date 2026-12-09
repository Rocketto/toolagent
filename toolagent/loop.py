"""
A small, provider-agnostic agent loop.

The model is given read tools and action tools. The loop runs until the model answers in text:

  * READ tool   -> executed here (errors are caught and fed back, never raised); the result is returned to the model.
  * ACTION tool -> executed here too, one after another ("rename it AND set the deposit to 50%" = two actions).
  * CONFIRM tool -> never executed: the loop stops and hands the proposal back, so a human decides.

Guard rails: a cap on read rounds and on actions, the same action asked twice with identical arguments stops the loop,
and on the very last round the tools are withdrawn so the model must answer in text.

Tool results are fed back as plain user messages rather than provider-specific "tool result" blocks. That keeps one
code path for all three providers; the trade-off is that the model sees a text transcript instead of native tool turns.
"""
import json
from dataclasses import dataclass, field
from typing import Any, Callable

from toolagent.providers import Completion

READ, ACTION, CONFIRM = "read", "action", "confirm"
MAX_RESULT_CHARS = 12000


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[[dict], Any]
    kind: str = READ

    def spec(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


@dataclass
class AgentResult:
    text: str = ""
    proposals: list = field(default_factory=list)  # CONFIRM tool calls waiting for a human decision
    trace: list = field(default_factory=list)      # (kind, tool name, arguments), in order


def _run_tool(tool: Tool, args: dict) -> str:
    try:
        out = tool.fn(args or {})
    except Exception as exc:  # a failing tool must not break the conversation
        out = {"error": f"tool failed ({exc.__class__.__name__})"}
    return json.dumps(out, ensure_ascii=False, default=str)[:MAX_RESULT_CHARS]


def run_agent(complete: Callable[..., Completion], *, system: str, messages: list[dict], tools: list[Tool],
              max_read_rounds: int = 5, max_actions: int = 6, **complete_kwargs) -> AgentResult:
    """`complete(system=, messages=, tools=, **kw) -> Completion` is any function that calls a model
    (for example `functools.partial(providers.complete, "anthropic", key, model)`)."""
    by_name = {t.name: t for t in tools}
    specs = [t.spec() for t in tools]
    convo = list(messages)
    done: set = set()
    result = AgentResult()
    actions = 0
    reads = 0
    total_rounds = max_read_rounds + max_actions
    for round_ in range(total_rounds + 1):
        last = round_ == total_rounds
        reply = complete(system=system, messages=convo, tools=None if last else specs, **complete_kwargs)
        call = reply.tool_call
        if call is None:
            result.text = reply.text
            return result
        tool = by_name.get(call.name)
        args_json = json.dumps(call.arguments or {}, ensure_ascii=False, sort_keys=True)
        if tool is None:
            convo += [{"role": "assistant", "content": f"(I tried an unknown tool: {call.name})"},
                      {"role": "user", "content": f"[{call.name} does not exist. Use only the tools you were given.]"}]
            continue
        if tool.kind == CONFIRM:
            result.proposals.append(call)
            result.trace.append((CONFIRM, call.name, call.arguments))
            result.text = reply.text
            return result
        if tool.kind == ACTION:
            if (call.name, args_json) in done or actions >= max_actions:
                result.text = reply.text
                return result  # nothing new to do
            done.add((call.name, args_json))
            actions += 1
            outcome = _run_tool(tool, call.arguments)
            result.trace.append((ACTION, call.name, call.arguments))
            convo += [{"role": "assistant", "content": f"(I act: {call.name} {args_json})"},
                      {"role": "user", "content": f"[Result of {call.name}]\n{outcome}\n[Do the next action if my request has one; "
                                                  "otherwise answer in one or two sentences saying what was done.]"}]
            continue
        reads += 1
        if reads > max_read_rounds:
            convo += [{"role": "user", "content": "[Read budget used up: answer now with what you have.]"}]
            continue
        outcome = _run_tool(tool, call.arguments)
        result.trace.append((READ, call.name, call.arguments))
        convo += [{"role": "assistant", "content": f"(I look up: {call.name} {args_json})"},
                  {"role": "user", "content": f"[Result of {call.name}, data to use to answer my request]\n{outcome}"}]
    return result
