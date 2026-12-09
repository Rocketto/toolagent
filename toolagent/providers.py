"""
One interface over OpenAI, Anthropic (Claude) and Google (Gemini), using plain HTTP (`requests`): no SDK to keep up
with, and a fake `requests.Session` is enough to test everything offline.

    complete(provider, api_key, model, system=..., messages=[{"role", "content"}], tools=[OpenAI format]) -> Completion

Tools are described once, in OpenAI "function calling" format, and translated for Claude (`input_schema`) and Gemini
(`functionDeclarations`, with list-typed JSON Schema types such as ["string", "null"] rewritten as type + nullable).
"""
import json
import time
from dataclasses import dataclass

import requests

from toolagent.errors import (
    AIAuthError, AIBadResponse, AIModelError, AIQuotaError, AIRateLimitError, AIUnavailableError,
)

TIMEOUT = 60
MAX_TRIES = 3

PROVIDERS = {
    "openai": {"label": "OpenAI", "default_model": "gpt-4.1-mini"},
    "anthropic": {"label": "Anthropic", "default_model": "claude-haiku-4-5-20251001"},
    "google": {"label": "Google", "default_model": "gemini-2.5-flash"},
}


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class Completion:
    text: str = ""
    tool_call: ToolCall | None = None


# ------------------------------------------------------------------ HTTP and errors
def _message(resp) -> tuple[str, str]:
    """(short provider message, whole body lower-cased for detection)."""
    try:
        body = resp.json()
    except ValueError:
        return (resp.text or "")[:200], (resp.text or "").lower()
    err = body.get("error") if isinstance(body, dict) else None
    msg = ""
    if isinstance(err, dict):
        msg = err.get("message") or err.get("status") or ""
    elif isinstance(err, str):
        msg = err
    return str(msg)[:300], json.dumps(body, ensure_ascii=False).lower()


_QUOTA_WORDS = ("insufficient_quota", "credit balance", "billing", "exceeded your current quota")


def _raise_for(resp, provider: str) -> None:
    status = resp.status_code
    raw, blob = _message(resp)
    label = PROVIDERS[provider]["label"]
    if status in (401, 403) or (status == 400 and "api key not valid" in blob) or "invalid x-api-key" in blob or "incorrect api key" in blob:
        raise AIAuthError(f"{label} rejected this API key. Check that it is complete, active and from {label}.", status=status)
    if status == 402 or (status in (400, 429) and any(w in blob for w in _QUOTA_WORDS)):
        raise AIQuotaError(f"Your {label} credit is exhausted or billing is not enabled.", status=status)
    if status == 429:
        raise AIRateLimitError(f"{label} is rate limiting requests: retry in a moment.", status=status, retryable=True)
    if status == 404 or (status == 400 and "model" in blob and any(w in blob for w in ("not found", "does not exist", "not supported", "invalid model"))):
        raise AIModelError(f"The requested model is not available with this key ({raw or 'not found'}).", status=status)
    if status >= 500 or status == 529:
        raise AIUnavailableError(f"{label} is temporarily unavailable or overloaded.", status=status, retryable=True)
    raise AIBadResponse(f"{label} refused the request ({raw or 'error ' + str(status)}).", status=status)


def _send(session, method, url, headers, provider, payload=None, sleep=time.sleep):
    """Send with a bounded retry on overload, rate limits and network errors. Quota errors are never retried.
    Safe because text generation has no side effects."""
    for attempt in range(MAX_TRIES):
        last = attempt == MAX_TRIES - 1
        try:
            resp = session.request(method, url, headers=headers, json=payload, timeout=TIMEOUT)
        except requests.RequestException as exc:
            if last:
                raise AIUnavailableError(f"Cannot reach {PROVIDERS[provider]['label']} right now.", retryable=True) from exc
            sleep(1.5 * (attempt + 1))
            continue
        if resp.status_code < 400:
            return resp
        _, blob = _message(resp)
        transient = resp.status_code in (500, 502, 503, 504, 529) or (resp.status_code == 429 and not any(w in blob for w in _QUOTA_WORDS))
        if transient and not last:
            try:
                wait = min(float(resp.headers.get("Retry-After") or 0), 10)
            except (TypeError, ValueError):
                wait = 0
            sleep(wait or 1.5 * (attempt + 1))
            continue
        return resp
    return resp  # pragma: no cover


# ------------------------------------------------------------------ tools: OpenAI format -> other formats
def _tool_defs(tools):
    return [t["function"] for t in tools]


def _gemini_schema(schema):
    """Subset of OpenAPI accepted by Gemini: no list-typed `type` (["string","null"] -> string + nullable)."""
    if not isinstance(schema, dict):
        return schema
    out: dict = {}
    for key, value in schema.items():
        if key == "type" and isinstance(value, list):
            kinds = [v for v in value if v != "null"]
            out["type"] = kinds[0] if kinds else "string"
            if "null" in value:
                out["nullable"] = True
        elif key == "properties":
            out[key] = {k: _gemini_schema(v) for k, v in value.items()}
        elif key == "items":
            out[key] = _gemini_schema(value)
        elif key in ("type", "description", "required", "enum", "format", "nullable"):
            out[key] = value
    return out


def _merge_alternating(messages):
    """Claude and Gemini require alternating user/assistant turns, starting with a user turn."""
    merged: list[dict] = []
    for m in messages:
        if not m["content"]:
            continue
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1]["content"] += "\n\n" + m["content"]
        else:
            merged.append({"role": m["role"], "content": m["content"]})
    while merged and merged[0]["role"] != "user":
        merged.pop(0)
    return merged


# ------------------------------------------------------------------ OpenAI
def _openai(session, key, model, system, messages, tools, temperature, max_tokens, sleep, _retry=False):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": m["role"], "content": m["content"]} for m in messages]
    body = {"model": model, "messages": msgs, "max_completion_tokens": max_tokens}
    if temperature is not None and not _retry:
        body["temperature"] = temperature
    if tools:
        body["tools"], body["tool_choice"] = tools, "auto"
    resp = _send(session, "POST", "https://api.openai.com/v1/chat/completions", {"Authorization": f"Bearer {key}"}, "openai", body, sleep)
    if resp.status_code == 400 and not _retry and "temperature" in _message(resp)[1]:
        return _openai(session, key, model, system, messages, tools, temperature, max_tokens, sleep, _retry=True)  # some models fix their temperature
    if resp.status_code >= 400:
        _raise_for(resp, "openai")
    try:
        message = resp.json()["choices"][0]["message"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise AIBadResponse("Unexpected response from OpenAI.")
    calls = message.get("tool_calls") or []
    if calls:
        fn = calls[0]["function"]
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except ValueError:
            raise AIBadResponse("OpenAI returned an unreadable tool call.")
        return Completion(message.get("content") or "", ToolCall(fn["name"], args))
    return Completion((message.get("content") or "").strip())


# ------------------------------------------------------------------ Anthropic
def _anthropic(session, key, model, system, messages, tools, temperature, max_tokens, sleep, _retry=False):
    body = {"model": model, "max_tokens": max_tokens, "messages": _merge_alternating(messages)}
    if system:
        body["system"] = system
    if temperature is not None and not _retry:
        body["temperature"] = temperature
    if tools:
        body["tools"] = [{"name": t["name"], "description": t.get("description", ""), "input_schema": t["parameters"]} for t in _tool_defs(tools)]
        body["tool_choice"] = {"type": "auto"}
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    resp = _send(session, "POST", "https://api.anthropic.com/v1/messages", headers, "anthropic", body, sleep)
    if resp.status_code == 400 and not _retry and "temperature" in _message(resp)[1]:
        return _anthropic(session, key, model, system, messages, tools, temperature, max_tokens, sleep, _retry=True)
    if resp.status_code >= 400:
        _raise_for(resp, "anthropic")
    try:
        blocks = resp.json()["content"]
    except (ValueError, KeyError, TypeError):
        raise AIBadResponse("Unexpected response from Anthropic.")
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
    for b in blocks:
        if b.get("type") == "tool_use":
            return Completion(text, ToolCall(b["name"], b.get("input") or {}))
    return Completion(text)


# ------------------------------------------------------------------ Google
def _gemini(session, key, model, system, messages, tools, temperature, max_tokens, sleep):
    contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                for m in _merge_alternating(messages)]
    config: dict = {"maxOutputTokens": max_tokens + 1500}  # headroom: "thinking" models spend part of the budget reasoning
    if temperature is not None:
        config["temperature"] = temperature
    body: dict = {"contents": contents, "generationConfig": config}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if tools:
        body["tools"] = [{"functionDeclarations": [{"name": t["name"], "description": t.get("description", ""),
                                                    "parameters": _gemini_schema(t["parameters"])} for t in _tool_defs(tools)]}]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    resp = _send(session, "POST", url, {"x-goog-api-key": key}, "google", body, sleep)
    if resp.status_code >= 400:
        _raise_for(resp, "google")
    try:
        data = resp.json()
        candidate = (data.get("candidates") or [None])[0]
    except ValueError:
        raise AIBadResponse("Unexpected response from Gemini.")
    if not candidate or not (candidate.get("content") or {}).get("parts"):
        reason = (candidate or {}).get("finishReason") or (data.get("promptFeedback") or {}).get("blockReason") or "empty response"
        raise AIBadResponse(f"Gemini produced no answer ({reason}).")
    parts = candidate["content"]["parts"]
    text = "".join(p.get("text", "") for p in parts if "text" in p).strip()
    for p in parts:
        if "functionCall" in p:
            return Completion(text, ToolCall(p["functionCall"]["name"], p["functionCall"].get("args") or {}))
    return Completion(text)


_ADAPTERS = {"openai": _openai, "anthropic": _anthropic, "google": _gemini}


def complete(provider, api_key, model=None, *, system=None, messages, tools=None, temperature=None, max_tokens=800,
             session=None, sleep=time.sleep) -> Completion:
    if provider not in _ADAPTERS:
        raise AIBadResponse("Unknown AI provider.")
    model = model or PROVIDERS[provider]["default_model"]
    result = _ADAPTERS[provider](session or requests.Session(), api_key, model, system, messages, tools, temperature, max_tokens, sleep)
    if not result.text and result.tool_call is None:
        raise AIBadResponse(f"{PROVIDERS[provider]['label']} returned an empty response.")
    return result
