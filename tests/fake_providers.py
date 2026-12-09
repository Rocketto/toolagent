"""
Fake OpenAI / Anthropic / Gemini servers for tests: a stand-in for `requests.Session`. Each request is checked against
the documented rules of the API it targets (auth headers, message shape, tool schema): a body the real service would
reject fails the test. No network.

`script` lets a test dictate the model's successive replies: ("tool", name, args) or ("text", "...").
"""
import json
import re

import requests

KEYS = {"openai": "sk-proj-" + "a" * 40, "anthropic": "sk-ant-api03-" + "b" * 40, "google": "AIza" + "c" * 35}


class FakeResponse:
    def __init__(self, status_code=200, body=None, headers=None):
        self.status_code, self._body, self.headers = status_code, body, headers or {}
        self.text = json.dumps(body) if body is not None else ""

    def json(self):
        if self._body is None:
            raise ValueError("no JSON")
        return self._body


def _walk_types(schema, path="parameters"):
    """Gemini rejects a list-typed `type`."""
    if isinstance(schema, dict):
        for k, v in schema.items():
            if k == "type" and not isinstance(v, str):
                raise AssertionError(f"Gemini: non-string type at {path}")
            if isinstance(v, (dict, list)):
                _walk_types(v, f"{path}.{k}")
    elif isinstance(schema, list):
        for i, v in enumerate(schema):
            _walk_types(v, f"{path}[{i}]")


class FakeAI:
    def __init__(self):
        self.keys = dict(KEYS)
        self.calls: list[dict] = []
        self.errors: list[dict] = []
        self.script: list[tuple] = []
        self.reply_text = "Hello!"
        self.no_temperature_models: set[str] = set()
        self.down = False

    def queue_error(self, provider, status, body=None, times=1, headers=None):
        self.errors.append({"provider": provider, "status": status, "body": body or {}, "times": times, "headers": headers or {}})

    @staticmethod
    def _provider(url):
        return "openai" if "openai.com" in url else "anthropic" if "anthropic.com" in url else "google"

    @staticmethod
    def _key(provider, headers):
        if provider == "openai":
            return (headers.get("Authorization") or "").removeprefix("Bearer ").strip()
        return headers.get("x-api-key") or headers.get("x-goog-api-key") or ""

    def _next(self, has_tools):
        """Next scripted reply: ("tool", name, args) only when tools were offered, else the text."""
        if self.script:
            step = self.script[0]
            if step[0] == "tool" and not has_tools:
                return ("text", "(no tools left, answering in text)")
            return self.script.pop(0)
        return ("text", self.reply_text)

    def request(self, method, url, headers=None, json=None, timeout=None, **kw):
        if self.down:
            raise requests.ConnectionError("network down (simulated)")
        provider = self._provider(url)
        headers = headers or {}
        self.calls.append({"provider": provider, "method": method, "url": url, "key": self._key(provider, headers), "body": json})
        for err in self.errors:
            if err["provider"] == provider and err["times"] > 0:
                err["times"] -= 1
                return FakeResponse(err["status"], err["body"], err["headers"])
        if self._key(provider, headers) != self.keys.get(provider):
            return self._auth_error(provider)
        return getattr(self, f"_{provider}")(url, headers, json)

    @staticmethod
    def _auth_error(provider):
        if provider == "google":
            return FakeResponse(400, {"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.", "status": "INVALID_ARGUMENT"}})
        if provider == "anthropic":
            return FakeResponse(401, {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})
        return FakeResponse(401, {"error": {"message": "Incorrect API key provided", "code": "invalid_api_key"}})

    def _openai(self, url, headers, body):
        assert url.endswith("/v1/chat/completions") and "max_tokens" not in body and body["max_completion_tokens"] > 0
        assert all(m["role"] in ("system", "user", "assistant") and isinstance(m["content"], str) for m in body["messages"])
        if "temperature" in body and body["model"] in self.no_temperature_models:
            return FakeResponse(400, {"error": {"message": "Unsupported value: 'temperature' does not support 0 with this model."}})
        for tool in body.get("tools") or []:
            assert tool["type"] == "function" and {"name", "parameters"} <= set(tool["function"])
        kind = self._next(bool(body.get("tools")))
        if kind[0] == "tool":
            call = {"id": "c1", "type": "function", "function": {"name": kind[1], "arguments": json_dumps(kind[2])}}
            return FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}}]})
        return FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": kind[1]}}]})

    def _anthropic(self, url, headers, body):
        assert url.endswith("/v1/messages") and headers.get("anthropic-version") and body["max_tokens"] > 0
        roles = [m["role"] for m in body["messages"]]
        assert roles and roles[0] == "user" and all(a != b for a, b in zip(roles, roles[1:])), f"invalid Claude roles: {roles}"
        if "temperature" in body and body["model"] in self.no_temperature_models:
            return FakeResponse(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "`temperature` is deprecated for this model."}})
        for tool in body.get("tools") or []:
            assert {"name", "description", "input_schema"} <= set(tool) and tool["input_schema"]["type"] == "object"
        kind = self._next(bool(body.get("tools")))
        if kind[0] == "tool":
            return FakeResponse(200, {"type": "message", "content": [{"type": "text", "text": "On it."},
                                                                       {"type": "tool_use", "id": "t1", "name": kind[1], "input": kind[2]}]})
        return FakeResponse(200, {"type": "message", "content": [{"type": "text", "text": kind[1]}]})

    def _google(self, url, headers, body):
        assert re.search(r"/models/([^:]+):generateContent", url)
        roles = [c["role"] for c in body["contents"]]
        assert roles and roles[0] == "user" and all(a != b for a, b in zip(roles, roles[1:])) and set(roles) <= {"user", "model"}, f"invalid Gemini roles: {roles}"
        assert body["generationConfig"]["maxOutputTokens"] > 0
        for group in body.get("tools") or []:
            for decl in group["functionDeclarations"]:
                _walk_types(decl["parameters"])
        kind = self._next(bool(body.get("tools")))
        if kind[0] == "tool":
            part = {"functionCall": {"name": kind[1], "args": kind[2]}}
        else:
            part = {"text": kind[1]}
        return FakeResponse(200, {"candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}]})


def json_dumps(value):
    return json.dumps(value, ensure_ascii=False)
