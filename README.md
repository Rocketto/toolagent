# toolagent

A small tool-calling agent loop that works the same on **OpenAI, Claude and Gemini**, written over plain HTTP (`requests`, no vendor SDK) and tested entirely offline.

It is extracted and generalised from the AI layer of [Presmile](https://presmile.fr), a SaaS I built for independent event providers (quotes, planning, invoicing), where an assistant looks things up in the user's data and then edits quotes or prepares invoices. This repository contains only the generic part: no product code, prompts or customer data.

## Why it exists

An agent that acts on real business data has to do more than call a model:

- **Look up before answering.** Read-only tools let the model fetch what it needs instead of guessing.
- **Act, one step at a time.** "Rename it and set the deposit to 50%" becomes two actions, run in order.
- **Keep a human in the loop.** A `CONFIRM` tool is never executed: the loop stops and returns the proposal, so a person decides.
- **Stay bounded.** Capped read rounds and actions, a stop when the same action is requested twice, and on the last round the tools are withdrawn so the model must answer in text.
- **Survive failures.** A tool that raises is reported back to the model instead of crashing the conversation.

## Design notes

- **One tool format.** Tools are described once in OpenAI function-calling format and translated for Claude (`input_schema`) and Gemini (`functionDeclarations`; list-typed JSON Schema types such as `["string", "null"]` become a type plus `nullable`).
- **Provider quirks live in one place.** Claude and Gemini need strictly alternating user/assistant turns, so consecutive messages are merged. Models that refuse a fixed `temperature` are retried without it.
- **Errors you can act on.** Auth, model, quota, rate-limit, unavailable and bad-response errors are distinct, with user-facing messages. Overload and rate limits are retried with backoff (honouring `Retry-After`); a quota error is never retried.
- **Offline tests.** `tests/fake_providers.py` stands in for `requests.Session` and validates each request against the documented rules of the API it targets (auth headers, message roles, tool schema), so a body the real service would reject fails the test.

## Usage

```python
import functools
from toolagent import Tool, READ, ACTION, CONFIRM, providers, run_agent

tools = [
    Tool("get_invoice", "Read one invoice.", {"type": "object", "properties": {"invoice_id": {"type": "string"}}},
         lambda args: db.invoice(args["invoice_id"]), READ),
    Tool("mark_paid", "Mark an invoice as paid.", {"type": "object", "properties": {"invoice_id": {"type": "string"}}},
         lambda args: db.mark_paid(args["invoice_id"]), ACTION),
]

complete = functools.partial(providers.complete, "anthropic", API_KEY, "claude-haiku-4-5-20251001")
result = run_agent(complete, system="You assist an event provider.",
                   messages=[{"role": "user", "content": "Laura just paid F-1."}], tools=tools)
print(result.text, result.trace, result.proposals)
```

Run the offline demo (no API key needed) and the tests:

```bash
pip install -e ".[test]"
python -m examples.demo_offline
pytest
```

## Limits

- Tool results are fed back as plain user messages rather than each provider's native tool-result blocks. That keeps a single code path for three providers, at the cost of the model seeing a text transcript.
- Only the first tool call of a reply is handled.
- The tests check that requests are well-formed and that the loop behaves; they do not evaluate the quality of a model's answers. There is no eval harness yet.
- Text only: attachments, streaming and voice are not included.
