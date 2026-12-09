"""Runs the agent loop end to end without any API key, against the fake provider used in the tests.

    python -m examples.demo_offline
"""
import functools

from tests.fake_providers import FakeAI
from toolagent import ACTION, CONFIRM, READ, Tool, providers, run_agent

INVOICES = {"F-1": {"client": "Laura", "amount": 450, "paid": False}}
obj = {"type": "object", "properties": {"invoice_id": {"type": "string"}}}

tools = [
    Tool("get_invoice", "Read one invoice.", obj, lambda a: INVOICES.get(a["invoice_id"], {"error": "not found"}), READ),
    Tool("mark_paid", "Mark an invoice as paid.", obj, lambda a: INVOICES[a["invoice_id"]].update(paid=True) or {"ok": True}, ACTION),
    Tool("draft_invoice", "Propose a new invoice for a human to confirm.", obj, lambda a: {}, CONFIRM),
]

fake = FakeAI()
fake.script = [("tool", "get_invoice", {"invoice_id": "F-1"}), ("tool", "mark_paid", {"invoice_id": "F-1"}), ("text", "Laura's invoice F-1 (450 EUR) is now marked as paid.")]
complete = functools.partial(providers.complete, "anthropic", fake.keys["anthropic"], session=fake)
result = run_agent(complete, system="You assist an event provider.", messages=[{"role": "user", "content": "Laura just paid F-1."}], tools=tools)
print(result.text)
for kind, name, args in result.trace:
    print(f"  {kind:7} {name} {args}")
print("state:", INVOICES)
