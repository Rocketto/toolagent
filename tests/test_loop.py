import functools

import pytest

from tests.fake_providers import FakeAI
from toolagent import ACTION, CONFIRM, READ, Tool, providers, run_agent

DB = {"clients": {"laura": {"name": "Laura", "invoices": [{"id": "F-1", "amount": 450, "paid": False}]}}, "log": []}


def find_client(args):
    return DB["clients"].get(args["name"].lower(), {"error": "not found"})


def mark_paid(args):
    for c in DB["clients"].values():
        for inv in c["invoices"]:
            if inv["id"] == args["invoice_id"]:
                inv["paid"] = True
                DB["log"].append(inv["id"])
                return {"ok": True}
    return {"error": "unknown invoice"}


def boom(args):
    raise RuntimeError("database down")


S = {"type": "object", "properties": {"name": {"type": "string"}, "invoice_id": {"type": "string"}}}
TOOLS = [Tool("find_client", "Look up a client.", S, find_client, READ),
         Tool("mark_paid", "Mark an invoice as paid.", S, mark_paid, ACTION),
         Tool("draft_invoice", "Propose a new invoice (a human must confirm).", S, lambda a: {}, CONFIRM),
         Tool("broken", "Always fails.", S, boom, READ)]


@pytest.fixture(autouse=True)
def reset():
    DB["log"].clear()
    DB["clients"]["laura"]["invoices"][0]["paid"] = False


def agent(fake, provider="openai"):
    return functools.partial(providers.complete, provider, fake.keys[provider], session=fake)


@pytest.mark.parametrize("provider", ["openai", "anthropic", "google"])
def test_look_up_then_act_then_answer(provider):
    fake = FakeAI()
    fake.script = [("tool", "find_client", {"name": "Laura"}), ("tool", "mark_paid", {"invoice_id": "F-1"}), ("text", "Done: F-1 is paid.")]
    out = run_agent(agent(fake, provider), system="You help an event provider.", messages=[{"role": "user", "content": "Laura paid"}], tools=TOOLS)
    assert out.text == "Done: F-1 is paid." and DB["log"] == ["F-1"]
    assert [t[0] for t in out.trace] == [READ, ACTION]


def test_the_tool_result_reaches_the_model():
    fake = FakeAI()
    fake.script = [("tool", "find_client", {"name": "laura"}), ("text", "ok")]
    run_agent(agent(fake), system="s", messages=[{"role": "user", "content": "who is Laura?"}], tools=TOOLS)
    last_user = fake.calls[-1]["body"]["messages"][-1]["content"]
    assert "F-1" in last_user and "Result of find_client" in last_user


def test_a_confirm_tool_is_never_executed_and_ends_the_loop():
    fake = FakeAI()
    fake.script = [("tool", "draft_invoice", {"name": "Laura"}), ("text", "should not be reached")]
    out = run_agent(agent(fake), system="s", messages=[{"role": "user", "content": "invoice Laura"}], tools=TOOLS)
    assert [p.name for p in out.proposals] == ["draft_invoice"] and DB["log"] == [] and out.trace[-1][0] == CONFIRM


def test_the_same_action_twice_stops_the_loop():
    fake = FakeAI()
    fake.script = [("tool", "mark_paid", {"invoice_id": "F-1"})] * 3
    out = run_agent(agent(fake), system="s", messages=[{"role": "user", "content": "pay it"}], tools=TOOLS)
    assert DB["log"] == ["F-1"] and len([t for t in out.trace if t[0] == ACTION]) == 1


def test_a_failing_tool_is_reported_to_the_model_not_raised():
    fake = FakeAI()
    fake.script = [("tool", "broken", {}), ("text", "Sorry, the lookup failed.")]
    out = run_agent(agent(fake), system="s", messages=[{"role": "user", "content": "x"}], tools=TOOLS)
    assert out.text == "Sorry, the lookup failed." and "tool failed" in fake.calls[-1]["body"]["messages"][-1]["content"]


def test_an_unknown_tool_is_refused_and_the_model_can_recover():
    fake = FakeAI()
    fake.script = [("tool", "delete_everything", {}), ("text", "I can only look up clients.")]
    out = run_agent(agent(fake), system="s", messages=[{"role": "user", "content": "x"}], tools=TOOLS)
    assert out.text == "I can only look up clients." and DB["log"] == []


def test_read_rounds_are_capped_and_the_model_is_forced_to_answer():
    fake = FakeAI()
    fake.script = [("tool", "find_client", {"name": f"c{i}"}) for i in range(30)]
    out = run_agent(agent(fake), system="s", messages=[{"role": "user", "content": "x"}], tools=TOOLS, max_read_rounds=3, max_actions=1)
    assert len([t for t in out.trace if t[0] == READ]) == 3
    assert out.text  # the last round withdraws the tools, so the model answers in text
    assert fake.calls[-1]["body"].get("tools") is None
