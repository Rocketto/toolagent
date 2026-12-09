import pytest

from tests.fake_providers import FakeAI
from toolagent import providers
from toolagent.errors import AIAuthError, AIModelError, AIQuotaError, AIUnavailableError

TOOLS = [{"type": "function", "function": {
    "name": "set_lines", "description": "Replace the lines of a quote.",
    "parameters": {"type": "object", "properties": {
        "note": {"type": ["string", "null"], "description": "optional note"},
        "lines": {"type": "array", "items": {"type": "object", "properties": {"price": {"type": "number"}}}}},
        "required": ["lines"]}}}]


@pytest.fixture()
def fake():
    return FakeAI()


@pytest.mark.parametrize("provider", ["openai", "anthropic", "google"])
def test_text_completion_is_the_same_on_every_provider(fake, provider):
    fake.reply_text = "Hi!"
    out = providers.complete(provider, fake.keys[provider], system="Be brief.", messages=[{"role": "user", "content": "Hello"}], session=fake)
    assert out.text == "Hi!" and out.tool_call is None


@pytest.mark.parametrize("provider", ["openai", "anthropic", "google"])
def test_one_tool_description_is_accepted_by_every_api(fake, provider):
    """List-typed JSON Schema types (["string","null"]) are rewritten for Gemini; Claude gets `input_schema`."""
    fake.script = [("tool", "set_lines", {"lines": [{"price": 450}]})]
    out = providers.complete(provider, fake.keys[provider], messages=[{"role": "user", "content": "set it"}], tools=TOOLS, session=fake)
    assert out.tool_call.name == "set_lines" and out.tool_call.arguments["lines"][0]["price"] == 450


def test_history_is_reshaped_for_claude_and_gemini(fake):
    history = [{"role": "assistant", "content": "How can I help?"}, {"role": "user", "content": "a"}, {"role": "user", "content": "b"},
               {"role": "assistant", "content": "c"}, {"role": "user", "content": "d"}]
    for provider in ("anthropic", "google"):
        assert providers.complete(provider, fake.keys[provider], messages=history, session=fake).text
    sent = [c for c in fake.calls if c["provider"] == "anthropic"][0]["body"]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"] and "a\n\nb" in sent[0]["content"]


def test_models_that_reject_a_temperature_are_retried_without_it(fake):
    fake.no_temperature_models = {"fixed-temp-model"}
    for provider in ("openai", "anthropic"):
        assert providers.complete(provider, fake.keys[provider], "fixed-temp-model", messages=[{"role": "user", "content": "x"}], temperature=0, session=fake).text
    assert "temperature" not in [c for c in fake.calls if c["provider"] == "openai"][-1]["body"]


def test_transient_errors_are_retried_but_quota_is_not(fake):
    sleeps = []
    fake.queue_error("openai", 429, {"error": {"message": "Rate limit reached"}}, times=2)
    assert providers.complete("openai", fake.keys["openai"], messages=[{"role": "user", "content": "x"}], session=fake, sleep=sleeps.append).text
    assert len(sleeps) == 2
    fake.calls.clear()
    fake.queue_error("openai", 429, {"error": {"message": "You exceeded your current quota", "code": "insufficient_quota"}}, times=5)
    with pytest.raises(AIQuotaError):
        providers.complete("openai", fake.keys["openai"], messages=[{"role": "user", "content": "x"}], session=fake, sleep=sleeps.append)
    assert len(fake.calls) == 1  # no retry on quota
    fake.errors.clear()
    fake.queue_error("anthropic", 529, {"error": {"type": "overloaded_error", "message": "Overloaded"}}, times=1)
    assert providers.complete("anthropic", fake.keys["anthropic"], messages=[{"role": "user", "content": "x"}], session=fake, sleep=sleeps.append).text
    fake.down = True
    with pytest.raises(AIUnavailableError):
        providers.complete("google", fake.keys["google"], messages=[{"role": "user", "content": "x"}], session=fake, sleep=sleeps.append)


@pytest.mark.parametrize("provider", ["openai", "anthropic", "google"])
def test_a_bad_key_is_reported_the_same_way(fake, provider):
    with pytest.raises(AIAuthError):
        providers.complete(provider, "wrong-key", messages=[{"role": "user", "content": "x"}], session=fake)


def test_unknown_model_error_is_explained(fake):
    fake.queue_error("openai", 404, {"error": {"message": "The model `nope` does not exist", "code": "model_not_found"}})
    with pytest.raises(AIModelError):
        providers.complete("openai", fake.keys["openai"], "nope", messages=[{"role": "user", "content": "x"}], session=fake, sleep=lambda s: None)
