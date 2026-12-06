"""What an OpenRouter run can pin and what it records of its bill: ``llm.extra_body``, the billed cost in a
call's usage, and the provider that served each model call."""

from __future__ import annotations

from types import SimpleNamespace

from nanoagent.core.agent import Agent, Reply
from nanoagent.inference.backends.sglang import ChatBackend
from nanoagent.inference.config import LeanInferConfig
from nanoagent.llm.openrouter import OpenRouterConfig
from nanoagent.profiler import normalize_usage
from nanoagent.runtime.config import parse_kv_list

PIN = 'provider={"order": ["nebius/fp8"], "allow_fallbacks": false}'
USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}


def openrouter(**fields) -> OpenRouterConfig:
    base = dict(model="m", max_tokens=None, temperature=0.0, max_attempts=1, read_timeout=60.0, input_price=0.0, output_price=0.0)
    return OpenRouterConfig(**{**base, **fields})


def test_extra_body_reaches_the_request_and_is_empty_by_default() -> None:
    assert openrouter().runtime().extra_body == []
    model = openrouter(extra_body=[PIN]).runtime()
    assert model.extra_body == [PIN]
    assert parse_kv_list(model.extra_body) == {"provider": {"order": ["nebius/fp8"], "allow_fallbacks": False}}


def test_usage_keeps_the_billed_cost_in_whole_nano_dollars() -> None:
    raw = {**USAGE, "cost": 0.000123456, "cost_details": {"upstream_inference_cost": 0.0001}}
    assert normalize_usage(raw) == {**USAGE, "billed_cost_nanousd": 123456, "upstream_cost_nanousd": 100000}
    assert normalize_usage({**USAGE, "cost": 0}) == {**USAGE, "billed_cost_nanousd": 0}


def test_usage_without_a_bill_is_unchanged() -> None:
    assert normalize_usage(USAGE) == USAGE
    assert normalize_usage({**USAGE, "cost": None, "cost_details": None}) == USAGE
    assert normalize_usage({**USAGE, "cost": "free", "cost_details": {"upstream_inference_cost": True}}) == USAGE
    assert normalize_usage({**USAGE, "cost": float("nan"), "cost_details": {"upstream_inference_cost": float("inf")}}) == USAGE


class Completions:
    """A chat-completions client whose response (or stream of chunks) names ``provider``."""

    def __init__(self, provider: str | None) -> None:
        self.provider = provider

    def _named(self, **fields) -> SimpleNamespace:
        return SimpleNamespace(**fields, **({} if self.provider is None else {"provider": self.provider}))

    async def create(self, **request):
        usage = SimpleNamespace(**USAGE, cost=0.002)
        if not request.get("stream"):
            message = SimpleNamespace(content="hi", tool_calls=None)
            return self._named(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=usage)

        async def chunks():
            delta = SimpleNamespace(content="hi", tool_calls=None)
            yield self._named(choices=[SimpleNamespace(delta=delta, finish_reason="stop")], usage=None)
            yield SimpleNamespace(choices=[], usage=usage)

        return chunks()


def backend(provider: str | None) -> ChatBackend:
    made = ChatBackend.from_config(LeanInferConfig(provider="openrouter", model="m", base_url="http://localhost/v1", api_key="k"))
    made._client = SimpleNamespace(chat=SimpleNamespace(completions=Completions(provider)))
    return made


async def test_a_response_and_a_stream_carry_the_provider_that_served_them() -> None:
    plain = await backend("Nebius").generate([{"role": "user", "content": "hi"}])
    streamed = await backend("Nebius").generate([{"role": "user", "content": "hi"}], on_delta=lambda _kind, _text: None)
    assert (plain.provider, streamed.provider) == ("Nebius", "Nebius")
    assert plain.usage["billed_cost_nanousd"] == streamed.usage["billed_cost_nanousd"] == 2_000_000
    assert (await backend(None).generate([{"role": "user", "content": "hi"}])).provider is None


class Says:
    def __init__(self, provider: str | None) -> None:
        self.provider = provider

    async def query(self, messages, tools, on_delta=None, **_):
        return Reply(content="done", usage={**USAGE, "billed_cost_nanousd": 5}, provider=self.provider)


async def test_a_model_call_records_its_provider_only_when_one_is_named() -> None:
    named = (await Agent(Says("Nebius"), [], system_prompt="s").run("go")).profile.to_dict()
    unnamed = (await Agent(Says(None), [], system_prompt="s").run("go")).profile.to_dict()
    assert named["steps"][0]["model_calls"][0]["provider"] == "Nebius"
    assert "provider" not in unnamed["steps"][0]["model_calls"][0]
    assert named["usage"]["billed_cost_nanousd"] == 5
