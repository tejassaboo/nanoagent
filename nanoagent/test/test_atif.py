from nanoagent.core.agent import AgentResult, StopReason
from nanoagent.trajectory import ATIF_VERSION, to_atif


def test_converts_native_result_to_atif() -> None:
    result = AgentResult(
        answer="saved",
        messages=[
            {"role": "system", "content": "help"},
            {"role": "user", "content": "download"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "download_source", "arguments": '{"arxiv_id":"x"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": '{"ok":true}'},
            {"role": "assistant", "content": "saved"},
        ],
        tool_calls=[
            {
                "id": "call-1",
                "name": "download_source",
                "arguments": {"arxiv_id": "x"},
                "output": '{"ok":true}',
                "is_error": False,
            }
        ],
        steps=2,
        stop_reason=StopReason.ANSWER,
        usage={"prompt_tokens": 10, "completion_tokens": 3},
    )
    trajectory = to_atif(
        result,
        session_id="session-1",
        harness="nanoagent",
        harness_version="1",
        model="model",
    )
    assert trajectory["schema_version"] == ATIF_VERSION
    assert trajectory["steps"][2]["tool_calls"][0]["function_name"] == "download_source"
    assert trajectory["steps"][2]["observation"]["results"][0]["source_call_id"] == "call-1"
    assert trajectory["final_metrics"]["total_prompt_tokens"] == 10


def test_atif_records_the_billed_cost_and_providers_when_reported() -> None:
    """The provider's own charge and who served the run sit beside the cost priced from configured rates."""
    from nanoagent.profiler import ModelCallProfile, RunProfile, StepProfile

    call = ModelCallProfile.__new__(ModelCallProfile)
    object.__setattr__(call, "provider", "Nebius")
    step = StepProfile.__new__(StepProfile)
    object.__setattr__(step, "model_calls", (call, call))
    profile = RunProfile.__new__(RunProfile)
    object.__setattr__(profile, "steps", (step,))
    usage = {"prompt_tokens": 10, "completion_tokens": 3, "billed_cost_nanousd": 2_500_000, "upstream_cost_nanousd": 2_000_000}
    billed = AgentResult(answer="", messages=[], tool_calls=[], steps=1, stop_reason=StopReason.ANSWER, usage=usage, cost=0.004, profile=profile)
    extra = to_atif(billed, session_id="s", harness="nanoagent", harness_version="1", model="m")["final_metrics"]["extra"]
    assert extra == {"cost": 0.004, "stop_reason": "answer", "billed_cost_usd": 0.0025, "upstream_cost_usd": 0.002, "providers": ["Nebius"]}
    plain = AgentResult(answer="", messages=[], tool_calls=[], steps=1, stop_reason=StopReason.ANSWER, usage={"prompt_tokens": 1})
    assert to_atif(plain, session_id="s", harness="nanoagent", harness_version="1", model="m")["final_metrics"]["extra"] == {"cost": 0.0, "stop_reason": "answer"}
