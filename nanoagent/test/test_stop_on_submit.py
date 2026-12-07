"""``harness.stop_on_submit``: an agent task ends at its first accepted submit (Agent.run's ``stop_after_tool``)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from nanoagent.core.agent import Agent, Reply, StopReason, ToolCall
from nanoagent.core.tool import Tool
from test_plugin import _OPENROUTER_LLM, _echo_plugin

HARNESS = """harness > nanoagent.harness.nanoagent.NanoAgentConfig:
  max_steps: 6
  cost_limit: null
  token_limit: null
  context_window: null
  hooks: []
  skills: null
  context_files: []
  events: null
"""


class Scripted:
    """A chat model that gives its replies in order and records each request's messages."""

    def __init__(self, *replies: Reply) -> None:
        self._replies = list(replies)
        self.requests: list[list[dict]] = []

    async def query(self, messages, tools, on_delta=None, **_):
        self.requests.append([dict(message) for message in messages])
        return self._replies[len(self.requests) - 1]


def call(name: str, value: str, content: str | None = None) -> Reply:
    return Reply(content=content, tool_calls=[ToolCall(id=f"{name}-{value}", name=name, arguments=json.dumps({"value": value}))])


def agent_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: Scripted, harness_lines: str = "", *, code: int = 0, overrides: list[str] | None = None
) -> Path:
    """Run the echo plugin's task as an agent task through ``nanoagent plugin agent`` with ``model`` and the
    extra ``harness_lines`` (``overrides`` are ``key=value`` arguments after ``--``); returns the run folder. The task's input is "hello", and its verifier accepts only
    that value as the output; ``code`` is the exit code the run must end with (1 for an invalid verdict)."""
    from nanoagent.cli import plugin as cli
    from nanoagent.runtime.model import Model

    monkeypatch.setattr(Model, "from_config", classmethod(lambda _cls, _cfg: model))
    root = tmp_path / "plugin"
    if not (root / "nanoagent.yaml").exists():
        _echo_plugin(tmp_path)
        manifest = root / "nanoagent.yaml"
        manifest.write_text(manifest.read_text().replace("runner: tool", "runner: agent"))
        verifier = root / "verifier" / "__init__.py"
        verifier.write_text(verifier.read_text().replace("'valid': True, 'score': 1.0", "'valid': output.value == arguments.value, 'score': 1.0"))
    (tmp_path / "arguments.json").write_text('{"_": "contract.EchoInput", "value": "hello"}', encoding="utf-8")
    home = tmp_path / f"run-{len(list(tmp_path.glob('run-*')))}"
    config = tmp_path / f"{home.name}.yaml"
    config.write_text(
        f"_ > nanoagent.cli.plugin.PluginOpenRouterAgentConfig:\nplugin: {root}\ntask: echo\narguments: {tmp_path / 'arguments.json'}\n"
        f"inputs: []\ntimeout: 60.0\n{_OPENROUTER_LLM}{HARNESS}{harness_lines}",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["nanoagent", "plugin", "agent"])
    with pytest.raises(SystemExit) as exit_:
        cli.main(["agent", f"config={config}", f"home={home}", *(["--", *overrides] if overrides else [])])
    assert exit_.value.code == code, (home / "run.log").read_text()
    return home


class Picky(Tool):
    """Accepts any value but "bad"."""

    NAME = "done"
    PARAMETERS = {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]}

    def run(self, value: str) -> str:
        if value == "bad":
            raise ValueError("not that one")
        return "ok"


async def test_the_run_stops_after_the_named_tool_succeeds() -> None:
    model = Scripted(call("done", "good", "My last words."), Reply(content="never asked"))
    result = await Agent(model, [Picky()], system_prompt="s").run("go", stop_after_tool="done")
    assert (result.stop_reason, result.steps, len(model.requests)) == (StopReason.SUBMITTED, 1, 1)
    assert result.answer == "My last words."
    assert [row["output"] for row in result.tool_calls] == ["ok"]
    assert [message["role"] for message in result.messages] == ["system", "user", "assistant", "tool"]


async def test_without_the_argument_the_model_is_asked_again() -> None:
    model = Scripted(call("done", "good"), Reply(content="All done."))
    result = await Agent(model, [Picky()], system_prompt="s").run("go")
    assert (result.stop_reason, result.steps, len(model.requests)) == (StopReason.ANSWER, 2, 2)


async def test_a_failed_call_does_not_stop_the_run() -> None:
    model = Scripted(call("done", "bad"), call("done", "good"), Reply(content="never asked"))
    result = await Agent(model, [Picky()], system_prompt="s").run("go", stop_after_tool="done")
    assert (result.stop_reason, result.steps) == (StopReason.SUBMITTED, 2)
    assert [row["is_error"] for row in result.tool_calls] == [True, False]


async def test_every_call_of_the_stopping_step_is_kept() -> None:
    both = Reply(content=None, tool_calls=[ToolCall(id="a", name="done", arguments='{"value": "bad"}'), ToolCall(id="b", name="done", arguments='{"value": "good"}')])
    result = await Agent(Scripted(both), [Picky()], system_prompt="s").run("go", stop_after_tool="done")
    assert result.stop_reason is StopReason.SUBMITTED
    assert [(row["id"], row["is_error"]) for row in result.tool_calls] == [("a", True), ("b", False)]
    assert [message.get("tool_call_id") for message in result.messages if message["role"] == "tool"] == ["a", "b"]


def test_a_plugin_agent_task_ends_at_its_submit_only_when_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stock = Scripted(call("submit", "hello"), Reply(content="Submitted."))
    home = agent_run(tmp_path, monkeypatch, stock)
    assert len(stock.requests) == 2
    assert json.loads((home / "messages.json").read_text())["final_metrics"]["extra"]["stop_reason"] == "answer"

    stopping = Scripted(call("submit", "hello"), Reply(content="never asked"))
    home = agent_run(tmp_path, monkeypatch, stopping, "  stop_on_submit: true\n")
    assert len(stopping.requests) == 1
    assert stopping.requests[0] == stock.requests[0]
    assert json.loads((home / "messages.json").read_text())["final_metrics"]["extra"]["stop_reason"] == "submitted"
    assert json.loads((home / "verdict.json").read_text())["valid"] is True


def test_a_rejected_submit_is_fed_back_and_the_task_goes_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rejected = Reply(content=None, tool_calls=[ToolCall(id="s0", name="submit", arguments='{"wrong": 1}')])
    model = Scripted(rejected, call("submit", "hello"), Reply(content="never asked"))
    home = agent_run(tmp_path, monkeypatch, model, "  stop_on_submit: true\n")
    assert len(model.requests) == 2
    assert model.requests[1][-1]["content"] == (
        "Error: ValueError: the submit arguments do not match the schema (2 problems). Fix all of them in one call:\n"
        "- value: missing required field\n"
        '- wrong: unknown field. Fields here: "value"'
    )
    assert json.loads((home / "result.json").read_text())["output"] == {"value": "hello"}
