"""``nanoagent-bench``: the agent as a headless harness for a coding benchmark that installs one skill per run.

    echo "<request>" | nanoagent-bench --model <id> --base-url <API root> --api-key-env <variable> \\
        --system-prompt <text> --skills-dir <folder> --handbook bloom --record <folder>

It reads the request on stdin, runs one agent loop with the tools ``read`` and ``bash`` in the working directory,
streams every model call, and prints one JSON event per line, every kind listed in :data:`EVENTS`, ending with
``final`` or ``error``.

Before the first model call it turns the installed skill into the run's task definition (:func:`formalize`), in
code, with no model call: the skill's instructions and, when the skill carries a ``policy.txt``, that handbook as
``--handbook`` sends it (:mod:`nanoagent.handbook.compress`) go into the system prompt, so the agent never has to
find or page through the file. ``--formalize-only`` prints that definition and stops.

It takes flags, as ``mgen`` does and for a like reason: the benchmark's runner starts every harness's CLI the
same way, with the model, its endpoint and the system prompt as arguments.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from nanoagent import __version__
from nanoagent.handbook.compress import Compressed, MODES, compress

#: Every kind of event this command prints: the list a benchmark's runner relays.
EVENTS = {"start", "call_start", "delta", "call_end", "tool_call", "tool_result", "error", "final"}
TOOLS = ("read", "bash")
HANDBOOK_FILE = "policy.txt"
HANDBOOK_HEADERS = {
    "whole": "The policy handbook (policy.txt) follows in full. Do not look for policy.txt.",
    "compressed": 'The policy handbook (policy.txt) follows, abridged: each passage left out is marked "[... N words omitted, beginning: ... ...]". Do not look for policy.txt.',
    "none": "The policy handbook (policy.txt) is not provided. Do not look for policy.txt.",
}
#: The output reported for a tool call whose result the loop threw away (:meth:`Reporter.close_discarded`).
DISCARDED = "(not sent to the model: every tool call of the reply had malformed arguments, and the model was asked again)"


def emit(event: str, **fields: Any) -> None:
    assert event in EVENTS
    print(json.dumps({"type": event, **fields}), flush=True)


@dataclass(frozen=True)
class TaskDefinition:
    """What a run is given beside the request: made by :func:`formalize` from the installed skill."""

    skill: str
    description: str
    tools: tuple[str, ...]
    # How the skill's handbook is sent, or None for a skill without one.
    handbook: Compressed | None
    system_prompt: str

    def handbook_record(self, milliseconds: float) -> dict[str, Any]:
        """The handbook's account for the run's records: its mode, sizes and hash, without its text."""
        if self.handbook is None:
            return {"file": None, "milliseconds": milliseconds}
        return {"file": HANDBOOK_FILE, **{name: value for name, value in asdict(self.handbook).items() if name != "text"}, "sha256": self.handbook.sha256, "milliseconds": milliseconds}


def formalize(skills_dir: Path, system_prompt: str, mode: str) -> tuple[TaskDefinition, Path | None]:
    """The task definition of the one skill in ``skills_dir``, and the path of its handbook file, if it has one.

    The system prompt is the benchmark's, then the skill's instructions, then the handbook as mode ``mode`` sends
    it. Nothing in it changes from one request of the task to the next, so a provider can cache it whole.
    """
    from nanoagent.tools.skill import SKILL_FILE, discover

    folders = [path.parent for path in sorted(skills_dir.glob(f"*/{SKILL_FILE}"))]
    if len(folders) != 1:
        raise SystemExit(f"nanoagent-bench: {skills_dir} must hold one skill, not {len(folders)}")
    ((name, (description, instructions)),) = discover(skills_dir).items()
    folder = folders[0]
    parts = [
        system_prompt,
        "Follow the skill below. The files the request mentions are in the working directory, where the tools `read` and `bash` work.",
        f'<skill name="{name}">\n{instructions.strip()}\n</skill>',
    ]
    if any(path.name not in (SKILL_FILE, HANDBOOK_FILE) for path in folder.iterdir()):
        parts.append(f"The skill's other files are in {folder}.")
    file = folder / HANDBOOK_FILE
    handbook = compress(file.read_text(encoding="utf-8"), mode) if file.is_file() else None
    if handbook is not None:
        parts.append(HANDBOOK_HEADERS[handbook.sent if handbook.sent in ("compressed", "none") else "whole"])
        if handbook.text:
            parts.append(f"<policy.txt>\n{handbook.text.strip()}\n</policy.txt>")
    return TaskDefinition(name, description, TOOLS, handbook, "\n\n".join(parts)), file if handbook is not None else None


class Reporter:
    """Prints the run's events: wraps the model to report each call, and takes the loop's tool and step callbacks."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self._arguments: dict[str, str] = {}  # each requested call's arguments, as the model wrote them
        self._running: dict[str, str] = {}  # started calls with no result yet: id -> name
        self._reported = 0  # how many of the run's tool results are printed

    async def query(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, on_delta: Any = None) -> Any:
        self.close_discarded()
        emit("call_start")
        try:
            reply = await self._model.query(messages, tools, on_delta=on_delta)
        except Exception as error:
            emit("call_end", usage=None, error=f"{type(error).__name__}: {error}")
            raise
        emit("call_end", usage=reply.usage)
        self._arguments.update({call.id: call.arguments for call in reply.tool_calls})
        return reply

    def close_discarded(self) -> None:
        """Calls still running when the model is asked again were thrown away by the loop: when every call of a
        reply has malformed arguments, it drops the reply and its results and asks again (``Agent.run``)."""
        for call, name in self._running.items():
            emit("tool_result", id=call, name=name, output=DISCARDED, is_error=True, discarded=True)
        self._running.clear()

    def on_delta(self, kind: str, text: str) -> None:
        emit("delta", kind=kind, text=text)

    def on_tool(self, event: dict[str, Any]) -> None:
        if event["type"] == "tool_start":
            self._running[event["id"]] = event["name"]
            emit("tool_call", id=event["id"], name=event["name"], arguments=self._arguments[event["id"]])

    def on_step(self, result: Any) -> None:
        for row in result.tool_calls[self._reported :]:
            del self._running[row["id"]]
            emit("tool_result", id=row["id"], name=row["name"], output=str(row["output"]), is_error=row["is_error"], discarded=False)
        self._reported = len(result.tool_calls)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nanoagent-bench", description="Run the agent once on the request on stdin, printing JSON-line events.")
    p.add_argument("--model", required=True, help="the model's id at the endpoint")
    p.add_argument("--base-url", required=True, help="the root of an OpenAI-compatible chat completions API")
    p.add_argument("--api-key-env", required=True, help="the NAME of the variable holding the API key")
    p.add_argument("--system-prompt", required=True, help="the system prompt the skill's instructions and handbook are added to")
    p.add_argument("--skills-dir", required=True, type=Path, help="the folder holding the run's one skill, <name>/SKILL.md")
    p.add_argument("--handbook", required=True, choices=MODES, help="how the skill's policy.txt is sent: whole, compressed, or not at all")
    p.add_argument("--context-window", type=int, help="the model's context window in tokens; the run stops when a prompt fills it")
    p.add_argument("--max-steps", type=int, default=30, help="the most model turns (default: %(default)s)")
    p.add_argument("--record", type=Path, help="a folder to write handbook.json into: how the handbook was sent")
    p.add_argument("--formalize-only", action="store_true", help="print the task definition as JSON and stop; no model is called and nothing is removed")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    started = time.perf_counter()
    task, handbook_file = formalize(args.skills_dir, args.system_prompt, args.handbook)
    record = task.handbook_record(round((time.perf_counter() - started) * 1000, 3))
    if args.formalize_only:
        print(json.dumps({"skill": task.skill, "description": task.description, "tools": task.tools, "max_steps": args.max_steps, "handbook": record, "system_prompt": task.system_prompt}, indent=2))
        return 0
    if args.record is not None:
        (args.record / "handbook.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    # The handbook is in the prompt as this run sends it, so the file goes: an agent that looks for policy.txt all
    # the same must not find the whole text. ``--skills-dir`` is the run's own copy of the skill.
    if handbook_file is not None:
        handbook_file.unlink()

    from nanoagent.core.agent import Agent
    from nanoagent.inference import LeanInferConfig
    from nanoagent.inference.backends import build_backend
    from nanoagent.runtime.model import Model
    from nanoagent.tools.bash import Bash
    from nanoagent.tools.file import Read

    # No retries and no temperature or output limit of its own: the benchmark's proxy resends a request that got
    # no response, fails the run on any other failure, and sets the limits every harness's calls share.
    backend = build_backend(LeanInferConfig(provider="openrouter", model=args.model, base_url=args.base_url, api_key=os.environ[args.api_key_env], temperature=None, max_retries=0))
    reporter = Reporter(Model(backend))
    agent = Agent(reporter, [Read(), Bash()], system_prompt=task.system_prompt, max_steps=args.max_steps, context_window=args.context_window)
    request = sys.stdin.read()
    emit("start", version=__version__)
    try:
        result = asyncio.run(agent.run(request, on_delta=reporter.on_delta, on_tool=reporter.on_tool, on_step=reporter.on_step))
    except Exception as error:
        emit("error", message=f"{type(error).__name__}: {error}")
        return 1
    emit("final", text=result.answer, stop_reason=str(result.stop_reason), steps=result.steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
