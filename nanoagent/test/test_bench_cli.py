"""``nanoagent-bench`` end to end against a scripted chat completions server on this machine: no real model."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from nanoagent.cli import bench

SKILL = """---
name: book-flight
description: Book a traveller's flight under the travel policy.
---

# Booking a flight

Follow the travel policy in `policy.txt` beside this file.
"""
AIR = "Employees must book the lowest logical coach airfare for every flight."
HOTEL = "Hotel rooms are booked at the standard rate, and the hotel bill, meals, parking, laundry and tips are itemized on the expense report with every receipt."
USAGE = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150, "prompt_tokens_details": {"cached_tokens": 100}, "cost": 0.00012}


def chunk(delta: dict | None = None, usage: dict | None = None) -> dict:
    return {"id": "gen-1", "object": "chat.completion.chunk", "created": 0, "model": "mock", "choices": [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": None}], "usage": usage}


def tool_call(call_id: str, name: str, arguments: str) -> list[dict]:
    """A reply that calls one tool, its arguments streamed in two fragments."""
    half = len(arguments) // 2
    return [
        chunk({"role": "assistant", "reasoning": "I need the fares. "}),
        chunk({"tool_calls": [{"index": 0, "id": call_id, "type": "function", "function": {"name": name, "arguments": arguments[:half]}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": arguments[half:]}}]}),
        chunk(usage=USAGE),
    ]


ANSWER = [chunk({"role": "assistant", "content": "The cheapest coach fare.\n<answer>\n"}), chunk({"content": "Booked: A1\n</answer>"}), chunk(usage=USAGE)]


class Server(ThreadingHTTPServer):
    """Answers each chat completions request with the next scripted reply (a list of chunks, or an HTTP status)."""

    def __init__(self, replies: list) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.keys: list[str | None] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_: object) -> None:
        pass

    def do_POST(self) -> None:
        self.server.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.server.keys.append(self.headers.get("Authorization"))
        reply = self.server.replies.pop(0)
        if isinstance(reply, int):
            body = json.dumps({"error": {"message": "refused", "code": reply}}).encode()
            self.send_response(reply)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for part in reply:
            self.wfile.write(f"data: {json.dumps(part)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.close_connection = True


@pytest.fixture
def serve() -> Iterator:
    servers = []

    def start(replies: list) -> Server:
        server = Server(replies)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def install(home: Path, policy: str | None) -> Path:
    """A run's folders: ``home/skills`` with the one skill and ``home/workspace`` with the request's file."""
    skill = home / "skills/book-flight"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(SKILL, encoding="utf-8")
    if policy is not None:
        (skill / "policy.txt").write_text(policy, encoding="utf-8")
    (home / "workspace").mkdir()
    (home / "workspace/fares.csv").write_text("id,fare\nA1,210\nB2,340\n", encoding="utf-8")
    (home / "raw").mkdir()
    return home


def large_policy() -> str:
    return "\n\n".join(["Travel Policy\nApplies to every employee.", AIR, *[f"{HOTEL} Rule {n}." for n in range(150)]]) + "\n"


def run(home: Path, url: str, mode: str, *extra: str, request: str = "Which flight should I book?") -> tuple[list[dict], subprocess.CompletedProcess]:
    command = [
        sys.executable, "-m", "nanoagent.cli.bench", "--model", "mock/model", "--base-url", url, "--api-key-env", "BENCH_TEST_KEY",
        "--system-prompt", "You are a helpful assistant.", "--skills-dir", str(home / "skills"), "--handbook", mode, "--record", str(home / "raw"), *extra,
    ]  # fmt: skip
    done = subprocess.run(command, input=request, capture_output=True, text=True, cwd=home / "workspace", env={"BENCH_TEST_KEY": "secret", "PATH": "/usr/bin:/bin", "PYTHONPATH": ":".join(sys.path)}, timeout=120)
    return [json.loads(line) for line in done.stdout.splitlines() if line.startswith('{"type"')], done


def test_a_run_reports_every_call_and_tool_and_sends_the_compressed_handbook(tmp_path: Path, serve) -> None:
    server = serve([tool_call("call_1", "read", '{"path": "fares.csv"}'), ANSWER])
    home = install(tmp_path, large_policy())
    events, done = run(home, server.url, "bloom")
    assert done.returncode == 0, done.stderr
    assert {event["type"] for event in events} <= bench.EVENTS
    kinds = [event["type"] for event in events if event["type"] != "delta"]
    assert kinds == ["start", "call_start", "call_end", "tool_call", "tool_result", "call_start", "call_end", "final"]
    assert events[0] == {"type": "start", "version": bench.__version__}
    assert [(event["kind"], event["text"]) for event in events if event["type"] == "delta"] == [
        ("reasoning", "I need the fares. "), ("content", "The cheapest coach fare.\n<answer>\n"), ("content", "Booked: A1\n</answer>"),
    ]  # fmt: skip
    call_end = next(event for event in events if event["type"] == "call_end")
    assert call_end["usage"]["prompt_tokens"] == 120 and call_end["usage"]["cached_tokens"] == 100
    call, result = (next(event for event in events if event["type"] == kind) for kind in ("tool_call", "tool_result"))
    assert call == {"type": "tool_call", "id": "call_1", "name": "read", "arguments": '{"path": "fares.csv"}'}
    assert result == {"type": "tool_result", "id": "call_1", "name": "read", "output": "1\tid,fare\n2\tA1,210\n3\tB2,340", "is_error": False, "discarded": False}
    assert events[-1] == {"type": "final", "text": "The cheapest coach fare.\n<answer>\nBooked: A1\n</answer>", "stop_reason": "answer", "steps": 2}

    first, second = server.requests
    assert server.keys == ["Bearer secret"] * 2 and first["model"] == "mock/model"
    assert first["stream"] is True and first["stream_options"] == {"include_usage": True}
    assert "temperature" not in first and "max_tokens" not in first
    assert [tool["function"]["name"] for tool in first["tools"]] == ["read", "bash"]
    system, user = first["messages"]
    assert user == {"role": "user", "content": "Which flight should I book?"}
    text = system["content"]
    assert text.startswith('You are a helpful assistant.\n\nFollow the skill below.') and '<skill name="book-flight">\n# Booking a flight' in text
    assert "follows, abridged" in text and AIR in text and "Rule 7." not in text and "words omitted, beginning:" in text
    assert str(home) not in text  # nothing of the run's own folders: the prompt is the same for every request of the task
    # The tool's result goes to the model as it was reported, and the reasoning goes back with the call.
    assert second["messages"][:2] == first["messages"] and second["messages"][3] == {"role": "tool", "tool_call_id": "call_1", "content": result["output"]}
    assert second["messages"][2]["reasoning_content"] == "I need the fares. "

    record = json.loads((home / "raw/handbook.json").read_text())
    assert record["file"] == "policy.txt" and record["mode"] == "bloom" and record["sent"] == "compressed"
    assert record["words_sent"] < 0.9 * record["words_in"] and len(record["sha256"]) == 64 and record["milliseconds"] > 0 and "text" not in record
    assert not (home / "skills/book-flight/policy.txt").exists()


@pytest.mark.parametrize(
    ("mode", "policy", "header", "sent"),
    [
        ("full", large_policy(), "follows in full", "full"),
        ("bloom", f"Travel Policy\n\n{AIR}\n\n{AIR}\n", "follows in full", "all_kept"),
        ("air", large_policy(), "follows, abridged", "compressed"),
        ("none", large_policy(), "is not provided", "none"),
    ],
)
def test_each_mode_says_how_the_handbook_is_sent(tmp_path: Path, serve, mode: str, policy: str, header: str, sent: str) -> None:
    server = serve([ANSWER])
    home = install(tmp_path, policy)
    events, done = run(home, server.url, mode)
    assert done.returncode == 0 and events[-1]["type"] == "final", done.stderr
    text = server.requests[0]["messages"][0]["content"]
    assert f"The policy handbook (policy.txt) {header}" in text and "Do not look for policy.txt." in text
    assert ("<policy.txt>" in text) == (mode != "none") and (HOTEL in text) == (sent == "full")
    assert json.loads((home / "raw/handbook.json").read_text())["sent"] == sent
    assert not (home / "skills/book-flight/policy.txt").exists()


def test_a_small_handbook_is_compressed_too(tmp_path: Path, serve) -> None:
    prompts = []
    for mode in ("full", "bloom"):
        server = serve([ANSWER])
        run(install(tmp_path / mode, f"Travel Policy\n\n{AIR}\n\n{HOTEL}\n"), server.url, mode)
        prompts.append(server.requests[0]["messages"][0]["content"])
    assert HOTEL in prompts[0] and HOTEL not in prompts[1] and AIR in prompts[1]


def test_a_skill_without_a_handbook_runs_on_its_instructions(tmp_path: Path, serve) -> None:
    server = serve([ANSWER])
    home = install(tmp_path, None)
    (home / "skills/book-flight/rates.csv").write_text("a,b\n", encoding="utf-8")
    events, done = run(home, server.url, "bloom")
    assert done.returncode == 0 and events[-1]["type"] == "final", done.stderr
    text = server.requests[0]["messages"][0]["content"]
    assert "policy.txt) follows" not in text and text.endswith(f"The skill's other files are in {home / 'skills/book-flight'}.")
    assert json.loads((home / "raw/handbook.json").read_text())["file"] is None


def test_formalize_only_prints_the_definition_and_calls_no_model(tmp_path: Path) -> None:
    home = install(tmp_path, large_policy())
    done = run(home, "http://127.0.0.1:9/v1", "bloom", "--formalize-only")[1]
    assert done.returncode == 0, done.stderr
    definition = json.loads(done.stdout)
    assert definition["skill"] == "book-flight" and definition["tools"] == ["read", "bash"] and definition["max_steps"] == 30
    assert definition["handbook"]["mode"] == "bloom" and definition["handbook"]["markers"] >= 1
    assert definition["system_prompt"].count("<policy.txt>") == 1
    assert (home / "skills/book-flight/policy.txt").exists() and not (home / "raw/handbook.json").exists()
    again = json.loads(run(home, "http://127.0.0.1:9/v1", "bloom", "--formalize-only")[1].stdout)
    assert again["system_prompt"] == definition["system_prompt"] and again["handbook"]["sha256"] == definition["handbook"]["sha256"]


def test_a_refused_model_call_ends_the_run_with_an_error(tmp_path: Path, serve) -> None:
    server = serve([400])
    events, done = run(install(tmp_path, large_policy()), server.url, "full")
    assert done.returncode == 1
    assert [event["type"] for event in events] == ["start", "call_start", "call_end", "error"]
    assert events[2]["usage"] is None and "400" in events[2]["error"] and events[3]["message"] == events[2]["error"]
    assert len(server.requests) == 1  # no retry of its own


def test_calls_the_loop_throws_away_are_reported_as_discarded(tmp_path: Path, serve) -> None:
    server = serve([tool_call("call_1", "read", '{"path": '), tool_call("call_2", "bash", '{"command": "cat fares.csv | wc -l"}'), ANSWER])
    events, done = run(install(tmp_path, None), server.url, "full")
    assert done.returncode == 0, done.stderr
    results = [event for event in events if event["type"] == "tool_result"]
    assert [(event["id"], event["discarded"], event["is_error"]) for event in results] == [("call_1", True, True), ("call_2", False, False)]
    assert results[0]["output"] == bench.DISCARDED and "<returncode>0</returncode>" in results[1]["output"]
    # The thrown-away reply and its result never reach the model.
    assert [message["role"] for message in server.requests[1]["messages"]] == ["system", "user"]
    assert [message.get("tool_call_id") for message in server.requests[2]["messages"] if message["role"] == "tool"] == ["call_2"]


def test_two_skills_are_refused(tmp_path: Path) -> None:
    home = install(tmp_path, None)
    (home / "skills/other").mkdir()
    (home / "skills/other/SKILL.md").write_text(SKILL, encoding="utf-8")
    done = run(home, "http://127.0.0.1:9/v1", "full")[1]
    assert done.returncode != 0 and "must hold one skill, not 2" in done.stderr
