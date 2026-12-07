"""``harness.policy`` (nanoagent.plugin.policy): the citation line, the section each policy adds to a plugin
agent's system prompt, what a run records and what a verified run teaches the hot set."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nanoagent.core.agent import Reply
from nanoagent.plugin import hotset, load_manifest
from nanoagent.plugin.handbook import DEFAULT_FILE, Handbook
from nanoagent.plugin.hotset import HotParams
from nanoagent.plugin.policy import CITE_INSTRUCTION, TITLE, cited_ranges, parse_citation
from nanoagent.plugin.tasks import task_prompt
from test_handbook import handbook_text
from test_stop_on_submit import Scripted, agent_run, call

TEXT = handbook_text(sections=12)
BOOK = Handbook.parse(TEXT)
A, B, C = BOOK.chunks[3], BOOK.chunks[10], BOOK.chunks[20]


@pytest.mark.parametrize(
    ("text", "ranges"),
    [
        ("CITED: 121-135, 410-412", [(121, 135), (410, 412)]),
        ("CITED lines: 726-732 (Emergency Home Visits).", [(726, 732)]),
        ("Let me write CITED: 589-604.", [(589, 604)]),
        ("CITED lines: 472-496 (Air Transportation), specifically 477-481.\nLet me write CITED: 472-496.", [(472, 496)]),
        ("The return home visits section is lines 687-718. Also lines 212-216 and 286-291. I'll cite 687-718.", [(687, 718)]),
        ("Let me cite 480-481 (upgrade when no economy seat) and 108-111 (conservation of funds). Let me write it.", [(480, 481), (108, 111)]),
        ("Let me cite 472-504 (Air Transportation) and 108-111 (Conservation of Funds).\nBook offer 12.", [(472, 504), (108, 111)]),
        ('Let me reconsider the format. "CITED: 120-135, 410-412". I\'ll cite the return home visits section: 687-718.', []),
        ('The format is "CITED: 120-135, 410-412". I\'ll cite 687-718.', [(687, 718)]),
        ("CITED: 120-135, 410-412", []),
        ("The answer must cite 3-5 quotes from the handbook.", []),
        ("I should cite 2-3 sources and 4-6 passages.", []),
        ("I'll cite 687-718 (return home visits) and 212-216.", [(687, 718), (212, 216)]),
        ("I'll cite lines 3-5 for the fare cap.", [(3, 5)]),
        ("I'll cite L10-L12.", [(10, 12)]),
        ("CITED: L10-L12, L14, 20–22, 30—31, lines 40 to 42", [(10, 12), (14, 14), (20, 22), (30, 31), (40, 42)]),
        ("Let me write CITED: 589–604.", [(589, 604)]),
        ("CITED: 120-135", [(120, 135)]),
        ("I'll cite 100-110. No wait, that's the wrong section. I'll cite 200-210.", [(200, 210)]),
        ("Let me write CITED: 100-110. Hmm, no. Let me write CITED: 200-210.", [(200, 210)]),
        ("I'll cite 3 reasons why this is in policy.", []),
        ("I'll cite 450 USD as the fare cap. Let me cite 2 options: flight 219 at 9:30.", []),
        ("I will cite lines 12 and 14.", [(12, 12), (14, 14)]),
        ("Draft:\nCITED: 100-110\nI could also cite 200-210 instead.", [(100, 110)]),
        ("CITED:\n\n589-604", []),
        ("Let me write the CITED line. The cited lines should be the ones the decision rests on.", []),
        ("I will cite the fare rule. Flight 219 leaves at 9.", []),
        ("I book the cheaper fare.\nCITED: 7\nSubmitting now.", [(7, 7)]),
        ("**CITED:** lines 12 to 14; line 30 and 41–43.", [(12, 14), (30, 30), (41, 43)]),
        ("cited: [9-3], `15`", [(3, 9), (15, 15)]),
        ("CITED: 5-9\nOn reflection:\nCITED: 20-22", [(20, 22)]),
        ("CITED: section 3.1.2, 44, the lodging table, 12-x, -5, 50-", [(44, 44)]),
        ("CITED: 12-14 (lodging caps), 30 — the fare rule", [(12, 14), (30, 30)]),
        ("**CITED**: 12-14", [(12, 14)]),
        ("> - CITED: 8.", [(8, 8)]),
        ("I have not cited: 3, 4 anywhere.\nRules uncited: 7. UNCITED: 9", []),
        ("CITED: 2026-12-07, 15:30, 1.5", []),
        ("CITED: none", []),
        ("CITED:", []),
        ("The decision rests on lines 120-135.", []),
        ("", []),
    ],
)
def test_the_citation_line_is_parsed_and_junk_is_dropped(text: str, ranges: list[tuple[int, int]]) -> None:
    assert parse_citation(text) == ranges


def test_the_citation_is_the_last_assistant_message_that_has_one() -> None:
    messages = [
        {"role": "system", "content": "CITED: 1-2"},
        {"role": "assistant", "content": "CITED: 3-4", "tool_calls": []},
        {"role": "tool", "content": "CITED: 5-6"},
        {"role": "assistant", "content": None},
        {"role": "assistant", "content": "Submitted. CITED: nothing new"},
    ]
    assert cited_ranges(messages) == [(3, 4)]
    assert cited_ranges(messages[:1] + messages[2:]) == [] == cited_ranges([])


def test_a_citation_left_in_the_reasoning_beside_a_submit_call_is_read() -> None:
    silent = {"role": "assistant", "content": None, "reasoning_content": "Book it.\n\nCITED: 472-504, 835-842\n\nLet me finalize.", "tool_calls": [{}]}
    assert cited_ranges([{"role": "assistant", "content": "CITED: 1"}, silent]) == [(472, 504), (835, 842)]
    spoken = silent | {"content": "CITED: 9"}
    assert cited_ranges([spoken]) == [(9, 9)]  # the message's own text comes first
    assert cited_ranges([{"role": "assistant", "content": "", "reasoning_content": "no citation here"}]) == []


def said(content: str | None = None, reasoning: str | None = None, submit: str | None = None) -> dict:
    """An assistant message; ``submit`` is the id of the submit call it carries."""
    message: dict = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if submit is not None:
        message["tool_calls"] = [{"id": submit, "type": "function", "function": {"name": "submit", "arguments": "{}"}}]
    return message


def result(call_id: str, **saved) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": "ok"} | saved


def test_the_citation_is_read_from_the_message_that_carries_the_accepted_submit_call() -> None:
    later = said("Submitted.", reasoning="Let me write CITED: 5-6.")
    assert cited_ranges([said("CITED: 1-2", submit="s1"), result("s1"), later]) == [(1, 2)]  # a later remark never replaces it
    assert cited_ranges([said("CITED: 1-2", submit="s1"), result("s1"), said("CITED: 5-6")]) == [(1, 2)]
    assert cited_ranges([said(None, submit="s1"), result("s1"), later]) == []  # nor stands in for a missing one
    earlier = said("CITED: 30-31", reasoning="CITED: 32")
    assert cited_ranges([earlier, said(None, submit="s1"), result("s1")]) == []  # an earlier message is not the answer's
    # Within the message: a line that starts with the label, in the text then in the reasoning; then the sentence forms.
    assert cited_ranges([said("I'll cite 9-10.", reasoning="Plan.\nCITED: 3-4", submit="s1")]) == [(3, 4)]
    assert cited_ranges([said("CITED: 7", reasoning="CITED: 3-4", submit="s1")]) == [(7, 7)]
    assert cited_ranges([said("I'll cite 9-10.", reasoning="Let me write CITED: 3-4.", submit="s1")]) == [(9, 10)]
    assert cited_ranges([said(None, reasoning="Let me write CITED: 3-4.", submit="s1")]) == [(3, 4)]


def test_a_refused_submit_call_is_not_the_answer() -> None:
    twice = [said("CITED: 1-2", submit="s1"), result("s1"), said("CITED: 7-8", submit="s2"), result("s2")]
    assert cited_ranges(twice) == [(7, 8)] == cited_ranges(twice, [{"id": "s1", "name": "submit", "is_error": True}, {"id": "s2", "name": "submit", "is_error": False}])
    assert cited_ranges(twice, [{"id": "s1", "name": "submit", "is_error": False}, {"id": "s2", "name": "submit", "is_error": True}]) == [(1, 2)]
    saved = [twice[0], result("s1"), twice[2], result("s2", is_error=True)]  # a saved transcript marks the tool message
    assert cited_ranges(saved) == [(1, 2)]
    # No accepted call at all: the last message up to the last submit call that cites, and nothing after it.
    refused = [{"id": "s1", "is_error": True}, {"id": "s2", "is_error": True}]
    assert cited_ranges([*twice, said("CITED: 50")], refused) == [(7, 8)]
    assert cited_ranges([twice[0], result("s1"), said(None, submit="s2"), result("s2"), said("CITED: 50")], refused) == [(1, 2)]


def plugin(tmp_path: Path, text: str = TEXT) -> None:
    """Give the plugin ``agent_run`` makes in ``tmp_path`` a handbook."""
    path = tmp_path / "plugin" / DEFAULT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def stock_prompt(tmp_path: Path) -> list[dict]:
    manifest = load_manifest(tmp_path / "plugin")
    system, user = task_prompt(manifest, manifest.task("echo"), {"value": "hello"})
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def submitting(cite: str | None = None, value: str = "hello") -> Scripted:
    return Scripted(call("submit", value, cite), Reply(content="Submitted."))


def record_of(home: Path) -> dict:
    return json.loads((home / "messages.json").read_text())["final_metrics"]["extra"]["policy"]


def hot(tmp_path: Path, policy: str = "hot", **fields) -> str:
    lines = {"policy": policy, "hot_state": tmp_path / "state", "hot_min_decisions": 2} | fields
    return "".join(f"  {key}: {value}\n" for key, value in lines.items())


@pytest.mark.parametrize("lines", ["", '  policy: "off"\n', "  policy: off\n"], ids=["unset", "quoted", "bare"])
def test_with_the_policy_off_the_run_is_the_stock_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lines: str) -> None:
    model = submitting()
    home = agent_run(tmp_path, monkeypatch, model, lines)  # the plugin has no handbook, and none is looked for
    assert model.requests[0] == stock_prompt(tmp_path)
    assert json.loads((home / "messages.json").read_text())["final_metrics"]["extra"] == {"cost": 0.0, "stop_reason": "answer"}
    assert "\npolicy: " not in (home / "run.log").read_text()


def test_full_adds_the_whole_handbook_as_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = submitting()
    plugin(tmp_path)
    home = agent_run(tmp_path, monkeypatch, model, "  policy: full\n")
    [system, user] = stock_prompt(tmp_path)
    assert model.requests[0] == [{"role": "system", "content": f"{system['content']}\n\n## {TITLE}\n\n{TEXT.strip()}"}, user]
    expected = {
        "policy": "full", "handbook_file": DEFAULT_FILE, "handbook_sha256": BOOK.sha256, "handbook_words": BOOK.words,
        "handbook_chunks": len(BOOK.chunks), "mode": "full", "chunks_sent": None, "words_sent": BOOK.words,
    }  # fmt: skip
    assert record_of(home) == expected
    assert f"policy: {json.dumps(expected, sort_keys=True)}" in (home / "run.log").read_text()


def test_the_handbook_file_can_be_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent_run(tmp_path, monkeypatch, submitting())  # makes the plugin
    (tmp_path / "plugin" / "src" / "rules.txt").write_text("Fly economy.\n", encoding="utf-8")
    home = agent_run(tmp_path, monkeypatch, submitting(), "  policy: full\n  policy_file: src/rules.txt\n")
    assert record_of(home)["handbook_file"] == "src/rules.txt" and record_of(home)["handbook_words"] == 2


def test_a_hot_run_warms_up_on_the_numbered_handbook_and_a_valid_run_teaches_what_it_cited(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin(tmp_path)
    model = submitting(f"The fare rule applies.\nCITED: {A.first}-{A.last}, {B.first}")
    home = agent_run(tmp_path, monkeypatch, model, hot(tmp_path))
    section = model.requests[0][0]["content"].removeprefix(stock_prompt(tmp_path)[0]["content"])
    assert section == f"\n\n## {TITLE}\n\n{CITE_INSTRUCTION}\n\n{BOOK.show(numbered=True)}"
    assert f"\n{A.first}| {BOOK.lines[A.first - 1]}\n" in section
    record = record_of(home)
    assert (record["mode"], record["chunks_sent"], record["words_sent"], record["decisions"], record["hot_chunks"]) == ("warmup", None, BOOK.words, 0, [])
    assert record["params"] == {"hot_min_count": 2, "hot_bloom_p": 0.01, "hot_min_decisions": 2, "hot_twin": "sketch", "hot_seed": 0, "hot_explore": 0.1}
    assert record["explored"] is False
    assert record["structures"]["counter"]["width"] == 272 and record["structures"]["members"]["capacity"] == len(BOOK.chunks)
    assert record["labels"] == "cited" and record["state"] == str(hotset.state_path(tmp_path / "state", BOOK))
    assert record["learned"] == {"taught": True, "cited": [[A.first, A.last], [B.first, B.first]], "chunks": [3, 10], "admitted": [], "decisions": 1}
    assert "policy learned: " in (home / "run.log").read_text()
    assert hotset.load(tmp_path / "state", BOOK, HotParams(min_decisions=2)).decisions == 1


def test_after_enough_verified_runs_only_the_hot_chunks_are_sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin(tmp_path)
    agent_run(tmp_path, monkeypatch, submitting(f"CITED: {A.first}, {B.first}"), hot(tmp_path))
    second = agent_run(tmp_path, monkeypatch, submitting(f"CITED: {A.last}, {C.first}"), hot(tmp_path))
    assert record_of(second)["mode"] == "warmup" and record_of(second)["learned"]["admitted"] == [3]
    model = submitting(f"CITED: {A.first}")
    third = agent_run(tmp_path, monkeypatch, model, hot(tmp_path))
    numbered = "\n".join(f"{n}| {BOOK.lines[n - 1]}" for n in range(A.first, A.last + 1))
    assert model.requests[0][0]["content"] == f"{stock_prompt(tmp_path)[0]['content']}\n\n## {TITLE}\n\n{CITE_INSTRUCTION}\n\n{numbered}"
    record = record_of(third)
    assert (record["mode"], record["chunks_sent"], record["hot_chunks"], record["words_sent"], record["decisions"]) == ("hot", [3], [3], A.words, 2)
    assert record["learned"] == {"taught": True, "cited": [[A.first, A.first]], "chunks": [3], "admitted": [], "decisions": 3}
    again = submitting()
    agent_run(tmp_path, monkeypatch, again, hot(tmp_path))
    assert again.requests[0] == model.requests[0]  # the same block for the next request: a cacheable prefix


def test_the_exact_twin_sends_the_same_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin(tmp_path)
    prompts = []
    for twin in ("sketch", "exact"):
        fields = {"hot_twin": twin, "hot_state": tmp_path / twin}
        for cite in (f"CITED: {A.first}, {B.first}", f"CITED: {A.first}, {B.last}, {C.first}"):
            agent_run(tmp_path, monkeypatch, submitting(cite), hot(tmp_path, **fields))
        model = submitting()
        home = agent_run(tmp_path, monkeypatch, model, hot(tmp_path, **fields))
        assert (record_of(home)["mode"], record_of(home)["chunks_sent"]) == ("hot", [3, 10])
        prompts.append(model.requests[0])
    assert prompts[0] == prompts[1]
    assert record_of(home)["structures"] == {"counter": "exact", "members": "exact"}


@pytest.mark.parametrize(
    ("cite", "value", "code", "reason"),
    [
        (f"CITED: {A.first}", "wrong", 1, "the verdict is not valid"),
        ("I used the fare rule.", "hello", 0, "the agent's messages have no CITED line with a line range"),
        ("CITED: 99999", "hello", 0, "the cited lines are in no chunk the run was sent"),
    ],
)
def test_a_run_that_is_invalid_or_cites_nothing_teaches_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cite: str, value: str, code: int, reason: str) -> None:
    plugin(tmp_path)
    home = agent_run(tmp_path, monkeypatch, submitting(cite, value), hot(tmp_path), code=code)
    learned = record_of(home)["learned"]
    assert (learned["taught"], learned["reason"]) == (False, reason)
    assert not hotset.state_path(tmp_path / "state", BOOK).exists()


def test_hot_random_sends_seeded_random_chunks_of_the_hot_blocks_size_and_never_learns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin(tmp_path)
    warm = submitting(f"CITED: {A.first}")
    home = agent_run(tmp_path, monkeypatch, warm, hot(tmp_path, "hot_random"))
    assert record_of(home)["mode"] == "warmup" and CITE_INSTRUCTION in warm.requests[0][0]["content"]
    assert record_of(home)["learned"] == {"taught": False, "reason": "hot_random never changes the hot set"}
    assert not (tmp_path / "state").exists()
    for _ in range(2):  # the hot arm, or a script holding labels, fills the state hot_random reads
        hotset.learn(tmp_path / "state", BOOK, [(A.first, A.first), (B.first, B.first), (C.first, C.first)], HotParams(min_decisions=2))
    stored = hotset.state_path(tmp_path / "state", BOOK).read_bytes()
    model = submitting(f"CITED: {A.first}")
    record = record_of(agent_run(tmp_path, monkeypatch, model, hot(tmp_path, "hot_random")))
    budget = A.words + B.words + C.words
    assert (record["mode"], record["hot_chunks"], record["decisions"]) == ("random", [3, 10, 20], 2)
    assert record["chunks_sent"] == hotset.random_chunks(BOOK, budget, 0) != [3, 10, 20]
    assert 0 < record["words_sent"] <= budget
    assert model.requests[0][0]["content"].endswith(f"{CITE_INSTRUCTION}\n\n{BOOK.show(record['chunks_sent'], numbered=True)}")
    assert hotset.state_path(tmp_path / "state", BOOK).read_bytes() == stored
    other = record_of(agent_run(tmp_path, monkeypatch, submitting(), hot(tmp_path, "hot_random", hot_seed=1, hot_state=tmp_path / "none")))
    assert other["mode"] == "warmup"  # another seed is another state: nothing learned there yet


def test_external_labels_show_the_handbook_as_written_and_are_taught_through_learn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin(tmp_path)
    lines = hot(tmp_path, hot_labels="external")
    model = submitting(f"CITED: {C.first}")
    home = agent_run(tmp_path, monkeypatch, model, lines)
    assert model.requests[0][0]["content"].endswith(f"\n\n## {TITLE}\n\n{TEXT.strip()}")
    assert record_of(home)["learned"] == {"taught": False, "reason": "hot_labels is external"}
    params = HotParams(min_decisions=2, min_count=1)  # external labels admit at the first citation unless told otherwise
    for ranges in ([(A.first, A.last)], [(B.last, B.last)]):  # e.g. authored labels
        hotset.learn(tmp_path / "state", BOOK, ranges, params)
    model = submitting()
    record = record_of(agent_run(tmp_path, monkeypatch, model, lines))
    assert (record["mode"], record["chunks_sent"], record["decisions"]) == ("hot", [3, 10], 2)
    assert (record["params"]["hot_min_count"], record["params"]["hot_explore"], record["explored"]) == (1, 0.0, False)
    assert model.requests[0][0]["content"].endswith(f"\n\n## {TITLE}\n\n{BOOK.show([3, 10])}")
    assert "| " not in BOOK.show([3, 10]) and CITE_INSTRUCTION not in model.requests[0][0]["content"]


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        ("  policy: warm\n", "unknown harness.policy 'warm'"),
        ("  policy: hot\n", "needs harness.hot_state"),
        ("  policy: hot\n  hot_state: s\n  hot_labels: guessed\n", "harness.hot_labels 'guessed'"),
        ("  policy: hot\n  hot_state: s\n  hot_twin: fuzzy\n", "hot_twin 'fuzzy'"),
        ("  policy: hot\n  hot_state: s\n  hot_bloom_p: 1.5\n", "hot_bloom_p must be between 0 and 1"),
        ("  policy: hot\n  hot_state: s\n  hot_explore: 1.5\n", "hot_explore must be between 0 and 1"),
        ("  policy: full\n  policy_file: missing.txt\n", "missing.txt"),
    ],
)
def test_a_wrong_setting_stops_the_run_before_any_model_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lines: str, message: str) -> None:
    plugin(tmp_path)
    model = submitting()
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        agent_run(tmp_path, monkeypatch, model, lines)
    assert model.requests == []


def test_cited_labels_need_an_agent_task(tmp_path: Path) -> None:
    from nanoagent.harness.nanoagent import NanoAgentConfig
    from nanoagent.plugin.policy import Policy

    plugin(tmp_path)
    harness = NanoAgentConfig(policy="hot", hot_state=str(tmp_path / "s"))
    with pytest.raises(ValueError, match="needs an agent task"):
        Policy(harness, tmp_path / "plugin", "decide", request="{}")
    harness.hot_labels = "external"
    assert Policy(harness, tmp_path / "plugin", "decide", request="{}").add_to("Decide.") == f"Decide.\n\n## {TITLE}\n\n{TEXT.strip()}"


def test_in_hot_mode_a_range_across_a_gap_does_not_teach_the_chunks_the_run_never_saw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin(tmp_path)
    params = HotParams(min_decisions=2)
    for _ in range(2):
        hotset.learn(tmp_path / "state", BOOK, [(A.first, A.first), (C.first, C.first)], params)
    for _ in range(2):  # the run sees chunks 3 and 20 and cites everything from the first line of one to the last of the other
        home = agent_run(tmp_path, monkeypatch, submitting(f"CITED: {A.first}-{C.last}"), hot(tmp_path))
        assert (record_of(home)["mode"], record_of(home)["learned"]["chunks"]) == ("hot", [3, 20])
    assert hotset.load(tmp_path / "state", BOOK, params).hot(BOOK) == [3, 20]
    home = agent_run(tmp_path, monkeypatch, submitting(f"CITED: {B.first}"), hot(tmp_path))
    assert record_of(home)["learned"]["reason"] == "the cited lines are in no chunk the run was sent"


def test_a_state_that_cannot_be_updated_is_recorded_and_the_run_stands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin(tmp_path)

    def other_lane_wrote_first(messages, tools) -> None:  # a lane with other parameters fills the state mid-run
        hotset.learn(tmp_path / "state", BOOK, [(A.first, A.first)], HotParams(twin="exact", min_decisions=2))

    model = submitting(f"CITED: {A.first}")
    query = model.query

    async def racing(messages, tools, on_delta=None, **_):
        other_lane_wrote_first(messages, tools)
        return await query(messages, tools)

    model.query = racing
    home = agent_run(tmp_path, monkeypatch, model, hot(tmp_path))
    learned = record_of(home)["learned"]
    assert learned["taught"] is False and "use another hot_state directory" in learned["reason"]
    assert json.loads((home / "verdict.json").read_text())["valid"] is True


REQUEST = json.dumps({"value": "hello"}, sort_keys=True)  # the task input agent_run gives, as the run identifies it
EXPLORING = next(seed for seed in range(100) if hotset.explores(seed, REQUEST, 0.1))
EXPLOITING = next(seed for seed in range(100) if not hotset.explores(seed, REQUEST, 0.1))


@pytest.mark.parametrize("policy", ["hot", "hot_random"])
def test_an_exploring_request_gets_the_whole_handbook_and_can_teach_a_chunk_outside_the_hot_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str) -> None:
    plugin(tmp_path)
    modes = {}
    for seed in (EXPLORING, EXPLOITING):
        fields = {"hot_seed": seed, "hot_state": tmp_path / str(seed)}
        for _ in range(2):
            hotset.learn(tmp_path / str(seed), BOOK, [(A.first, A.first), (C.first, C.first)], HotParams(min_decisions=2, seed=seed))
        for _ in range(2):  # twice: the coin is the request's, so it falls the same way each time
            model = submitting(f"CITED: {B.first}")
            record = record_of(agent_run(tmp_path, monkeypatch, model, hot(tmp_path, policy, **fields)))
            modes.setdefault(seed, []).append((record["mode"], record["explored"], record["chunks_sent"] is None))
            if record["explored"]:
                assert model.requests[0][0]["content"].endswith(f"{CITE_INSTRUCTION}\n\n{BOOK.show(numbered=True)}")
                assert record["words_sent"] == BOOK.words and record["hot_chunks"] == [3, 20]
    sent = "random" if policy == "hot_random" else "hot"
    assert modes == {EXPLORING: [("explore", True, True)] * 2, EXPLOITING: [(sent, False, False)] * 2}
    learned = hotset.load(tmp_path / str(EXPLORING), BOOK, HotParams(min_decisions=2, seed=EXPLORING)).hot(BOOK)
    assert learned == ([3, 10, 20] if policy == "hot" else [3, 20])  # hot_random explores too, and still never learns


def test_exploration_follows_its_probability_and_waits_for_the_warm_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin(tmp_path)
    always = hot(tmp_path, hot_explore=1.0)
    assert record_of(agent_run(tmp_path, monkeypatch, submitting(), always))["mode"] == "warmup"
    for _ in range(2):
        hotset.learn(tmp_path / "state", BOOK, [(A.first, A.first)], HotParams(min_decisions=2))
    assert record_of(agent_run(tmp_path, monkeypatch, submitting(), always))["mode"] == "explore"
    for _ in range(2):
        hotset.learn(tmp_path / "never", BOOK, [(A.first, A.first)], HotParams(min_decisions=2, seed=EXPLORING))
    never = record_of(agent_run(tmp_path, monkeypatch, submitting(), hot(tmp_path, hot_explore=0.0, hot_seed=EXPLORING, hot_state=tmp_path / "never")))
    assert (never["mode"], never["explored"], never["params"]["hot_explore"]) == ("hot", False, 0.0)  # a seed that would explore at 0.1


def test_the_policy_is_switched_on_from_the_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin(tmp_path)
    stock = submitting()
    agent_run(tmp_path, monkeypatch, stock)
    switched = submitting()
    home = agent_run(tmp_path, monkeypatch, switched, overrides=["harness.policy=hot", f"harness.hot_state={tmp_path / 'state'}", "harness.stop_on_submit=true"])
    assert record_of(home)["policy"] == "hot" and len(switched.requests) == 1
    assert switched.requests[0][0]["content"].startswith(stock.requests[0][0]["content"] + f"\n\n## {TITLE}\n\n")


def test_policy_title_names_the_section_and_defaults_to_a_domain_free_heading(tmp_path):
    """The heading is a setting: the travel plugins name their domain, the harness itself names none."""
    from nanoagent.harness.nanoagent import NanoAgentConfig
    from nanoagent.plugin.policy import Policy

    plugin(tmp_path)

    def heading(**title):
        return Policy(NanoAgentConfig(policy="full", **title), tmp_path / "plugin", "decide", request="{}").add_to("Decide.")

    assert TITLE == "Policy handbook"
    assert heading() == f"Decide.\n\n## Policy handbook\n\n{TEXT.strip()}"
    assert heading(policy_title="Company travel policy") == f"Decide.\n\n## Company travel policy\n\n{TEXT.strip()}"
    assert heading(policy_title="  ") == heading()


def test_a_run_without_a_submit_logs_its_mode_and_that_it_taught_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No verdict, so nothing is learned; run.log still says what the run was sent and why it taught nothing."""
    plugin(tmp_path)
    from nanoagent.plugin.tasks import TaskNotSubmitted

    with pytest.raises(TaskNotSubmitted):
        agent_run(tmp_path, monkeypatch, Scripted(Reply(content="I would book it.")), f"  policy: hot\n  hot_state: {tmp_path / 's'}\n")
    home = max(tmp_path.glob("run-*/"), key=lambda folder: folder.stat().st_mtime)
    log = (home / "run.log").read_text()
    assert '"mode": "warmup"' in log
    assert 'policy learned: {"reason": "no submit", "taught": false}' in log


# Adaptive exploration: a seed whose coin for REQUEST falls between 0.3 and 0.5, so above the base rate 0.1.
ADAPTING = next(seed for seed in range(1000) if not hotset.explores(seed, REQUEST, 0.3) and hotset.explores(seed, REQUEST, 0.5))


def failing_hot_block(directory: Path, seed: int = ADAPTING, hot: tuple[int, int] = (30, 30), full: tuple[int, int] = (30, 0)) -> HotParams:
    """A hot state (chunks A and C) whose hot-block runs failed ``hot`` (runs, failures, the failures spread
    evenly) and whole-handbook runs ``full``. Thirty runs are a decayed count of about 22.7, over the default 20."""
    params = HotParams(min_decisions=2, seed=seed)
    for _ in range(2):
        hotset.learn(directory, BOOK, [(A.first, A.first), (C.first, C.first)], params)
    for mode, (runs, failures) in (("hot", hot), ("explore", full)):
        for i in range(runs):
            hotset.observe(directory, BOOK, params, mode, (i + 1) * failures // runs > i * failures // runs)
    return params


def test_with_adaptation_off_prompt_record_and_state_are_what_they_were(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin(tmp_path)
    runs = {}
    for name, fields in {"unset": {}, "off": {"hot_explore_adapt": 0.0, "hot_explore_max": 0.9, "hot_adapt_min_runs": 1}}.items():
        state = tmp_path / name
        failing_hot_block(state)  # counters that would raise the rate to 0.5, were adaptation on
        stored = hotset.state_path(state, BOOK).read_bytes()
        model = submitting(f"CITED: {A.first}", value="wrong")  # an invalid run: nothing learned, and nothing counted
        home = agent_run(tmp_path, monkeypatch, model, hot(tmp_path, hot_seed=ADAPTING, hot_state=state, **fields), code=1)
        record = record_of(home)
        assert hotset.state_path(state, BOOK).read_bytes() == stored
        assert "policy observed" not in (home / "run.log").read_text()
        runs[name] = (model.requests[0], {k: v for k, v in record.items() if k != "state"})
    assert runs["unset"] == runs["off"]
    record = runs["unset"][1]
    assert record["mode"] == "hot" and "exploration" not in record and "observed" not in record
    assert set(record["params"]) == {"hot_min_count", "hot_bloom_p", "hot_min_decisions", "hot_twin", "hot_seed", "hot_explore"}
    cold = tmp_path / "cold"
    for _ in range(2):  # valid, learning runs under the default settings leave a state without counters
        agent_run(tmp_path, monkeypatch, submitting(f"CITED: {A.first}"), hot(tmp_path, hot_state=cold))
    assert "outcomes" not in json.loads(hotset.state_path(cold, BOOK).read_text())


def test_adaptation_raises_the_rate_by_a_lower_bound_of_the_excess_failure_and_records_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin(tmp_path)
    params = failing_hot_block(tmp_path / "state", hot=(30, 27), full=(30, 3))
    before = hotset.load(tmp_path / "state", BOOK, params).outcomes
    (hot_runs, hot_failures), (full_runs, full_failures) = before["hot"], before["full"]
    excess, bound = hotset.excess_failure(before, 20)
    assert 0.5 < bound < excess  # so the rate is 0.1 + bound, clipped at the default 0.5
    adapt = hot(tmp_path, hot_seed=ADAPTING, hot_explore_adapt=1.0)
    model = submitting(f"CITED: {B.first}")
    record = record_of(agent_run(tmp_path, monkeypatch, model, adapt))
    assert record["exploration"] == {
        "eps0": 0.1, "eps": 0.5, "adapted": True, "beta": 1.0, "eps_max": 0.5, "min_runs": 20, "z": 1.0, "decay": 0.98,
        "excess": pytest.approx(excess), "excess_lcb": pytest.approx(bound),
        "hot_runs": pytest.approx(hot_runs), "hot_failures": pytest.approx(hot_failures), "f_hot": pytest.approx(hot_failures / hot_runs),
        "full_runs": pytest.approx(full_runs), "full_failures": pytest.approx(full_failures), "f_full": pytest.approx(full_failures / full_runs),
    }  # fmt: skip
    assert (record["mode"], record["explored"], record["params"]["hot_explore"]) == ("explore", True, 0.1)
    assert model.requests[0][0]["content"].endswith(f"{CITE_INSTRUCTION}\n\n{BOOK.show(numbered=True)}")
    assert record["observed"] == {"counted": True, "group": "full", "failed": False, "outcomes": {"hot": [pytest.approx(hot_runs), pytest.approx(hot_failures)], "full": [pytest.approx(full_runs * 0.98 + 1), pytest.approx(full_failures * 0.98)]}}  # fmt: skip
    assert record["learned"]["admitted"] == []  # B is cited once; the exploring run could see it
    # With fewer than hot_adapt_min_runs (decayed) runs of one kind the rate is the base rate.
    few = failing_hot_block(tmp_path / "few", hot=(20, 20), full=(30, 0))
    record = record_of(agent_run(tmp_path, monkeypatch, submitting(), hot(tmp_path, hot_seed=ADAPTING, hot_explore_adapt=1.0, hot_state=tmp_path / "few")))
    assert (record["mode"], record["exploration"]["eps"], record["exploration"]["adapted"]) == ("hot", 0.1, False)
    assert (record["exploration"]["excess"], record["exploration"]["excess_lcb"]) == (None, None) and 16 < record["exploration"]["hot_runs"] < 20
    assert hotset.load(tmp_path / "few", BOOK, few).outcomes["hot"][0] == pytest.approx(record["exploration"]["hot_runs"] * 0.98 + 1)
    lowered = record_of(agent_run(tmp_path, monkeypatch, submitting(), hot(tmp_path, hot_seed=ADAPTING, hot_explore_adapt=1.0, hot_adapt_min_runs=10, hot_explore_max=0.3, hot_state=tmp_path / "few")))
    assert (lowered["mode"], lowered["exploration"]["eps"]) == ("hot", 0.3)  # clipped at hot_explore_max, under the coin
    # A difference within the noise raises nothing: 9 failures against 6 in 30 runs each.
    failing_hot_block(tmp_path / "noise", hot=(30, 9), full=(30, 6))
    noise = record_of(agent_run(tmp_path, monkeypatch, submitting(), hot(tmp_path, hot_seed=ADAPTING, hot_explore_adapt=1.0, hot_state=tmp_path / "noise")))["exploration"]
    assert noise["excess"] > 0 > noise["excess_lcb"] and (noise["eps"], noise["adapted"]) == (0.1, False)


def outcomes_of(directory: Path, params: HotParams) -> dict:
    return {group: [round(runs, 4), round(failures, 4)] for group, (runs, failures) in hotset.load(directory, BOOK, params).outcomes.items()}


def test_an_invalid_run_and_a_run_without_a_verdict_count_as_failures_of_their_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nanoagent.plugin.tasks import TaskNotSubmitted

    class Broken(Scripted):
        async def query(self, messages, tools, on_delta=None, **_):
            raise ConnectionError("the model is unreachable")

    def log() -> str:
        return (max(tmp_path.glob("run-*/"), key=lambda folder: folder.stat().st_mtime) / "run.log").read_text()

    plugin(tmp_path)
    params = HotParams(min_decisions=2)
    adapt = hot(tmp_path, hot_explore=0.0, hot_explore_adapt=1.0)
    agent_run(tmp_path, monkeypatch, submitting(f"CITED: {A.first}", value="wrong"), adapt, code=1)  # warm-up, invalid
    assert outcomes_of(tmp_path / "state", params) == {"hot": [0, 0], "full": [1, 1]}
    with pytest.raises(TaskNotSubmitted):  # warm-up, never submits
        agent_run(tmp_path, monkeypatch, Scripted(Reply(content="I would book it.")), adapt)
    assert 'policy observed: {"counted": true, "failed": true, "group": "full", "outcomes": {"full": [1.98, 1.98], "hot": [0, 0]}}' in log()
    for _ in range(2):
        agent_run(tmp_path, monkeypatch, submitting(f"CITED: {A.first}"), adapt)  # warm-up, valid: learned and counted
    state = hotset.load(tmp_path / "state", BOOK, params)
    assert (outcomes_of(tmp_path / "state", params), state.decisions, state.hot(BOOK)) == ({"hot": [0, 0], "full": [3.8816, 1.9016]}, 2, [3])
    agent_run(tmp_path, monkeypatch, submitting(f"CITED: {A.first}", value="wrong"), adapt, code=1)  # hot, invalid
    with pytest.raises(TaskNotSubmitted):  # hot, never submits
        agent_run(tmp_path, monkeypatch, Scripted(Reply(content="I would book it.")), adapt)
    agent_run(tmp_path, monkeypatch, submitting(f"CITED: {A.first}"), adapt)  # hot, valid
    assert outcomes_of(tmp_path / "state", params) == {"hot": [2.9404, 1.9404], "full": [3.8816, 1.9016]}
    with pytest.raises(ConnectionError):  # hot, the model call fails: any run without a verdict is a failure
        agent_run(tmp_path, monkeypatch, Broken(), adapt)
    assert 'policy learned: {"reason": "the run failed: ConnectionError", "taught": false}' in log() and '"group": "hot"' in log()
    assert outcomes_of(tmp_path / "state", params) == {"hot": [3.8816, 2.9016], "full": [3.8816, 1.9016]}
    assert hotset.load(tmp_path / "state", BOOK, params).decisions == 3  # decisions count learned runs only

    class Interrupted(Scripted):
        async def query(self, messages, tools, on_delta=None, **_):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):  # an interrupt is not the run's failure: nothing is counted
        agent_run(tmp_path, monkeypatch, Interrupted(), adapt)
    assert outcomes_of(tmp_path / "state", params) == {"hot": [3.8816, 2.9016], "full": [3.8816, 1.9016]}


def test_an_external_label_arm_counts_its_outcomes_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin(tmp_path)
    external = hot(tmp_path, hot_labels="external", hot_explore_adapt=1.0)
    record = record_of(agent_run(tmp_path, monkeypatch, submitting(), external))
    assert record["observed"]["outcomes"] == {"hot": [0, 0], "full": [1, 0]} and record["exploration"]["eps0"] == 0.0
    params = HotParams(min_count=1, min_decisions=2)
    for _ in range(2):  # the script that holds the labels teaches the same state; the counters stay
        hotset.learn(tmp_path / "state", BOOK, [(A.first, A.first)], params)
    record = record_of(agent_run(tmp_path, monkeypatch, submitting(value="wrong"), external, code=1))
    assert (record["mode"], record["observed"]["outcomes"]) == ("hot", {"hot": [1, 1], "full": [1, 0]})
    assert hotset.load(tmp_path / "state", BOOK, params).decisions == 2


def test_hot_random_reads_the_counters_draws_the_same_coin_as_hot_and_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin(tmp_path)
    modes = {}
    for seed, sent in ((ADAPTING, "explore"), (EXPLOITING, None)):
        state = tmp_path / str(seed)
        failing_hot_block(state, seed=seed)
        fields = {"hot_seed": seed, "hot_state": state, "hot_explore_adapt": 1.0}
        stored = hotset.state_path(state, BOOK).read_bytes()
        for value in ("hello", "wrong"):  # hot_random runs first on each request, as beside a paired hot run
            random = record_of(agent_run(tmp_path, monkeypatch, submitting(value=value), hot(tmp_path, "hot_random", **fields), code=value != "hello"))
            assert hotset.state_path(state, BOOK).read_bytes() == stored and "observed" not in random
        paired = record_of(agent_run(tmp_path, monkeypatch, submitting(), hot(tmp_path, **fields)))
        assert random["exploration"] == paired["exploration"] and random["explored"] == paired["explored"]
        assert hotset.state_path(state, BOOK).read_bytes() != stored  # the hot run counted its outcome
        modes[seed] = (random["mode"], paired["mode"], paired["exploration"]["eps"])
    coin_under_half = hotset.explores(EXPLOITING, REQUEST, 0.5)
    assert modes[ADAPTING] == ("explore", "explore", 0.5)
    assert modes[EXPLOITING] == (("explore", "explore", 0.5) if coin_under_half else ("random", "hot", 0.5))


@pytest.mark.parametrize(
    ("fields", "message"),
    [({"hot_explore_adapt": -0.1}, "hot_explore_adapt"), ({"hot_explore_max": 1.5}, "hot_explore_max"), ({"hot_adapt_min_runs": 0}, "hot_adapt_min_runs"), ({"hot_adapt_min_runs": 50}, "decayed counts stay under 50")],
)
def test_adaptation_settings_out_of_range_stop_the_run(tmp_path: Path, fields: dict, message: str) -> None:
    from nanoagent.harness.nanoagent import NanoAgentConfig
    from nanoagent.plugin.policy import Policy

    plugin(tmp_path)
    with pytest.raises(ValueError, match=message):
        Policy(NanoAgentConfig(policy="hot", hot_state=str(tmp_path / "state"), **fields), tmp_path / "plugin", "agent", request="{}")


@pytest.mark.parametrize(
    ("cite", "taught", "reason", "dropped", "chunks"),
    [
        ("CITED: 1-60", False, "the citation reaches more than 12 chunks", None, 19),  # sixty lines are a range; nineteen chunks are too many
        ("CITED: 1-61", False, "every cited range is longer than 60 lines", [[1, 61]], None),
        (f"CITED: 1-500, {A.first}", True, None, [[1, 500]], 1),  # the sweeping range is dropped, the precise one teaches
        ("CITED: 1-40", True, None, None, 12),
        ("CITED: 1-44", False, "the citation reaches more than 12 chunks", None, 13),
        ("CITED: " + ", ".join(str(chunk.first) for chunk in BOOK.chunks[:13]), False, "the citation reaches more than 12 chunks", None, 13),
    ],
)
def test_a_sweeping_citation_is_capped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cite: str, taught: bool, reason: str | None, dropped: list | None, chunks: int | None) -> None:
    plugin(tmp_path)
    learned = record_of(agent_run(tmp_path, monkeypatch, submitting(cite), hot(tmp_path, hot_min_count=1)))["learned"]
    assert (learned["taught"], learned.get("reason"), learned.get("dropped")) == (taught, reason, dropped)
    assert (None if chunks is None else len(learned["chunks"])) == chunks
    stored = hotset.load(tmp_path / "state", BOOK, HotParams(min_count=1, min_decisions=2))
    assert (stored.decisions, len(stored.hot(BOOK))) == ((1, chunks) if taught else (0, 0))


def test_a_run_learns_from_its_accepted_submit_and_not_from_its_closing_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plugin(tmp_path)
    model = Scripted(call("submit", "hello", f"CITED: {A.first}"), Reply(content="Done.", reasoning=f"Let me write CITED: {B.first}-{C.first}."))
    learned = record_of(agent_run(tmp_path, monkeypatch, model, hot(tmp_path)))["learned"]
    assert (learned["taught"], learned["cited"], learned["chunks"]) == (True, [[A.first, A.first]], [3])


def test_the_done_event_carries_the_billed_cost_the_provider_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With a provider that bills per request (OpenRouter's usage.cost) the run's usage, and so its done event,
    has two fields a stock run's has not; the requests themselves are the same."""
    usage = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12, "billed_cost_nanousd": 1500, "upstream_cost_nanousd": 1200}
    model = Scripted(call("submit", "hello"), Reply(content="Submitted.", usage=dict(usage)))
    model._replies[0].usage = dict(usage)
    events = tmp_path / "events.ndjson"
    agent_run(tmp_path, monkeypatch, model, overrides=[f"harness.events={events}"])
    [done] = [event for line in events.read_text().splitlines() if (event := json.loads(line)).get("type") == "done"]
    assert (done["usage"]["billed_cost_nanousd"], done["usage"]["upstream_cost_nanousd"], done["usage"]["prompt_tokens"]) == (3000, 2400, 20)
