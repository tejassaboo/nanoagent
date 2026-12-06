"""``harness.policy``: the handbook text a plugin agent's system prompt ends with.

``off`` (the default) adds nothing, so the run is the stock agent's, byte for byte. Any other value adds
one section, ``## Company travel policy``, after the task's system prompt:

``full``        the plugin's whole handbook (:mod:`nanoagent.plugin.handbook`).
``hot``         the whole handbook while the handbook's hot set is warming up, then only its hot chunks
                (:mod:`nanoagent.plugin.hotset`), learned from earlier verified runs.
``hot_random``  the control for ``hot``: the same warm-up, then seeded random chunks of at most the hot
                chunks' word count. It reads the hot-set state and never changes it.

**Citations.** With ``hot_labels: cited`` (the default) every handbook line is shown with its line number,
and the section asks the agent to write, in the message that calls ``submit``, one line such as
``CITED: 120-135, 410-412`` naming the lines its decision rests on. The task, its tools and the submit
schema are unchanged; the line is read from the agent's messages (:func:`cited_ranges`). After a ``hot``
run whose verdict is valid, those ranges are taught to the hot set (:meth:`Policy.learn`); an invalid
verdict, a missing line or one with no usable range teaches nothing. With ``hot_labels: external`` the
handbook is shown as written, nothing is asked of the agent and the run teaches nothing: whoever holds
the labels calls :func:`nanoagent.plugin.hotset.learn` with the same directory and parameters. Once the
hot block replaces the handbook, only the chunks a run was sent can be taught by its citation (a range
that spans a gap between two of them does not reach the chunks in the gap), so cited labels raise counts
but admit no chunk the agent has not seen; external labels are not limited that way.

Each run records what it sent (:meth:`Policy.record`): the mode, the chunks and handbook words sent, the
hot set's parameters and the decisions it had learned from.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nanoagent.plugin import handbook as handbooks
from nanoagent.plugin import hotset
from nanoagent.plugin.manifest import SUBMIT

if TYPE_CHECKING:
    from nanoagent.harness.nanoagent import NanoAgentConfig

TITLE = "Company travel policy"
POLICIES = ("off", "full", "hot", "hot_random")
LABELS = ("cited", "external")
CITE_INSTRUCTION = (
    "Every handbook line below starts with its line number and a bar. In the same message as your "
    f"{SUBMIT} call, before the call, write one line naming the handbook lines your decision rests on, in this form:\n"
    "CITED: 120-135, 410-412"
)
_DECORATION = " \t*_`>#[]()."  # markdown and brackets a model may put around the label or an item
_CITED = re.compile(r"[\s*_`>#-]*CITED[\s*_`]*:(.*)", re.IGNORECASE)  # matched at the start of a line
_SEPARATOR = re.compile(r"[,;]|\band\b", re.IGNORECASE)
_RANGE = re.compile(r"(?:lines?\s*)?(\d{1,7})(?:\s*(?:-|–|to)\s*(\d{1,7}))?", re.IGNORECASE)


def policy_name(value: Any) -> str:
    """``harness.policy`` as written: YAML 1.1 reads a bare ``off`` as false, which also means off."""
    return "off" if value is None or value is False or str(value).lower() in ("off", "false", "none", "") else str(value)


def parse_citation(text: str) -> list[tuple[int, int]]:
    """The line ranges on the last line of ``text`` that starts with ``CITED:``, as (first, last) with
    first <= last.

    The label may be decorated (``**CITED:**``) but must start its line, so "not cited: 3" in a sentence is
    not a citation. The line's items are separated by commas, semicolons or "and". An item starts with one
    line number or two joined by a dash or "to", optionally after "line" or "lines", and may go on with a
    remark after a space or in brackets (``12-14 (lodging caps)``). Any other item is dropped, so a section
    number such as 3.1.2 is not read as lines. No such line gives []."""
    found = [match[1] for line in text.splitlines() if (match := _CITED.match(line))]
    if not found:
        return []
    ranges = []
    for item in _SEPARATOR.split(found[-1]):
        item = item.strip(_DECORATION)
        match = _RANGE.match(item)
        if match and item[match.end() : match.end() + 1] in ("", " ", "\t", "("):
            first, last = int(match[1]), int(match[2] or match[1])
            ranges.append((min(first, last), max(first, last)))
    return ranges


def cited_ranges(messages: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """The line ranges of the last assistant message of ``messages`` that cites any (:func:`parse_citation`)."""
    for message in reversed(messages):
        content = message.get("content")
        if message.get("role") == "assistant" and isinstance(content, str) and (ranges := parse_citation(content)):
            return ranges
    return []


class Policy:
    """One run's policy section: what it adds to the system prompt, what it records and what it learns.

    Built once per run, before the model is called, so a wrong setting stops the run before it costs
    anything and the prompt, the record and the learning step all see one selection.
    """

    def __init__(self, harness: NanoAgentConfig, root: Path, runner: str) -> None:
        """The policy ``harness`` configures for the plugin in ``root``, for a task run by ``runner``."""
        self.name = policy_name(harness.policy)
        if self.name not in POLICIES:
            raise ValueError(f"unknown harness.policy {harness.policy!r}: use one of {list(POLICIES)}")
        self.file = harness.policy_file
        self.handbook = handbooks.read(root, self.file)
        self.labels: str | None = None
        self.selection: hotset.Selection | None = None
        if self.name == "full":
            return
        if harness.hot_labels not in LABELS:
            raise ValueError(f"harness.hot_labels {harness.hot_labels!r}: use one of {list(LABELS)}")
        if harness.hot_labels == "cited" and runner != "agent":
            raise ValueError(f"harness.hot_labels cited needs an agent task (a {runner} task writes no message to cite in): use hot_labels external")
        if not harness.hot_state:
            raise ValueError(f"harness.policy {self.name} needs harness.hot_state, the directory that keeps what it learns")
        self.labels = harness.hot_labels
        self.params = hotset.HotParams(
            min_count=harness.hot_min_count,
            bloom_p=harness.hot_bloom_p,
            min_decisions=harness.hot_min_decisions,
            twin=harness.hot_twin,
            seed=harness.hot_seed,
        )
        self.directory = Path(harness.hot_state)
        self._state = hotset.load(self.directory, self.handbook, self.params)
        self.selection = hotset.select(self._state, self.handbook, random=self.name == "hot_random")

    @property
    def numbered(self) -> bool:
        """Whether lines are shown with their numbers and a citation is asked for."""
        return self.labels == "cited"

    def section(self) -> str:
        """The text under the policy title."""
        chunk_ids = None if self.selection is None else self.selection.chunk_ids
        shown = self.handbook.show(chunk_ids, numbered=self.numbered)
        return f"{CITE_INSTRUCTION}\n\n{shown}" if self.numbered else shown

    def add_to(self, system_prompt: str) -> str:
        """``system_prompt`` followed by the policy section."""
        return f"{system_prompt}\n\n## {TITLE}\n\n{self.section()}"

    def record(self) -> dict[str, Any]:
        """What this run sends, for its log and trajectory."""
        book = self.handbook
        record: dict[str, Any] = {
            "policy": self.name,
            "handbook_file": self.file,
            "handbook_sha256": book.sha256,
            "handbook_words": book.words,
            "handbook_chunks": len(book.chunks),
            "mode": "full" if self.selection is None else self.selection.mode,
            "chunks_sent": None,  # null: every chunk
            "words_sent": book.words,
        }
        if self.selection is None:
            return record
        if self.selection.chunk_ids is not None:
            record["chunks_sent"] = list(self.selection.chunk_ids)
            record["words_sent"] = sum(book.chunks[i].words for i in self.selection.chunk_ids)
        return record | {
            "hot_chunks": list(self.selection.hot_ids),
            "decisions": self.selection.decisions,
            "labels": self.labels,
            "state": str(hotset.state_path(self.directory, book)),
            "params": {"hot_" + key: value for key, value in vars(self.params).items()},
            "structures": self._state.structures(),
        }

    def learn(self, messages: list[dict[str, Any]], valid: bool) -> dict[str, Any] | None:
        """Teach the hot set what a finished run cited, when it may; returns what happened for the run's
        record (None for a policy with no hot set). Only a ``hot`` run with cited labels and a valid
        verdict teaches, and only the chunks its ``CITED:`` line names among those it was sent."""
        if self.selection is None:
            return None
        skipped = (
            "hot_random never changes the hot set" if self.name == "hot_random"
            else "hot_labels is external" if self.labels == "external"
            else "the verdict is not valid" if not valid
            else None
        )  # fmt: skip
        ranges = [] if skipped else cited_ranges(messages)
        if skipped or not ranges:
            return {"taught": False, "reason": skipped or "the agent's messages have no CITED line with a line range"}
        sent = self.selection.chunk_ids
        seen = [(c.first, c.last) for i in self.handbook.cited(ranges) if sent is None or i in sent for c in [self.handbook.chunks[i]]]
        try:
            learned = hotset.learn(self.directory, self.handbook, seen, self.params)
        except (OSError, ValueError, KeyError) as error:  # the run and its verdict stand; only this update is lost
            return {"taught": False, "reason": f"the hot-set state could not be updated: {error}"}
        result = {"cited": [list(r) for r in ranges], "chunks": list(learned.chunk_ids), "admitted": list(learned.admitted_ids), "decisions": learned.decisions}
        if not learned.chunk_ids:
            return {"taught": False, "reason": "the cited lines are in no chunk the run was sent"} | result
        return {"taught": True} | result
