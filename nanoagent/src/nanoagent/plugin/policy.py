"""``harness.policy``: the handbook text a plugin agent's system prompt ends with.

``off`` (the default) adds nothing, so the run sends the stock agent's requests, byte for byte. Any other value adds
one section, headed ``## <harness.policy_title>`` (default ``Policy handbook``), after the task's system prompt:

``full``        the plugin's whole handbook (:mod:`nanoagent.plugin.handbook`).
``hot``         the whole handbook while the handbook's hot set is warming up, then only its hot chunks
                (:mod:`nanoagent.plugin.hotset`), learned from earlier verified runs.
``hot_random``  the control for ``hot``: the same warm-up, then seeded random chunks of at most the hot
                chunks' word count. It reads the hot-set state and never changes it.

**Citations.** With ``hot_labels: cited`` (the default) every handbook line is shown with its line number,
and the section asks the agent to write, in the message that calls ``submit``, one line such as
``CITED: 120-135, 410-412`` naming the lines its decision rests on. The task, its tools and the submit
schema are unchanged; the line is read from the message that carries the accepted submit call, or from the
reasoning a reasoning model returns beside that call (:func:`cited_ranges`). After a ``hot``
run whose verdict is valid, those ranges are taught to the hot set (:meth:`Policy.learn`); an invalid
verdict, a missing line or one with no usable range teaches nothing. With ``hot_labels: external`` the
handbook is shown as written, nothing is asked of the agent and the run teaches nothing: whoever holds
the labels calls :func:`nanoagent.plugin.hotset.learn` with the same directory and parameters.

**Exploring.** A run's citation teaches only the chunks the run was sent (a range that spans a gap between
two of them does not reach the chunks in the gap), so a hot block alone could never grow. With probability
``hot_explore`` a request past warm-up is therefore sent the whole handbook (mode ``explore``), and its
citation may admit any passage. The coin is a seeded hash of the task input
(:func:`nanoagent.plugin.hotset.explores`): the same request explores in every process, under ``hot`` and
``hot_random`` alike.

**Adapting.** With ``hot_explore_adapt`` above 0 the exploration rate rises with the excess of the failure
rate of this handbook's runs sent the hot block over that of its runs sent the whole handbook, as far as
the evidence supports it (a lower confidence bound over recent runs,
:func:`nanoagent.plugin.hotset.explore_rate`); a failure is an invalid verdict or a run that ended
without one (no submit, an error, a timeout). A ``hot`` run then counts its own outcome in the state (:meth:`Policy.observe`), with cited and
external labels alike; ``hot_random`` reads the counters, so it draws the same coin, and writes nothing.
At 0, the default, nothing is counted and prompt, record and state are what they were without it.

**Defaults by label source.** ``hot_min_count`` and ``hot_explore`` default by ``hot_labels``
(:data:`LABEL_DEFAULTS`). Cited labels are noisy and limited to what was shown: a chunk is admitted at its
second citation, and one request in ten explores. External labels are authored and reach any chunk: the
first citation admits, and nothing explores. Offline, on ten handbooks' authored labels streamed once in
random order, a threshold of 1 sent every needed passage to 73% of the requests past warm-up in 14% of the
handbook's words, against 55% in 8% for a threshold of 2; exploring bought those labels nothing but words.
With labels limited to what was sent (a perfect citer), exploring one request in ten raised the share
from 42% to 52% over three passes (threshold 2), at 15% of the words instead of 5%.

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

TITLE = "Policy handbook"  # the default harness.policy_title
POLICIES = ("off", "full", "hot", "hot_random")
LABELS = ("cited", "external")
# hot_labels -> the (hot_min_count, hot_explore) used when the config leaves them null.
LABEL_DEFAULTS = {"cited": (2, 0.1), "external": (1, 0.0)}
CITE_INSTRUCTION = (
    "Every handbook line below starts with its line number and a bar. In the same message as your "
    f"{SUBMIT} call, before the call, write one line naming the handbook lines your decision rests on, in this form:\n"
    "CITED: 120-135, 410-412\n"
    "Write the line out in full, with your own line numbers; deciding to write it is not enough."
)
# The instruction's own example. A model that echoes it has cited nothing, so exactly this citation is
# discarded; the price is that a decision that truly rests on exactly these two ranges teaches nothing.
EXAMPLE = [(120, 135), (410, 412)]
MAX_CITED_LINES = 60  # a cited range longer than this names a region, not the lines a decision rests on: dropped
MAX_CITED_CHUNKS = 12  # a citation that reaches more chunks than this is indiscriminate: the run teaches nothing
_DECORATION = " \t*_`>#[]().\"'"  # markdown, brackets and quotes a model may put around the label or an item
_SEPARATOR = re.compile(r"[,;]|\band\b", re.IGNORECASE)
_DASH = r"(?:-|–|—|to)"  # hyphen, en dash, em dash or the word
_RANGE = re.compile(rf"(lines?\s*|L)?(\d{{1,7}})(?:\s*{_DASH}\s*L?(\d{{1,7}}))?", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*(?:\s|$)")
# Where a citation may stand, most trusted first: the label starting a line (any case, decorated or not), the
# upper-case label inside a sentence, and the verb "cite" right before "lines" or a range of two numbers (so
# "cite 3 reasons" is no citation). Each pattern ends where the list of lines begins.
_LINE_FORM = re.compile(r"^[ \t*_`>#-]*CITED(?:[ \t]+lines?)?[ \t*_`]*:", re.IGNORECASE | re.MULTILINE)
_LABEL_FORM = re.compile(r"(?<![A-Za-z])CITED(?: lines?)?:")
_VERB_FORM = re.compile(rf"\bcite\s+(?=lines?\s*L?\d|L?\d+\s*{_DASH}\s*L?\d)", re.IGNORECASE)
_FORMS = (_LINE_FORM, _LABEL_FORM, _VERB_FORM)


def policy_name(value: Any) -> str:
    """``harness.policy`` as written: YAML 1.1 reads a bare ``off`` as false, which also means off."""
    return "off" if value is None or value is False or str(value).lower() in ("off", "false", "none", "") else str(value)


def _ranges(items: str, *, strict: bool = False) -> list[tuple[int, int]]:
    """The line ranges listed in ``items``, as (first, last) with first <= last.

    Items are separated by commas, semicolons or "and". An item starts with one line number or two joined
    by a hyphen, an en or em dash or "to", optionally after "line", "lines" or "L" (``L10-L12``), and may go
    on with a remark after a space or in brackets (``12-14 (lodging caps)``). Any other item is dropped, so
    a section number such as 3.1.2, a date or a time is not read as lines. ``strict`` allows a remark only
    in brackets unless the item says "line" or "L": after the bare verb, "cite 3-5 quotes" is a count."""
    ranges = []
    for item in _SEPARATOR.split(items):
        item = item.strip(_DECORATION)
        match = _RANGE.match(item)
        if not match:
            continue
        rest = item[match.end() :]
        if rest[:1] not in ("", " ", "\t", "(") or (strict and not match[1] and rest.strip()[:1] not in ("", "(")):
            continue
        first, last = int(match[2]), int(match[3] or match[2])
        ranges.append((min(first, last), max(first, last)))
    return ranges


def _parse(text: str, forms: tuple[re.Pattern[str], ...]) -> list[tuple[int, int]]:
    """The citation of ``text`` in the first of ``forms`` that yields one; within a form, its last occurrence."""
    for pattern in forms:
        for match in reversed(list(pattern.finditer(text))):
            items = text[match.end() :].split("\n", 1)[0]
            if pattern is not _LINE_FORM:
                items = _SENTENCE_END.split(items, maxsplit=1)[0]
            ranges = _ranges(items, strict=pattern is _VERB_FORM)
            if ranges and ranges != EXAMPLE:
                return ranges
    return []


def parse_citation(text: str) -> list[tuple[int, int]]:
    """The line ranges ``text`` cites (see :func:`_ranges`), or [] when it cites none.

    Three forms are read, and the first that yields a range wins; within a form, the last occurrence does.
      1. A line that starts with the label: ``CITED: 120-135``, ``**Cited lines:** 7``.
      2. The upper-case label inside a sentence: ``Let me write CITED: 589-604.`` (so "not cited: 3" is no
         citation); the list ends with the sentence.
      3. The verb before lines: ``I'll cite 687-718 and 212-216.``, ``cite lines 12 and 14``; the list ends
         with the sentence, and a bare number range followed by a word ("cite 3-5 quotes") is not one.
    A line in form 1 is what was asked for, so it outranks a later sentence in form 2 or 3.
    Forms 2 and 3 are what a reasoning model leaves in its reasoning when it calls ``submit`` without
    writing the line out. A citation equal to the instruction's own example (:data:`EXAMPLE`) is an echo of
    the instruction and is skipped."""
    return _parse(text, _FORMS)


def _message_citation(message: dict[str, Any]) -> list[tuple[int, int]]:
    """One assistant message's citation: a line that starts with the label in its text, then one in its
    separated reasoning (``reasoning_content``); only then a sentence form, in the same order. A reasoning
    model that calls ``submit`` often writes no text beside the call and leaves the citation in its reasoning."""
    parts = [part for part in (message.get("content"), message.get("reasoning_content")) if isinstance(part, str)]
    for forms in ((_LINE_FORM,), (_LABEL_FORM, _VERB_FORM)):
        for part in parts:
            if ranges := _parse(part, forms):
                return ranges
    return []


def _submits(message: dict[str, Any], refused: set[Any] | None = None) -> bool:
    """Whether the assistant ``message`` calls ``submit`` (with ``refused``: in a call whose id is not in it)."""
    calls = message.get("tool_calls") or [] if message.get("role") == "assistant" else []
    return any(isinstance(c, dict) and (c.get("function") or {}).get("name") == SUBMIT and (refused is None or c.get("id") not in refused) for c in calls)


def cited_ranges(messages: list[dict[str, Any]], calls: list[dict[str, Any]] | None = None) -> list[tuple[int, int]]:
    """The line ranges the run's accepted answer cites (:func:`parse_citation` gives the forms), or [].

    The citation is read from one message: the assistant message that carries the accepted ``submit`` call,
    the last one whose result was not an error. Errors are known from ``calls`` (the run's tool-call log:
    rows with ``id`` and ``is_error``) and from ``is_error`` on a saved transcript's tool messages. Nothing
    a later message says is read, so a closing remark cannot replace the citation written with the answer.

    When no message carries an accepted ``submit`` call, the messages up to the last ``submit`` call (all
    of them when there is none) are searched from the end for the last assistant message that cites."""
    refused = {row.get("id") for row in calls or [] if row.get("is_error")}
    refused |= {m.get("tool_call_id") for m in messages if m.get("role") == "tool" and m.get("is_error")}
    for message in reversed(messages):
        if _submits(message, refused):
            return _message_citation(message)
    last = next((i for i in reversed(range(len(messages))) if _submits(messages[i])), len(messages) - 1)
    for message in reversed(messages[: last + 1]):
        if message.get("role") == "assistant" and (ranges := _message_citation(message)):
            return ranges
    return []


class Policy:
    """One run's policy section: what it adds to the system prompt, what it records and what it learns.

    Built once per run, before the model is called, so a wrong setting stops the run before it costs
    anything and the prompt, the record and the learning step all see one selection.
    """

    def __init__(self, harness: NanoAgentConfig, root: Path, runner: str, request: str) -> None:
        """The policy ``harness`` configures for the plugin in ``root``, for a task run by ``runner`` on the
        task input ``request`` (any text that identifies the request; it decides the exploration coin)."""
        self.name = policy_name(harness.policy)
        if self.name not in POLICIES:
            raise ValueError(f"unknown harness.policy {harness.policy!r}: use one of {list(POLICIES)}")
        self.file = harness.policy_file
        self.title = harness.policy_title.strip() or TITLE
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
        min_count, explore = LABEL_DEFAULTS[self.labels]
        self.explore = explore if harness.hot_explore is None else harness.hot_explore
        if not 0 <= self.explore <= 1:
            raise ValueError(f"harness.hot_explore must be between 0 and 1, not {self.explore}")
        self.params = hotset.HotParams(
            min_count=min_count if harness.hot_min_count is None else harness.hot_min_count,
            bloom_p=harness.hot_bloom_p,
            min_decisions=harness.hot_min_decisions,
            twin=harness.hot_twin,
            seed=harness.hot_seed,
        )
        self.adapt, self.explore_max, self.adapt_min_runs = harness.hot_explore_adapt, harness.hot_explore_max, harness.hot_adapt_min_runs
        if self.adapt < 0 or not 0 <= self.explore_max <= 1 or not 1 <= self.adapt_min_runs < hotset.OUTCOME_WINDOW:
            raise ValueError(
                "harness.hot_explore_adapt must be >= 0, hot_explore_max between 0 and 1 and hot_adapt_min_runs from 1 to "
                f"{hotset.OUTCOME_WINDOW - 1} (decayed counts stay under {hotset.OUTCOME_WINDOW}), not {self.adapt}, {self.explore_max} and {self.adapt_min_runs}"
            )
        self.directory = Path(harness.hot_state)
        self._state = hotset.load(self.directory, self.handbook, self.params)
        # hot_random reads the same counters from the same state, so it gets the same rate and the same coin.
        self.explore_rate = hotset.explore_rate(self.explore, self.adapt, self.explore_max, self.adapt_min_runs, self._state.outcomes)
        coin = hotset.explores(self.params.seed, request, self.explore_rate)
        self.selection = hotset.select(self._state, self.handbook, random=self.name == "hot_random", explore=coin)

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
        return f"{system_prompt}\n\n## {self.title}\n\n{self.section()}"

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
        if self.adapt > 0:
            (hot_runs, hot_failures), (full_runs, full_failures) = self._state.outcomes["hot"], self._state.outcomes["full"]
            excess = hotset.excess_failure(self._state.outcomes, self.adapt_min_runs)
            record["exploration"] = {
                "eps0": self.explore,
                "eps": self.explore_rate,
                "adapted": self.explore_rate != self.explore,
                "beta": self.adapt,
                "eps_max": self.explore_max,
                "min_runs": self.adapt_min_runs,
                "z": hotset.ADAPT_Z,
                "decay": hotset.OUTCOME_DECAY,
                # f_hot - f_full and its lower confidence bound, the number the rate rose by (times beta)
                # when positive; null while either kind of run has fewer than min_runs (decayed) outcomes.
                "excess": None if excess is None else excess[0],
                "excess_lcb": None if excess is None else excess[1],
                "hot_runs": hot_runs,
                "hot_failures": hot_failures,
                "f_hot": hot_failures / hot_runs if hot_runs else None,
                "full_runs": full_runs,
                "full_failures": full_failures,
                "f_full": full_failures / full_runs if full_runs else None,
            }
        return record | {
            "explored": self.selection.mode == "explore",
            "hot_chunks": list(self.selection.hot_ids),
            "decisions": self.selection.decisions,
            "labels": self.labels,
            "state": str(hotset.state_path(self.directory, book)),
            "params": {"hot_" + key: value for key, value in vars(self.params).items()} | {"hot_explore": self.explore},
            "structures": self._state.structures(),
        }

    def observe(self, failed: bool) -> dict[str, Any] | None:
        """Count this finished run's outcome for adaptive exploration; returns what was counted, or None
        when nothing is (``hot_explore_adapt`` is 0, or the policy is not ``hot``: ``hot_random`` reads the
        counters and never writes them). ``failed`` is an invalid verdict or a run that never submitted."""
        if self.selection is None or self.name != "hot" or self.adapt <= 0:
            return None
        try:
            outcomes = hotset.observe(self.directory, self.handbook, self.params, self.selection.mode, failed)
        except (OSError, ValueError, KeyError) as error:  # the run stands; only this count is lost
            return {"counted": False, "reason": f"the hot-set state could not be updated: {error}"}
        return {"counted": True, "group": hotset.OUTCOME_GROUPS[self.selection.mode], "failed": failed, "outcomes": outcomes}

    def learn(self, messages: list[dict[str, Any]], valid: bool, calls: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
        """Teach the hot set what a finished run cited, when it may; returns what happened for the run's
        record (None for a policy with no hot set). Only a ``hot`` run with cited labels and a valid
        verdict teaches, and only the chunks its citation names among those it was sent. ``calls`` is the
        run's tool-call log, which says which ``submit`` call was accepted (:func:`cited_ranges`).

        Two caps keep one sweeping citation from filling the hot set: a range longer than
        :data:`MAX_CITED_LINES` lines is dropped, and a citation that still reaches more than
        :data:`MAX_CITED_CHUNKS` chunks teaches nothing."""
        if self.selection is None:
            return None
        skipped = (
            "hot_random never changes the hot set" if self.name == "hot_random"
            else "hot_labels is external" if self.labels == "external"
            else "the verdict is not valid" if not valid
            else None
        )  # fmt: skip
        ranges = [] if skipped else cited_ranges(messages, calls)
        if skipped or not ranges:
            return {"taught": False, "reason": skipped or "the agent's messages have no CITED line with a line range"}
        cited: dict[str, Any] = {"cited": [list(r) for r in ranges]}
        kept = [r for r in ranges if r[1] - r[0] < MAX_CITED_LINES]
        if len(kept) < len(ranges):
            cited["dropped"] = [list(r) for r in ranges if r not in kept]
        if not kept:
            return {"taught": False, "reason": f"every cited range is longer than {MAX_CITED_LINES} lines"} | cited
        sent = self.selection.chunk_ids
        reached = [i for i in self.handbook.cited(kept) if sent is None or i in sent]
        if len(reached) > MAX_CITED_CHUNKS:
            return {"taught": False, "reason": f"the citation reaches more than {MAX_CITED_CHUNKS} chunks", "chunks": reached} | cited
        seen = [(self.handbook.chunks[i].first, self.handbook.chunks[i].last) for i in reached]
        try:
            learned = hotset.learn(self.directory, self.handbook, seen, self.params)
        except (OSError, ValueError, KeyError) as error:  # the run and its verdict stand; only this update is lost
            return {"taught": False, "reason": f"the hot-set state could not be updated: {error}"}
        result = cited | {"chunks": list(learned.chunk_ids), "admitted": list(learned.admitted_ids), "decisions": learned.decisions}
        if not learned.chunk_ids:
            return {"taught": False, "reason": "the cited lines are in no chunk the run was sent"} | result
        return {"taught": True} | result
