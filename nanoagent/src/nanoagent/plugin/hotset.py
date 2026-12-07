"""The hot set of a handbook: the chunks verified decisions keep resting on, learned online.

Decisions made under one handbook rest on a small set of passages that recurs from request to request.
:func:`learn` is told, after each decision a verifier accepted, the handbook lines it rested on; the line
ranges may come from anywhere (the agent's own citation, or labels an evaluation script holds).
:func:`select` then names the chunks worth sending in place of the whole handbook.

**Learning.** The cited line ranges map to chunks (:meth:`~nanoagent.plugin.handbook.Handbook.cited`).
Each cited chunk's fingerprint is added once to a count-min sketch of citation counts. A chunk whose
estimate has reached ``min_count`` is added to a Bloom filter, the hot set; with the default 2, one stray
citation admits nothing. The number of decisions learned from is counted.

**Selecting.** Until ``min_decisions`` decisions have been learned, or while the filter reports no chunk,
the selection is the whole handbook (``warmup``). After that it is every chunk the filter reports, in
handbook order (``hot``): the same block for every request until the next chunk is admitted, so a
provider's prompt-prefix cache applies to it.

**Exploring.** A hot block made of cited chunks can only ever be cited again: a passage outside it is never
seen, so never cited, so never admitted. :func:`explores` is the randomized way out (epsilon-greedy): once
hot, a request is sent the whole handbook with probability ``explore``, and what that run cites can be
any passage. The coin is a seeded hash of the request, so the same request explores under the same seed
in every process, and it is the same for ``hot`` and for the random null.

**Adapting.** :func:`observe` counts, per handbook, how many runs that were sent the hot block failed and
how many that were sent the whole handbook did (:data:`OUTCOME_GROUPS`). :func:`explore_rate` raises the
exploration probability by ``beta`` times the excess of the first failure rate over the second: the whole
handbook fails too (the model errs), so only the excess says the hot block is missing passages. Two things
keep noise from raising the rate. The excess used is a lower confidence bound (:func:`excess_failure`,
:data:`ADAPT_Z`), so two rates that differ by chance add nothing. And the counts forget: each new outcome
of a group first multiplies that group's counts by :data:`OUTCOME_DECAY`, so they weigh about the last
:data:`OUTCOME_WINDOW` runs of that group and an early, incomplete hot set does not keep the rate raised.
The counters are separate from ``decisions``, are written only by a caller that adapts, and are absent
from a state no such caller has touched.

**Guarantees.** The count-min sketch never undercounts, so a chunk cited ``min_count`` times is always
admitted; it overcounts by at most ``epsilon * total`` with probability ``1 - delta``
(:data:`CMS_EPSILON`, :data:`CMS_DELTA`; ``total`` is the number of chunk citations so far), so past about
``1 / epsilon`` citations a chunk cited fewer times may be admitted early. The Bloom filter has no false
negatives, so an admitted chunk is always sent; it reports a chunk that was never admitted with
probability at most about ``bloom_p`` (it is sized for every chunk of the handbook). Both errors are
one-sided: they add chunks to the block and never drop one. ``twin="exact"`` swaps the sketch for an exact
counter and the filter for an exact set, to show what those errors changed.

**Limitations.** A passage no earlier decision cited is not in the hot set, so a request that needs one
is answered without it. The hot set is only as good as the citations: how accurately an agent cites the
lines it used is not measured here. At the scale of one handbook (hundreds of chunks) the exact twin
picks the same chunks in a few kilobytes; what the sketches offer is memory fixed in advance and one-sided
error as the stream of decisions and handbooks grows, not a better selection.

**State.** One JSON file per handbook, named by the handbook's SHA-256, in a directory the caller names:
a new handbook starts its own state, and nothing is tuned per handbook. :func:`learn` holds an exclusive
``flock`` on a lock file beside the state while it reads, updates and replaces it (written to a temporary
file, then ``os.replace``), so concurrent runs in separate processes lose no update and a reader never
sees a partial file. Count-min adds commute and every hash is seeded and process-independent
(:func:`~nanoagent.plugin.sketches.stable_hash`), so the same decisions under the same seed give the same
counts in any order; admission can depend on the order only through a count-min overcount. A state is
bound to its parameters: opening it with other parameters is an error, not a silent mix.

:func:`random_chunks` is the randomized null: seeded random chunks of at most the hot block's word count.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nanoagent.plugin.handbook import Handbook
from nanoagent.plugin.sketches import BloomFilter, Counter, CountMinSketch, ExactCounter, ExactSet, Membership, stable_hash

CMS_EPSILON, CMS_DELTA = 0.01, 0.01  # a 272 x 5 table
TWINS = ("sketch", "exact")
STATE_VERSION = 1
# A run's mode -> the outcome counter it belongs to: the hot block was sent, or the whole handbook was.
OUTCOME_GROUPS = {"hot": "hot", "warmup": "full", "explore": "full"}
OUTCOME_DECAY = 0.98  # a group's counts are multiplied by this before each new outcome of the group
OUTCOME_WINDOW = round(1 / (1 - OUTCOME_DECAY))  # 50: what a decayed count tends to, the runs it weighs
ADAPT_Z = 1.0  # standard errors subtracted from the excess failure rate: a one-sided bound of about 84%


@dataclass(frozen=True)
class HotParams:
    """What decides a hot set; a stored state belongs to exactly one value of these."""

    min_count: int = 2  # a chunk is admitted once its citation estimate reaches this
    bloom_p: float = 0.01  # the Bloom filter's false-positive rate
    min_decisions: int = 8  # decisions to learn from before the hot block replaces the whole handbook
    twin: str = "sketch"  # "sketch", or "exact" for the exact counter and set
    seed: int = 0  # selects the hash functions (and the random null's order)

    def __post_init__(self) -> None:
        if self.min_count < 1 or self.min_decisions < 0:
            raise ValueError(f"hot_min_count must be >= 1 and hot_min_decisions >= 0, not {self.min_count} and {self.min_decisions}")
        if not 0 < self.bloom_p < 1:
            raise ValueError(f"hot_bloom_p must be between 0 and 1, not {self.bloom_p}")
        if self.twin not in TWINS:
            raise ValueError(f"hot_twin {self.twin!r}: use one of {list(TWINS)}")


class HotSet:
    """One handbook's learned state: citation counts, the admitted chunks and the decisions learned from."""

    def __init__(self, handbook_sha256: str, chunks: int, params: HotParams) -> None:
        self.handbook_sha256, self.chunks, self.params = handbook_sha256, chunks, params
        self.decisions = 0
        self.outcomes: dict[str, list[float]] = {"hot": [0, 0], "full": [0, 0]}  # group -> decayed [runs, failures]
        exact = params.twin == "exact"
        self.counter: Counter = ExactCounter() if exact else CountMinSketch(CMS_EPSILON, CMS_DELTA, f"hot:{params.seed}:count")
        self.members: Membership = ExactSet() if exact else BloomFilter(max(1, chunks), params.bloom_p, f"hot:{params.seed}:member")

    @classmethod
    def empty(cls, handbook: Handbook, params: HotParams) -> HotSet:
        return cls(handbook.sha256, len(handbook.chunks), params)

    def learn(self, fingerprints: Iterable[str]) -> list[str]:
        """Count one decision that cited the chunks ``fingerprints`` (each once) and admit those whose estimate
        has reached ``min_count``; returns the fingerprints this call admitted. No fingerprints, no decision."""
        cited = sorted(set(fingerprints))
        if not cited:
            return []
        self.decisions += 1
        admitted = []
        for fingerprint in cited:
            self.counter.add(fingerprint)
            if self.counter.estimate(fingerprint) >= self.params.min_count and fingerprint not in self.members:
                self.members.add(fingerprint)
                admitted.append(fingerprint)
        return admitted

    def hot(self, handbook: Handbook) -> list[int]:
        """The indices of ``handbook``'s chunks the membership structure reports, in handbook order."""
        return [i for i, chunk in enumerate(handbook.chunks) if chunk.fingerprint in self.members]

    def structures(self) -> dict[str, Any]:
        """The sizes of the two structures, for a run's record."""
        if self.params.twin == "exact":
            return {"counter": "exact", "members": "exact"}
        assert isinstance(self.counter, CountMinSketch) and isinstance(self.members, BloomFilter)
        return {
            "counter": {"type": "count_min", "epsilon": CMS_EPSILON, "delta": CMS_DELTA, "width": self.counter.width, "depth": self.counter.depth},
            "members": {"type": "bloom", "p": self.members.p, "capacity": self.members.capacity, "bits": self.members.bits, "hashes": self.members.hashes},
        }

    def dump(self) -> dict[str, Any]:
        data = {
            "version": STATE_VERSION,
            "handbook_sha256": self.handbook_sha256,
            "chunks": self.chunks,
            "params": dataclasses.asdict(self.params),
            "decisions": self.decisions,
            "citations": self.counter.total,
            "counter": self.counter.dump(),
            "members": self.members.dump(),
        }
        # Only a state some run's outcome was recorded in carries the counters, so one that never adapts
        # is the same bytes as before the counters existed.
        return data | {"outcomes": self.outcomes} if any(runs for runs, _ in self.outcomes.values()) else data

    @classmethod
    def load(cls, data: dict[str, Any]) -> HotSet:
        if data.get("version") != STATE_VERSION:
            raise ValueError(f"a hot-set state of version {data.get('version')!r}; this NanoAgent reads version {STATE_VERSION}")
        params = HotParams(**data["params"])
        loaded = cls(data["handbook_sha256"], data["chunks"], params)
        loaded.decisions = data["decisions"]
        for group, (runs, failures) in data.get("outcomes", {}).items():
            loaded.outcomes[group] = [runs, failures]
        exact = params.twin == "exact"
        loaded.counter = (ExactCounter if exact else CountMinSketch).load(data["counter"])
        loaded.members = (ExactSet if exact else BloomFilter).load(data["members"])
        return loaded


@dataclass(frozen=True)
class Selection:
    """What to send of a handbook, and the state it was chosen from."""

    mode: str  # "warmup" or "explore" (the whole handbook), "hot" or "random"
    chunk_ids: tuple[int, ...] | None  # the chunks to send; None for the whole handbook
    hot_ids: tuple[int, ...]  # the chunks the hot set reports, whatever is sent
    decisions: int  # decisions learned from when the selection was made


@dataclass(frozen=True)
class Learned:
    """What one :func:`learn` call did."""

    chunk_ids: tuple[int, ...]  # the chunks the line ranges cited
    admitted_ids: tuple[int, ...]  # those this call admitted to the hot set
    decisions: int  # decisions learned from, this one included when it cited a chunk


def state_path(directory: Path, handbook: Handbook) -> Path:
    """The state file of ``handbook`` in ``directory``."""
    return directory / f"{handbook.sha256[:16]}.json"


def load(directory: Path, handbook: Handbook, params: HotParams) -> HotSet:
    """``handbook``'s state in ``directory`` (an empty one when none is stored). Takes no lock: the file is
    only ever replaced whole. A state stored under other parameters is refused."""
    try:
        data = json.loads(state_path(directory, handbook).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return HotSet.empty(handbook, params)
    state = HotSet.load(data)
    if state.handbook_sha256 != handbook.sha256 or state.chunks != len(handbook.chunks):
        raise ValueError(f"{state_path(directory, handbook)} was learned for another handbook or chunking")
    if state.params != params:
        raise ValueError(f"{state_path(directory, handbook)} was learned with {state.params}, not {params}: use another hot_state directory")
    return state


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Hold an exclusive lock on ``path`` (created if missing) across processes."""
    import fcntl  # POSIX only, so imported where it is needed: reading a state takes no lock

    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _replace(path: Path, data: dict[str, Any]) -> None:
    """Write ``data`` to ``path`` so that a reader sees the old file or the new one, never part of one."""
    handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=path.name, suffix=".tmp", delete=False)
    try:
        with handle:
            json.dump(data, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, path)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise


def learn(directory: Path, handbook: Handbook, ranges: Iterable[tuple[int, int]], params: HotParams) -> Learned:
    """Teach ``handbook``'s state in ``directory`` one verified decision that rested on the line ranges
    ``ranges`` (1-based, inclusive). Call it only for a decision a verifier accepted, once per decision.
    Ranges that touch no chunk teach nothing. Safe to call from several processes at once."""
    cited = handbook.cited(ranges)
    if not cited:
        return Learned((), (), load(directory, handbook, params).decisions)
    directory.mkdir(parents=True, exist_ok=True)
    path = state_path(directory, handbook)
    with _locked(path.with_suffix(".lock")):
        state = load(directory, handbook, params)
        admitted = set(state.learn(handbook.chunks[i].fingerprint for i in cited))
        _replace(path, state.dump())
    return Learned(tuple(cited), tuple(i for i in cited if handbook.chunks[i].fingerprint in admitted), state.decisions)


def observe(directory: Path, handbook: Handbook, params: HotParams, mode: str, failed: bool) -> dict[str, list[float]]:
    """Count one finished run that was sent ``mode`` (a key of :data:`OUTCOME_GROUPS`) and whether it
    ``failed``, in ``handbook``'s state in ``directory``; returns the counters after it. The group's counts
    are first multiplied by :data:`OUTCOME_DECAY`, so they are sums weighted towards its recent runs.
    ``decisions`` and the hot set are untouched. Safe to call from several processes at once."""
    group = OUTCOME_GROUPS[mode]
    directory.mkdir(parents=True, exist_ok=True)
    path = state_path(directory, handbook)
    with _locked(path.with_suffix(".lock")):
        state = load(directory, handbook, params)
        runs, failures = state.outcomes[group]
        state.outcomes[group] = [runs * OUTCOME_DECAY + 1, failures * OUTCOME_DECAY + bool(failed)]
        _replace(path, state.dump())
    return state.outcomes


def excess_failure(outcomes: dict[str, list[float]], min_runs: int) -> tuple[float, float] | None:
    """``f_hot - f_full`` and its lower confidence bound, or None while either group has fewer than
    ``min_runs`` (decayed) runs. ``f`` is a group's failures over its runs; the bound subtracts
    :data:`ADAPT_Z` standard errors, ``sqrt(f_hot (1 - f_hot) / n_hot + f_full (1 - f_full) / n_full)``,
    with the decayed run counts as ``n`` (an approximation: the weights are not equal)."""
    (hot_runs, hot_failures), (full_runs, full_failures) = outcomes["hot"], outcomes["full"]
    if min(hot_runs, full_runs) < max(1, min_runs):
        return None
    f_hot, f_full = hot_failures / hot_runs, full_failures / full_runs
    error = math.sqrt(f_hot * (1 - f_hot) / hot_runs + f_full * (1 - f_full) / full_runs)
    return f_hot - f_full, f_hot - f_full - ADAPT_Z * error


def explore_rate(explore: float, beta: float, most: float, min_runs: int, outcomes: dict[str, list[float]]) -> float:
    """The exploration probability given the outcome counters:
    ``clip(explore + beta * max(0, bound), explore, most)``, where ``bound`` is the lower confidence bound
    of the hot block's excess failure rate (:func:`excess_failure`). It is ``explore`` while ``beta`` is 0
    or either group has fewer than ``min_runs`` runs, and never below ``explore`` (a ``most`` under
    ``explore`` changes nothing)."""
    excess = excess_failure(outcomes, min_runs) if beta > 0 else None
    if excess is None:
        return explore
    return max(explore, min(explore + beta * max(0.0, excess[1]), most))


def random_chunks(handbook: Handbook, words: int, seed: int) -> list[int]:
    """The randomized null: chunks tried in a seeded random order, each kept when it still fits in ``words``
    words, returned in handbook order. The order depends only on the seed and the handbook, so the same
    ``words`` always gives the same chunks, and their total never exceeds ``words``."""
    order = sorted(range(len(handbook.chunks)), key=lambda i: (stable_hash(f"{i}:{handbook.chunks[i].fingerprint}", f"hot:{seed}:random", 0), i))
    kept, total = [], 0
    for i in order:
        if total + handbook.chunks[i].words <= words:
            kept.append(i)
            total += handbook.chunks[i].words
    return sorted(kept)


def explores(seed: int, request: str, probability: float) -> bool:
    """The exploration coin for ``request`` (any text that identifies it, e.g. the task input): true with
    probability ``probability`` over requests, and always the same for one request and seed."""
    return stable_hash(request, f"hot:{seed}:explore", 0) < probability * 2**64


def select(state: HotSet, handbook: Handbook, *, random: bool = False, explore: bool = False) -> Selection:
    """What to send given ``state``: the whole handbook during warm-up, then the hot chunks, or with
    ``random`` as many words of random chunks as the hot chunks hold. ``explore`` (this request's
    :func:`explores` coin) sends the whole handbook in place of either once warm-up is over."""
    hot = tuple(state.hot(handbook))
    if state.decisions < state.params.min_decisions or not hot:
        return Selection("warmup", None, hot, state.decisions)
    if explore:
        return Selection("explore", None, hot, state.decisions)
    if not random:
        return Selection("hot", hot, hot, state.decisions)
    words = sum(handbook.chunks[i].words for i in hot)
    return Selection("random", tuple(random_chunks(handbook, words, state.params.seed)), hot, state.decisions)
