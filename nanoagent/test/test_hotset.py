"""The learned hot set (nanoagent.plugin.hotset): admission, the warm-up switch, the exact twin, the random
null, and a state that survives processes, concurrency and hash seeds."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from nanoagent.plugin import hotset
from nanoagent.plugin.handbook import Handbook
from nanoagent.plugin.hotset import HotParams, HotSet
from nanoagent.plugin.sketches import BloomFilter
from test_handbook import SMALL, handbook_text

BOOK = Handbook.parse(handbook_text())


def decisions(count: int, seed: int = 3, book: Handbook = BOOK) -> list[list[tuple[int, int]]]:
    """``count`` decisions' cited line ranges: each rests on two to five chunks, most of them drawn from a
    small recurring core and some from anywhere in the handbook (the one-off passages)."""
    rng = random.Random(seed)
    core = rng.sample(range(len(book.chunks)), 12)
    out = []
    for _ in range(count):
        chunks = {rng.choice(core) if rng.random() < 0.8 else rng.randrange(len(book.chunks)) for _ in range(rng.randint(2, 5))}
        out.append([(book.chunks[i].first, book.chunks[i].last) for i in sorted(chunks)])
    return out


def taught(tmp_path: Path, stream: list[list[tuple[int, int]]], params: HotParams, book: Handbook = BOOK) -> HotSet:
    for ranges in stream:
        hotset.learn(tmp_path, book, ranges, params)
    return hotset.load(tmp_path, book, params)


def cited_counts(stream: list[list[tuple[int, int]]], book: Handbook = BOOK) -> dict[int, int]:
    counts: dict[int, int] = {}
    for ranges in stream:
        for i in book.cited(ranges):
            counts[i] = counts.get(i, 0) + 1
    return counts


@pytest.mark.parametrize("twin", ["sketch", "exact"])
def test_one_stray_citation_admits_nothing_and_a_second_admits_the_chunk(tmp_path: Path, twin: str) -> None:
    params = HotParams(twin=twin)
    first = hotset.learn(tmp_path, BOOK, [(BOOK.chunks[4].first, BOOK.chunks[4].first)], params)
    assert (first.chunk_ids, first.admitted_ids, first.decisions) == ((4,), (), 1)
    assert hotset.load(tmp_path, BOOK, params).hot(BOOK) == []
    second = hotset.learn(tmp_path, BOOK, [(BOOK.chunks[4].last, BOOK.chunks[5].first)], params)
    assert (second.chunk_ids, second.admitted_ids, second.decisions) == ((4, 5), (4,), 2)
    assert hotset.load(tmp_path, BOOK, params).hot(BOOK) == [4]


def test_a_chunk_cited_twice_by_one_decision_counts_once(tmp_path: Path) -> None:
    chunk = BOOK.chunks[9]
    learned = hotset.learn(tmp_path, BOOK, [(chunk.first, chunk.first), (chunk.last, chunk.last), (chunk.first, chunk.last)], HotParams())
    assert (learned.chunk_ids, learned.admitted_ids) == ((9,), ())


def test_min_count_one_admits_at_the_first_citation(tmp_path: Path) -> None:
    learned = hotset.learn(tmp_path, BOOK, [(BOOK.chunks[2].first, BOOK.chunks[2].first)], HotParams(min_count=1))
    assert learned.admitted_ids == (2,)


def test_ranges_that_touch_no_chunk_teach_nothing_and_write_nothing(tmp_path: Path) -> None:
    learned = hotset.learn(tmp_path / "state", BOOK, [(10**6, 10**6 + 5)], HotParams())
    assert (learned.chunk_ids, learned.decisions) == ((), 0)
    assert not (tmp_path / "state").exists()


@pytest.mark.parametrize("seed", [0, 1, 580])
def test_every_chunk_cited_min_count_times_is_sent_and_the_exact_twin_picks_the_same_chunks(tmp_path: Path, seed: int) -> None:
    stream = decisions(200, seed=seed)
    sketch = taught(tmp_path / "sketch", stream, HotParams(seed=seed))
    exact = taught(tmp_path / "exact", stream, HotParams(seed=seed, twin="exact"))
    truly_hot = sorted(i for i, n in cited_counts(stream).items() if n >= 2)
    assert exact.hot(BOOK) == truly_hot and len(truly_hot) >= 12
    assert set(truly_hot) <= set(sketch.hot(BOOK))  # no false negatives: count-min never undercounts, Bloom never forgets
    assert sketch.hot(BOOK) == exact.hot(BOOK)  # and at this scale, no false positive either
    assert sketch.decisions == exact.decisions == 200
    assert hotset.select(sketch, BOOK) == hotset.select(exact, BOOK)


def test_the_sketched_state_has_a_fixed_size(tmp_path: Path) -> None:
    few = taught(tmp_path / "few", decisions(10), HotParams())
    many = taught(tmp_path / "many", decisions(400), HotParams())
    assert few.structures() == many.structures()
    assert few.structures()["counter"] == {"type": "count_min", "epsilon": 0.01, "delta": 0.01, "width": 272, "depth": 5}
    members = few.structures()["members"]
    assert (members["capacity"], members["p"]) == (len(BOOK.chunks), 0.01)
    assert members["bits"] == BloomFilter(len(BOOK.chunks), 0.01, "s").bits
    assert HotSet.empty(BOOK, HotParams(twin="exact")).structures() == {"counter": "exact", "members": "exact"}


def test_the_whole_handbook_is_sent_until_enough_decisions_are_learned(tmp_path: Path) -> None:
    params = HotParams(min_decisions=8)
    stream = decisions(9)
    modes = []
    for ranges in stream:
        modes.append(hotset.select(hotset.load(tmp_path, BOOK, params), BOOK).mode)
        hotset.learn(tmp_path, BOOK, ranges, params)
    assert modes == ["warmup"] * 8 + ["hot"]
    selection = hotset.select(hotset.load(tmp_path, BOOK, params), BOOK)
    assert selection.chunk_ids == selection.hot_ids == tuple(sorted(i for i, n in cited_counts(stream).items() if n >= 2))
    assert selection.decisions == 9


def test_with_nothing_admitted_the_whole_handbook_is_still_sent(tmp_path: Path) -> None:
    params = HotParams(min_decisions=2)
    for i in range(5):  # five decisions, each resting on a chunk no other cites
        hotset.learn(tmp_path, BOOK, [(BOOK.chunks[i].first, BOOK.chunks[i].first)], params)
    selection = hotset.select(hotset.load(tmp_path, BOOK, params), BOOK)
    assert (selection.mode, selection.chunk_ids, selection.hot_ids, selection.decisions) == ("warmup", None, (), 5)


def test_the_random_null_is_seeded_and_never_larger_than_the_hot_block(tmp_path: Path) -> None:
    state = taught(tmp_path, decisions(40), HotParams(seed=5))
    hot = hotset.select(state, BOOK)
    null = hotset.select(state, BOOK, random=True)
    words = lambda ids: sum(BOOK.chunks[i].words for i in ids)  # noqa: E731
    assert (null.mode, null.hot_ids, null.decisions) == ("random", hot.hot_ids, hot.decisions)
    assert null.chunk_ids == tuple(hotset.random_chunks(BOOK, words(hot.chunk_ids), 5)) == tuple(sorted(null.chunk_ids))
    assert 0.9 * words(hot.chunk_ids) <= words(null.chunk_ids) <= words(hot.chunk_ids)
    assert null.chunk_ids != hot.chunk_ids
    assert hotset.random_chunks(BOOK, words(hot.chunk_ids), 6) != list(null.chunk_ids)
    assert hotset.random_chunks(BOOK, 0, 5) == []
    assert hotset.random_chunks(BOOK, 10**9, 5) == list(range(len(BOOK.chunks)))
    assert hotset.select(taught(tmp_path / "new", decisions(3), HotParams()), BOOK, random=True).mode == "warmup"


def test_a_state_round_trips_through_its_file(tmp_path: Path) -> None:
    for twin in ("sketch", "exact"):
        params = HotParams(twin=twin, seed=11)
        state = HotSet.empty(BOOK, params)
        for ranges in decisions(30):
            state.learn(BOOK.chunks[i].fingerprint for i in BOOK.cited(ranges))
        stored = taught(tmp_path / twin, decisions(30), params)
        assert stored.dump() == state.dump() == HotSet.load(json.loads(json.dumps(state.dump()))).dump()
        assert stored.hot(BOOK) == state.hot(BOOK) and stored.decisions == 30
        assert stored.dump()["citations"] == sum(cited_counts(decisions(30)).values())
    assert sorted(p.name for p in (tmp_path / "sketch").iterdir()) == [f"{BOOK.sha256[:16]}.json", f"{BOOK.sha256[:16]}.lock"]


def test_each_handbook_has_its_own_state(tmp_path: Path) -> None:
    other = Handbook.parse(SMALL)
    taught(tmp_path, decisions(20), HotParams())
    assert hotset.load(tmp_path, other, HotParams()).decisions == 0
    hotset.learn(tmp_path, other, [(4, 4)], HotParams())
    assert hotset.load(tmp_path, other, HotParams()).decisions == 1
    assert hotset.load(tmp_path, BOOK, HotParams()).decisions == 20
    assert hotset.state_path(tmp_path, other) != hotset.state_path(tmp_path, BOOK)


@pytest.mark.parametrize("other", [HotParams(seed=1), HotParams(twin="exact"), HotParams(min_count=3), HotParams(bloom_p=0.2), HotParams(min_decisions=2)])
def test_a_state_is_not_opened_with_other_parameters(tmp_path: Path, other: HotParams) -> None:
    taught(tmp_path, decisions(3), HotParams())
    with pytest.raises(ValueError, match="use another hot_state directory"):
        hotset.load(tmp_path, BOOK, other)
    with pytest.raises(ValueError, match="use another hot_state directory"):
        hotset.learn(tmp_path, BOOK, decisions(1)[0], other)


def test_a_state_of_another_version_is_refused(tmp_path: Path) -> None:
    taught(tmp_path, decisions(3), HotParams())
    path = hotset.state_path(tmp_path, BOOK)
    path.write_text(json.dumps({**json.loads(path.read_text()), "version": 99}))
    with pytest.raises(ValueError, match="version 99"):
        hotset.load(tmp_path, BOOK, HotParams())


@pytest.mark.parametrize(
    ("fields", "message"),
    [({"min_count": 0}, "hot_min_count"), ({"min_decisions": -1}, "hot_min_decisions"), ({"bloom_p": 0.0}, "hot_bloom_p"), ({"bloom_p": 1.0}, "hot_bloom_p"), ({"twin": "fuzzy"}, "hot_twin")],
)
def test_parameters_out_of_range_are_refused(fields: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        HotParams(**fields)


def test_the_order_of_decisions_does_not_change_what_is_learned(tmp_path: Path) -> None:
    stream = decisions(120)
    shuffled = random.Random(9).sample(stream, len(stream))
    for twin in ("sketch", "exact"):
        params = HotParams(twin=twin)
        assert taught(tmp_path / twin / "a", stream, params).dump() == taught(tmp_path / twin / "b", shuffled, params).dump()


_LEARN = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from test_hotset import BOOK, decisions
from nanoagent.plugin import hotset
directory, seed, count, twin = Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
for ranges in decisions(count, seed=seed):
    hotset.learn(directory, BOOK, ranges, hotset.HotParams(twin=twin))
"""


def _learner(directory: Path, seed: int, count: int, twin: str = "sketch", hashseed: str = "0") -> subprocess.Popen:
    args = [sys.executable, "-c", _LEARN, str(Path(__file__).parent), str(directory), str(seed), str(count), twin]
    return subprocess.Popen(args, env={**os.environ, "PYTHONHASHSEED": hashseed}, stderr=subprocess.PIPE, text=True)


def test_the_state_is_the_same_bytes_under_any_pythonhashseed(tmp_path: Path) -> None:
    digests = set()
    for hashseed in ("0", "1", "4242"):
        learner = _learner(tmp_path / hashseed, 3, 25, hashseed=hashseed)
        assert learner.wait() == 0, learner.stderr.read()
        digests.add(hashlib.sha256(hotset.state_path(tmp_path / hashseed, BOOK).read_bytes()).hexdigest())
    here = taught(tmp_path / "here", decisions(25), HotParams())
    digests.add(hashlib.sha256(hotset.state_path(tmp_path / "here", BOOK).read_bytes()).hexdigest())
    assert len(digests) == 1 and here.decisions == 25


@pytest.mark.parametrize("twin", ["sketch", "exact"])
def test_concurrent_processes_lose_no_update(tmp_path: Path, twin: str) -> None:
    learners = [_learner(tmp_path / "shared", seed, 25, twin) for seed in range(6)]
    for learner in learners:
        assert learner.wait() == 0, learner.stderr.read()
    together = [ranges for seed in range(6) for ranges in decisions(25, seed=seed)]
    shared = hotset.load(tmp_path / "shared", BOOK, HotParams(twin=twin))
    alone = taught(tmp_path / "alone", together, HotParams(twin=twin))
    assert shared.decisions == 150
    assert shared.dump()["counter"] == alone.dump()["counter"]
    assert shared.hot(BOOK) == alone.hot(BOOK)
    assert not list((tmp_path / "shared").glob("*.tmp"))


def test_citing_one_copy_of_a_repeated_passage_does_not_count_for_the_other(tmp_path: Path) -> None:
    book = Handbook.parse("See Appendix A.\n\nFly economy.\n\nSee Appendix A.\n")
    hotset.learn(tmp_path, book, [(1, 1)], HotParams())
    learned = hotset.learn(tmp_path, book, [(5, 5)], HotParams())
    assert (learned.chunk_ids, learned.admitted_ids) == ((2,), ())
    assert hotset.load(tmp_path, book, HotParams()).hot(book) == []


def test_the_exploration_coin_is_seeded_fair_and_the_same_in_every_process() -> None:
    requests = [f"request {i}" for i in range(20_000)]
    for probability in (0.05, 0.1, 0.5):
        share = sum(hotset.explores(0, request, probability) for request in requests) / len(requests)
        assert abs(share - probability) < 0.01, (probability, share)
    assert not any(hotset.explores(0, request, 0.0) for request in requests) and all(hotset.explores(0, request, 1.0) for request in requests)
    coins = [hotset.explores(0, request, 0.1) for request in requests[:500]]
    assert coins == [hotset.explores(0, request, 0.1) for request in requests[:500]] != [hotset.explores(1, request, 0.1) for request in requests[:500]]
    script = "from nanoagent.plugin import hotset; print([hotset.explores(0, f'request {i}', 0.1) for i in range(500)])"
    for hashseed in ("0", "77"):
        out = subprocess.run([sys.executable, "-c", script], env={**os.environ, "PYTHONHASHSEED": hashseed}, capture_output=True, text=True, check=True).stdout
        assert out.strip() == str(coins)


def test_an_exploring_selection_is_the_whole_handbook_only_after_the_warm_up(tmp_path: Path) -> None:
    cold = HotSet.empty(BOOK, HotParams())
    assert hotset.select(cold, BOOK, explore=True).mode == "warmup"
    warm = taught(tmp_path, decisions(20), HotParams())
    for random_null in (False, True):
        selection = hotset.select(warm, BOOK, random=random_null, explore=True)
        assert (selection.mode, selection.chunk_ids, selection.hot_ids) == ("explore", None, hotset.select(warm, BOOK).hot_ids)


def test_the_exploration_rate_adds_a_lower_bound_of_the_hot_blocks_excess_failure_and_is_clipped() -> None:
    def rate(hot: list[float], full: list[float], explore: float = 0.1, beta: float = 1.0, most: float = 0.5, min_runs: int = 20) -> float:
        return hotset.explore_rate(explore, beta, most, min_runs, {"hot": hot, "full": full})

    excess, bound = hotset.excess_failure({"hot": [40, 24], "full": [40, 8]}, 20)
    error = (0.6 * 0.4 / 40 + 0.2 * 0.8 / 40) ** 0.5
    assert (excess, bound) == (pytest.approx(0.4), pytest.approx(0.4 - hotset.ADAPT_Z * error)) and hotset.ADAPT_Z == 1.0
    assert rate([40, 24], [40, 8]) == pytest.approx(0.1 + 0.4 - error)
    assert rate([40, 24], [40, 8], beta=0.5) == pytest.approx(0.1 + 0.5 * (0.4 - error))
    assert rate([40, 10], [40, 8]) == 0.1  # 25% against 20% on 40 runs each: within one standard error, so no rise
    assert hotset.excess_failure({"hot": [40, 10], "full": [40, 8]}, 20)[1] < 0 < hotset.excess_failure({"hot": [40, 10], "full": [40, 8]}, 20)[0]
    assert rate([40, 8], [40, 24]) == 0.1  # the hot block fails less: never below the base rate
    assert rate([40, 40], [40, 0]) == 0.5 and rate([40, 40], [40, 0], most=1.0) == pytest.approx(1.0)  # clipped above
    assert rate([40, 40], [40, 0], most=0.05) == 0.1  # a cap under the base rate changes nothing
    assert rate([40, 40], [40, 0], beta=0.0) == 0.1  # off
    assert rate([19.9, 19.9], [40, 0]) == 0.1 and rate([40, 40], [19.9, 0]) == 0.1 and rate([0, 0], [0, 0]) == 0.1  # too few runs of one kind
    assert hotset.excess_failure({"hot": [19.9, 19.9], "full": [40, 0]}, 20) is None
    assert rate([20, 20], [20, 0]) == 0.5 and rate([1, 1], [1, 0], min_runs=1) == 0.5
    assert rate([40, 40], [40, 0], explore=0.0, beta=0.3) == pytest.approx(0.3)


def test_outcomes_are_decayed_counts_by_group_beside_the_decisions_and_survive_learning(tmp_path: Path) -> None:
    params, decay = HotParams(), hotset.OUTCOME_DECAY
    assert (decay, hotset.OUTCOME_WINDOW) == (0.98, 50)
    hotset.learn(tmp_path, BOOK, [(1, 1)], params)
    before = hotset.state_path(tmp_path, BOOK).read_bytes()
    assert "outcomes" not in json.loads(before)  # a state nothing was observed in is what it always was
    assert hotset.load(tmp_path, BOOK, params).outcomes == {"hot": [0, 0], "full": [0, 0]}
    for mode, failed in [("hot", True), ("hot", False), ("warmup", False), ("explore", True), ("explore", False)]:
        counted = hotset.observe(tmp_path, BOOK, params, mode, failed)
    expected = {"hot": [pytest.approx(decay + 1), pytest.approx(decay)], "full": [pytest.approx(decay**2 + decay + 1), pytest.approx(decay)]}
    assert counted == expected  # each group decays at its own outcomes only
    hotset.learn(tmp_path, BOOK, [(1, 1)], params)
    state = hotset.load(tmp_path, BOOK, params)
    assert (state.outcomes, state.decisions) == (expected, 2)
    with pytest.raises(KeyError):
        hotset.observe(tmp_path, BOOK, params, "random", True)  # the random null has no outcome group
    hotset.observe(tmp_path / "new", BOOK, params, "warmup", True)  # a first outcome starts the state
    assert (hotset.load(tmp_path / "new", BOOK, params).outcomes, hotset.load(tmp_path / "new", BOOK, params).decisions) == ({"hot": [0, 0], "full": [1, 1]}, 0)
    old = json.loads(before) | {"outcomes": {"hot": [7, 3], "full": [2, 0]}}  # whole counts, as first stored
    hotset.state_path(tmp_path / "old", BOOK).parent.mkdir()
    hotset.state_path(tmp_path / "old", BOOK).write_text(json.dumps(old))
    assert hotset.load(tmp_path / "old", BOOK, params).outcomes == {"hot": [7, 3], "full": [2, 0]}


def test_old_outcomes_are_forgotten_so_a_repaired_hot_set_lets_the_rate_fall_back(tmp_path: Path) -> None:
    params = HotParams()
    for _ in range(40):  # an early hot set that misses passages: every hot run fails
        hotset.observe(tmp_path, BOOK, params, "hot", True)
        outcomes = hotset.observe(tmp_path, BOOK, params, "explore", False)
    assert hotset.explore_rate(0.1, 1.0, 0.5, 20, outcomes) == 0.5
    assert outcomes["hot"][0] == pytest.approx((1 - 0.98**40) / 0.02) and outcomes["hot"][0] < 40  # a decayed count
    rates = []
    for _ in range(200):  # the hot set is repaired: hot runs now pass
        outcomes = hotset.observe(tmp_path, BOOK, params, "hot", False)
        rates.append(hotset.explore_rate(0.1, 1.0, 0.5, 20, outcomes))
    assert rates == sorted(rates, reverse=True) and rates[-1] == 0.1
    assert next(i for i, r in enumerate(rates) if r < 0.5) < 50 and next(i for i, r in enumerate(rates) if r < 0.3) < 100  # within a window or two
    assert outcomes["hot"][0] < hotset.OUTCOME_WINDOW and outcomes["hot"][1] / outcomes["hot"][0] < 0.02


def test_concurrent_processes_lose_no_outcome_and_no_decision(tmp_path: Path) -> None:
    script = (
        "import sys; from pathlib import Path; from nanoagent.plugin import hotset; from nanoagent.plugin.handbook import Handbook\n"
        "book = Handbook.parse(Path(sys.argv[1]).read_text())\n"
        "for i in range(40):\n"
        "    hotset.observe(Path(sys.argv[2]), book, hotset.HotParams(), 'hot' if i % 2 else 'explore', i % 2 == 1)\n"
        "    hotset.learn(Path(sys.argv[2]), book, [(1, 1)], hotset.HotParams())\n"
    )
    (tmp_path / "book.txt").write_text(handbook_text(), encoding="utf-8")
    workers = [subprocess.Popen([sys.executable, "-c", script, str(tmp_path / "book.txt"), str(tmp_path / "shared")], stderr=subprocess.PIPE, text=True) for _ in range(6)]
    for worker in workers:
        assert worker.wait() == 0, worker.stderr.read()
    state = hotset.load(tmp_path / "shared", BOOK, HotParams())
    count = pytest.approx((1 - hotset.OUTCOME_DECAY**120) / (1 - hotset.OUTCOME_DECAY))  # 120 outcomes a group, in any order
    assert state.outcomes == {"hot": [count, count], "full": [count, 0]} and state.decisions == 240
