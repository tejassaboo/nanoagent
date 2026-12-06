"""The randomized structures and their exact twins (nanoagent.plugin.sketches): each guarantee, the sizing
formulas, serialisation, and hashing that does not depend on the process."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys

import pytest

from nanoagent.plugin.sketches import BloomFilter, CountMinSketch, ExactCounter, ExactSet, stable_hash


def test_the_hash_is_the_same_in_every_process() -> None:
    assert stable_hash("passage", "salt", 0) == 0x7218D12E03360620
    assert len({stable_hash("passage", "salt", i) for i in range(8)} | {stable_hash("passage", "other", 0)}) == 9
    script = "from nanoagent.plugin.sketches import stable_hash; print(stable_hash('passage', 'salt', 0))"
    seen = {
        subprocess.run([sys.executable, "-c", script], env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True).stdout
        for seed in ("0", "1", "random")
    }
    assert seen == {f"{0x7218D12E03360620}\n"}


def test_a_salt_and_an_item_cannot_be_confused() -> None:
    assert stable_hash("b", "a1", 0) != stable_hash("1b", "a", 0)
    assert stable_hash("x", "s", 1) != stable_hash("x", "s1", 0)


@pytest.mark.parametrize("n", [1, 10, 1000])
def test_a_bloom_filter_has_no_false_negatives(n: int) -> None:
    bloom = BloomFilter(n, 0.01, f"t{n}")
    items = [f"item{i}" for i in range(2 * n)]  # twice its capacity: the rate degrades, the guarantee does not
    for item in items:
        bloom.add(item)
    assert all(item in bloom for item in items)


@pytest.mark.parametrize("p", [0.1, 0.01])
def test_a_bloom_filter_at_capacity_reports_non_members_at_about_p(p: float) -> None:
    bloom = BloomFilter(2000, p, "fpr")
    for i in range(2000):
        bloom.add(f"in{i}")
    rate = sum(f"out{i}" in bloom for i in range(50_000)) / 50_000
    assert abs(rate - p) < 0.5 * p, (p, rate)


def test_bloom_sizing_follows_the_formula() -> None:
    bloom = BloomFilter(100, 0.01, "s")
    assert bloom.bits == math.ceil(-100 * math.log(0.01) / math.log(2) ** 2) == 959
    assert bloom.hashes == round(959 / 100 * math.log(2)) == 7
    assert "anything" not in bloom


@pytest.mark.parametrize(("capacity", "p"), [(0, 0.01), (10, 0.0), (10, 1.0)])
def test_a_bloom_filter_refuses_sizes_it_cannot_have(capacity: int, p: float) -> None:
    with pytest.raises(ValueError, match="capacity >= 1 and 0 < p < 1"):
        BloomFilter(capacity, p, "s")


def test_count_min_never_undercounts_and_keeps_the_epsilon_bound() -> None:
    rng = random.Random(1)
    sketch, exact = CountMinSketch(0.01, 0.01, "t"), ExactCounter()
    for _ in range(20_000):
        item = f"w{int(rng.paretovariate(1.2))}"
        sketch.add(item)
        exact.add(item)
    items = [f"w{i}" for i in range(1, 3000) if exact.estimate(f"w{i}")]
    over = [sketch.estimate(item) - exact.estimate(item) for item in items]
    assert sketch.total == exact.total == 20_000
    assert min(over) >= 0
    assert sum(o > 0.01 * sketch.total for o in over) / len(over) <= 0.01
    assert sketch.estimate("never added") >= 0


def test_count_min_shape_follows_the_formula() -> None:
    sketch = CountMinSketch(0.01, 0.01, "s")
    assert (sketch.width, sketch.depth) == (math.ceil(math.e / 0.01), math.ceil(math.log(100))) == (272, 5)
    assert (CountMinSketch(0.001, 0.05, "s").width, CountMinSketch(0.001, 0.05, "s").depth) == (2719, 3)


def test_count_min_adds_commute_and_take_counts() -> None:
    items = [f"i{n % 17}" for n in range(200)]
    forward, backward, weighted = CountMinSketch(0.05, 0.05, "c"), CountMinSketch(0.05, 0.05, "c"), CountMinSketch(0.05, 0.05, "c")
    for item in items:
        forward.add(item)
    for item in reversed(items):
        backward.add(item)
    for item in sorted(set(items)):
        weighted.add(item, items.count(item))
    assert forward.dump() == backward.dump() == weighted.dump()
    with pytest.raises(ValueError, match="non-negative"):
        forward.add("x", -1)


def test_the_exact_twins_have_no_error() -> None:
    members, counter = ExactSet(), ExactCounter()
    members.add("a")
    counter.add("a")
    counter.add("a", 2)
    assert "a" in members and "b" not in members
    assert (counter.estimate("a"), counter.estimate("b"), counter.total) == (3, 0, 3)


@pytest.mark.parametrize("make", [lambda: BloomFilter(50, 0.01, "d"), ExactSet, lambda: CountMinSketch(0.01, 0.01, "d"), ExactCounter], ids=["bloom", "set", "count_min", "counter"])
def test_a_structure_survives_json(make) -> None:
    structure = make()
    for i in range(40):
        structure.add(f"item{i % 13}")
    stored = json.loads(json.dumps(structure.dump()))
    loaded = type(structure).load(stored)
    assert loaded.dump() == structure.dump()
    probes = [f"item{i}" for i in range(30)]
    if hasattr(structure, "estimate"):
        assert [loaded.estimate(p) for p in probes] == [structure.estimate(p) for p in probes] and loaded.total == structure.total
    else:
        assert [p in loaded for p in probes] == [p in structure for p in probes]


def test_a_bloom_filter_refuses_stored_bits_of_another_size() -> None:
    stored = BloomFilter(50, 0.01, "d").dump()
    with pytest.raises(ValueError, match="cannot hold"):
        BloomFilter.load({**stored, "array": "00"})
