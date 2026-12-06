"""Two randomized summaries of a stream of strings, each beside an exact twin with the same interface.

Standard library only. Every hash is :func:`stable_hash`, a keyed BLAKE2b digest, so a structure built in
one process answers the same in any other: nothing depends on Python's ``hash()`` (``PYTHONHASHSEED``).
Each structure serialises to JSON-compatible data (``dump``) and back (``load``), so it can be kept in a
file between runs.

:class:`BloomFilter` (B. H. Bloom, CACM 1970) answers "was this item added?" in a fixed number of bits.
It has **no false negatives**: an added item is always reported. A non-member is reported with
probability about ``p`` (the false-positive rate) while at most ``capacity`` items have been added.

:class:`CountMinSketch` (G. Cormode and S. Muthukrishnan, J. Algorithms 2005) estimates how often each
item was added in a fixed ``width x depth`` table of counters. It **never undercounts**:
``estimate(x) >= count(x)`` always, and ``estimate(x) <= count(x) + epsilon * total`` with probability at
least ``1 - delta``, where ``total`` is the sum of every count added.

:class:`ExactSet` and :class:`ExactCounter` are their exact twins (a set and a dictionary: no error, memory
that grows with the stream). Running a caller on a twin shows what the sketch's error changed, if anything.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Protocol


def stable_hash(item: str, salt: str, index: int) -> int:
    """The ``index``-th 64-bit hash of ``item`` in the family ``salt`` names (equal in every process)."""
    data = f"{len(salt)}:{salt}{index}:{item}".encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big")


class Membership(Protocol):
    """A set that items are added to and tested against (:class:`BloomFilter` or :class:`ExactSet`)."""

    def add(self, item: str) -> None: ...

    def __contains__(self, item: str) -> bool: ...

    def dump(self) -> dict[str, Any]: ...


class Counter(Protocol):
    """Counts per item, with their total (:class:`CountMinSketch` or :class:`ExactCounter`)."""

    total: int

    def add(self, item: str, count: int = 1) -> None: ...

    def estimate(self, item: str) -> int: ...

    def dump(self) -> dict[str, Any]: ...


class BloomFilter:
    """Set membership in ``bits`` bits with no false negatives and a false-positive rate of about ``p``.

    For ``capacity`` items at rate ``p`` the filter has ``bits = ceil(-capacity ln p / (ln 2)^2)`` bits and
    ``hashes = round((bits / capacity) ln 2)`` hash functions, the sizes that minimise the rate. ``add``
    sets ``hashes`` bits and never clears one, so every added item is reported (no false negatives). After
    ``n`` adds a non-member is reported with probability ``(1 - e^(-hashes n / bits))^hashes``, which is
    about ``p`` at ``n = capacity`` and less before.
    """

    def __init__(self, capacity: int, p: float, salt: str) -> None:
        if capacity < 1 or not 0 < p < 1:
            raise ValueError(f"a Bloom filter needs capacity >= 1 and 0 < p < 1, not capacity={capacity}, p={p}")
        self.capacity, self.p, self.salt = capacity, p, salt
        self.bits = math.ceil(-capacity * math.log(p) / math.log(2) ** 2)
        self.hashes = max(1, round(self.bits / capacity * math.log(2)))
        self._array = bytearray((self.bits + 7) // 8)

    def _positions(self, item: str) -> list[int]:
        return [stable_hash(item, self.salt, i) % self.bits for i in range(self.hashes)]

    def add(self, item: str) -> None:
        for position in self._positions(item):
            self._array[position // 8] |= 1 << (position % 8)

    def __contains__(self, item: str) -> bool:
        return all(self._array[position // 8] >> (position % 8) & 1 for position in self._positions(item))

    def dump(self) -> dict[str, Any]:
        return {"capacity": self.capacity, "p": self.p, "salt": self.salt, "array": self._array.hex()}

    @classmethod
    def load(cls, data: dict[str, Any]) -> BloomFilter:
        loaded = cls(data["capacity"], data["p"], data["salt"])
        array = bytearray.fromhex(data["array"])
        if len(array) != len(loaded._array):
            raise ValueError(f"a Bloom filter of {loaded.bits} bits cannot hold {len(array)} stored bytes")
        loaded._array = array
        return loaded


class ExactSet:
    """Exact twin of :class:`BloomFilter`: a set (no false negatives and no false positives)."""

    def __init__(self) -> None:
        self._items: set[str] = set()

    def add(self, item: str) -> None:
        self._items.add(item)

    def __contains__(self, item: str) -> bool:
        return item in self._items

    def dump(self) -> dict[str, Any]:
        return {"items": sorted(self._items)}

    @classmethod
    def load(cls, data: dict[str, Any]) -> ExactSet:
        loaded = cls()
        loaded._items = set(data["items"])
        return loaded


class CountMinSketch:
    """Counts per item in ``width x depth`` counters, never under the true count.

    ``width = ceil(e / epsilon)`` and ``depth = ceil(ln(1 / delta))``. ``add(x, c)`` adds ``c`` to one
    counter in each row, the one row ``j``'s hash sends ``x`` to; ``estimate(x)`` is the smallest of ``x``'s
    counters. Other items only ever add to them, so ``estimate(x) >= count(x)`` always (it never
    undercounts), and ``estimate(x) <= count(x) + epsilon * total`` with probability at least
    ``1 - delta``. Counts are non-negative, and adds commute: the table depends on what was added, not on
    the order.
    """

    def __init__(self, epsilon: float, delta: float, salt: str) -> None:
        if not 0 < epsilon < 1 or not 0 < delta < 1:
            raise ValueError(f"a count-min sketch needs 0 < epsilon < 1 and 0 < delta < 1, not epsilon={epsilon}, delta={delta}")
        self.epsilon, self.delta, self.salt = epsilon, delta, salt
        self.width = math.ceil(math.e / epsilon)
        self.depth = math.ceil(math.log(1 / delta))
        self.total = 0
        self._rows = [[0] * self.width for _ in range(self.depth)]

    def _columns(self, item: str) -> list[int]:
        return [stable_hash(item, self.salt, j) % self.width for j in range(self.depth)]

    def add(self, item: str, count: int = 1) -> None:
        if count < 0:
            raise ValueError(f"a count-min sketch takes non-negative counts, not {count}")
        self.total += count
        for row, column in zip(self._rows, self._columns(item)):
            row[column] += count

    def estimate(self, item: str) -> int:
        return min(row[column] for row, column in zip(self._rows, self._columns(item)))

    def dump(self) -> dict[str, Any]:
        """The parameters, the total and the non-zero counters as ``[row, column, count]`` (most are zero)."""
        cells = [[j, column, count] for j, row in enumerate(self._rows) for column, count in enumerate(row) if count]
        return {"epsilon": self.epsilon, "delta": self.delta, "salt": self.salt, "total": self.total, "cells": cells}

    @classmethod
    def load(cls, data: dict[str, Any]) -> CountMinSketch:
        loaded = cls(data["epsilon"], data["delta"], data["salt"])
        loaded.total = data["total"]
        for j, column, count in data["cells"]:
            loaded._rows[j][column] = count
        return loaded


class ExactCounter:
    """Exact twin of :class:`CountMinSketch`: a dictionary of counts (``estimate(x) = count(x)``)."""

    def __init__(self) -> None:
        self.total = 0
        self._counts: dict[str, int] = {}

    def add(self, item: str, count: int = 1) -> None:
        if count < 0:
            raise ValueError(f"a counter takes non-negative counts, not {count}")
        self.total += count
        self._counts[item] = self._counts.get(item, 0) + count

    def estimate(self, item: str) -> int:
        return self._counts.get(item, 0)

    def dump(self) -> dict[str, Any]:
        return {"total": self.total, "counts": dict(sorted(self._counts.items()))}

    @classmethod
    def load(cls, data: dict[str, Any]) -> ExactCounter:
        loaded = cls()
        loaded.total, loaded._counts = data["total"], dict(data["counts"])
        return loaded
