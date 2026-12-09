"""Shorten a policy handbook before it goes into the system prompt, without rewording it.

A flight-booking skill carries a travel handbook of up to 11,000 words, most of it about hotels, meals and
expense reports. :func:`compress` splits the handbook into paragraph-sized units and keeps each unit verbatim or
drops it whole; a run of dropped units becomes one marker line. No word inside a kept unit is ever deleted.

The decision is made per handbook, never per request, so every case of a task gets the same text and a
provider's prompt cache can hold it. Mode ``bloom`` decides with four Bloom filters over fixed vocabularies and
one Count-Min Sketch per handbook:

- **AP** (air travel and price words) and **V** (who travels, prior approval): a unit that hits either is kept.
- **R** (words of the reasons a booking is refused) votes to keep, **N** (non-air expense words) votes to drop.
  Each distinct term votes with weight ``ln(units / df)``, where ``df``, the number of units containing the
  term, is read from the Count-Min Sketch. A unit is dropped only when N outweighs R; ties keep.

The filters' one-sided error is on the safe side for three of the four: a false positive in AP, V or R keeps
text. Only a false positive in N can drop a unit, and the sketch never undercounts, so it can only shrink a
weight. The sketches are the fixed-memory form of the rule, and the rule is what saves the words: exact sets and
exact counts (:func:`term_sets`, :func:`exact_counts`) select nearly the same units.

Mode ``air`` is the naive contrast, keeping only units that name air travel. ``full`` sends the handbook as it
is and ``none`` sends nothing. A handbook under :data:`SMALL_HANDBOOK_WORDS` words, or one whose kept units
exceed :data:`MAX_KEPT_SHARE` of its words, is sent whole in every mode but ``none``.

Standard library only, and no import from the rest of NanoAgent.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Callable, Container, Iterable
from dataclasses import dataclass

MODES = ("full", "bloom", "air", "none")

SEED = 580
FALSE_POSITIVE_RATE = 1e-4
SMALL_HANDBOOK_WORDS = 3500
MAX_KEPT_SHARE = 0.90
# A block of more than MAX_UNIT_WORDS words is split; a fragment under MIN_UNIT_WORDS joins the unit after it.
MAX_UNIT_WORDS = 120
MIN_UNIT_WORDS = 12

# What a flight booking is made of. "business" and "first" are left out: every handbook uses them in general
# text ("business purpose", "first day"), where they would protect everything.
AIR = """air airfare airline aircraft airplane airport flight flights fly flying flown fare fares ticket tickets
ticketed coach economy cabin class seat seats upgrade upgraded upgradeable itinerary itineraries carrier carriers
charter chartered layover layovers nonstop connecting connection stopover plane planes aviation"""
# How the fare is chosen: a fare rule need not name the plane ("the most economical means of travel").
PRICE = "lowest cheapest economical inexpensive cost-effective"
# The vocabulary of the reasons a booking is refused, by reason.
REASONS = {
    "approval": """approve approved approval approvals approver authorize authorized authorization prior pre-approved
        preapproved exception exceptions exemption eligible eligibility ineligible""",
    "who": """spouse spouses companion companions family dependent dependents child children guest guests student
        students contractor contractors consultant consultants volunteer volunteers nonemployee nonemployees
        applicant applicants candidate candidates vacation""",
    "how_often": "frequency once twice monthly weekly month months week weeks visit visits home residence",
    "where": """destination destinations international foreign abroad overseas country countries territory
        territories continental contiguous prohibited restricted warning warnings risk sanctioned distance radius
        miles""",
    "funding": "federal grant grants sponsor sponsored funds funded funding",
    "medical": "medical disability disabilities ada accommodation weight pounds",
    "group": "group together",
}
# Who travels and prior approval: these always protect a unit, whatever else it talks about.
VETO = REASONS["who"] + " authorized authorization approval approved prior"
# Expense categories that are not air travel.
NONAIR = """hotel hotels lodging motel room rooms meal meals breakfast lunch dinner diem per-diem mileage vehicle
vehicles car cars rental rent gasoline gas fuel parking toll tolls taxi taxis uber lyft rideshare shuttle tip tips
gratuity gratuities laundry entertainment alcohol alcoholic gift gifts phone telephone internet wifi registration
conference fee fees receipt receipts reimbursement reimbursed expense expenses report card cards cash advance
advances incidental incidentals relocation moving tax taxes insurance"""

_SUFFIXES = ("ations", "ation", "ings", "ing", "ied", "ies", "ed", "es", "s")
_WORD = re.compile(r"[a-z0-9]+")
# A bullet line: a dash, star, bullet character (U+F0B7 is what Word's Symbol bullet becomes in extracted text) or
# "o", or a short number or letter label such as "1.", "a)" or "(iv)".
_BULLET = re.compile(r"^\s*(?:[-*\u2022\u25e6\u25aa\u25cf\uf0b7o]|\d{1,2}[.)]|[a-zA-Z][.)]|\(\w{1,3}\))\s+")


def stem(word: str) -> str:
    """A light suffix stemmer: flights -> flight, approved and approve -> approv; a number stays as it is."""
    if word.isdigit():
        return word
    for suffix in _SUFFIXES:
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            word = word[: -len(suffix)]
            break
    if len(word) > 5 and word.endswith("e"):
        word = word[:-1]
    return word


def terms(text: str) -> set[str]:
    """The distinct stems of ``text``: NFKC, lowercase, runs of letters and digits, single letters dropped."""
    text = unicodedata.normalize("NFKC", text).lower()
    return {stem(word) for word in _WORD.findall(text) if len(word) > 1 or word.isdigit()}


def vocabulary(words: str) -> set[str]:
    """The stems of a vocabulary written as above; a hyphenated entry gives each of its parts."""
    return {stem(part) for part in _WORD.findall(words)}


class Bloom:
    """A Bloom filter of strings: ``m`` bits and ``k`` keyed BLAKE2b hashes, sized for its items at rate ``p``.

    ``m = ceil(-n ln p / (ln 2)^2)`` and ``k = round(m / n * ln 2)``. Membership has no false negatives. The
    hashes are keyed by :data:`SEED` and ``name``, so a filter is the same in every process.
    """

    def __init__(self, items: Iterable[str], p: float = FALSE_POSITIVE_RATE, name: str = "") -> None:
        items = sorted(set(items))
        count = max(1, len(items))
        self.m = math.ceil(-count * math.log(p) / math.log(2) ** 2)
        self.k = max(1, round(self.m / count * math.log(2)))
        self._keys = [f"{SEED}:{name}:{i}".encode() for i in range(self.k)]
        self._bits = bytearray((self.m + 7) // 8)
        for item in items:
            for position in self._positions(item):
                self._bits[position >> 3] |= 1 << (position & 7)

    def _positions(self, item: str) -> Iterable[int]:
        for key in self._keys:
            yield int.from_bytes(hashlib.blake2b(item.encode(), digest_size=8, key=key).digest(), "little") % self.m

    def __contains__(self, item: str) -> bool:
        return all(self._bits[position >> 3] >> (position & 7) & 1 for position in self._positions(item))


class CountMin:
    """A Count-Min Sketch with conservative update: ``ceil(e / eps)`` counters wide, ``ceil(ln 1/delta)`` rows deep.

    A count is never under the truth, and with probability ``1 - delta`` it is over by at most ``eps`` times
    the number of additions.
    """

    def __init__(self, eps: float = 1e-3, delta: float = 0.01) -> None:
        self.width = math.ceil(math.e / eps)
        self.depth = math.ceil(math.log(1 / delta))
        self._keys = [f"cms:{SEED}:{i}".encode() for i in range(self.depth)]
        self._rows = [[0] * self.width for _ in range(self.depth)]

    def _cells(self, item: str) -> list[tuple[int, int]]:
        return [
            (row, int.from_bytes(hashlib.blake2b(item.encode(), digest_size=8, key=key).digest(), "little") % self.width)
            for row, key in enumerate(self._keys)
        ]

    def add(self, item: str) -> None:
        cells = self._cells(item)
        count = min(self._rows[row][column] for row, column in cells) + 1
        for row, column in cells:
            self._rows[row][column] = max(self._rows[row][column], count)

    def __getitem__(self, item: str) -> int:
        return min(self._rows[row][column] for row, column in self._cells(item))


@dataclass(frozen=True)
class Filters:
    """The term sets the rule consults. Each needs only ``in``: a :class:`Bloom`, or a plain set as its exact twin."""

    air: Container[str]
    air_price: Container[str]
    veto: Container[str]
    reasons: Container[str]
    nonair: Container[str]


def term_sets() -> Filters:
    """The vocabularies as exact sets. A term belongs to one voting side only: air and price over reasons over expenses."""
    air, price, veto, nonair = vocabulary(AIR), vocabulary(PRICE), vocabulary(VETO), vocabulary(NONAIR)
    reasons = vocabulary(" ".join(REASONS.values()))
    return Filters(air, air | price, veto, reasons - air - price, nonair - air - reasons)


def bloom_filters(p: float = FALSE_POSITIVE_RATE) -> Filters:
    """The same vocabularies as Bloom filters at false-positive rate ``p``."""
    exact = term_sets()
    return Filters(Bloom(exact.air, p, "A"), Bloom(exact.air_price, p, "AP"), Bloom(exact.veto, p, "V"), Bloom(exact.reasons, p, "R"), Bloom(exact.nonair, p, "N"))


FILTERS = bloom_filters()


def sketched_counts(unit_terms: list[set[str]]) -> Callable[[str], int]:
    """How many units hold a term, read from a Count-Min Sketch of this handbook."""
    sketch = CountMin()
    for unit in unit_terms:
        for term in unit:
            sketch.add(term)
    return sketch.__getitem__


def exact_counts(unit_terms: list[set[str]]) -> Callable[[str], int]:
    """The exact twin of :func:`sketched_counts`."""
    counts: dict[str, int] = {}
    for unit in unit_terms:
        for term in unit:
            counts[term] = counts.get(term, 0) + 1
    return lambda term: counts.get(term, 0)


def is_heading(line: str) -> bool:
    """A short line that starts no sentence part and no bullet: at most 8 words, no closing ``.``, ``,`` or ``;``."""
    line = line.strip()
    return 0 < len(line.split()) <= 8 and not line.endswith((".", ",", ";")) and not _BULLET.match(line) and not line[0].islower()


def _words(lines: list[str], first: int, last: int) -> int:
    return sum(len(lines[n - 1].split()) for n in range(first, last + 1))


def split_units(lines: list[str]) -> list[tuple[int, int]]:
    """The handbook's units, each ``(first, last)`` in 1-based line numbers.

    A unit is a block of lines between blank lines. A block over :data:`MAX_UNIT_WORDS` words is cut before a
    bullet or heading line, and after a line that ends a sentence (once the piece has 40 words) or a lead-in
    ending in ``:``. A fragment under :data:`MIN_UNIT_WORDS` words joins the unit after it, so a heading stays
    with the text it heads.
    """
    blocks: list[list[int]] = []
    block: list[int] = []
    for number, line in enumerate(lines, 1):
        if line.strip():
            block.append(number)
        elif block:
            blocks.append(block)
            block = []
    if block:
        blocks.append(block)

    pieces: list[tuple[int, int]] = []
    for block in blocks:
        if _words(lines, block[0], block[-1]) <= MAX_UNIT_WORDS:
            pieces.append((block[0], block[-1]))
            continue
        start, words = None, 0
        for number in block:
            line = lines[number - 1]
            if start is not None and words >= MIN_UNIT_WORDS and (_BULLET.match(line) or is_heading(line)):
                pieces.append((start, number - 1))
                start, words = None, 0
            if start is None:
                start = number
            words += len(line.split())
            end = line.rstrip()
            if words >= MIN_UNIT_WORDS and (end.endswith(":") or (words >= 40 and end.endswith((".", ";")))):
                pieces.append((start, number))
                start, words = None, 0
        if start is not None:
            pieces.append((start, block[-1]))

    units: list[tuple[int, int]] = []
    carried = None
    for first, last in pieces:
        first = first if carried is None else carried
        carried = first if _words(lines, first, last) < MIN_UNIT_WORDS else None
        if carried is None:
            units.append((first, last))
    if carried is not None:  # a short tail has no unit after it: it joins the one before
        units = [*units[:-1], (units[-1][0], len(lines))] if units else [(carried, len(lines))]
    return units


def select(
    lines: list[str],
    units: list[tuple[int, int]],
    mode: str,
    filters: Filters = FILTERS,
    counts: Callable[[list[set[str]]], Callable[[str], int]] = sketched_counts,
) -> set[int]:
    """The indexes of the units mode ``bloom`` or ``air`` keeps.

    ``filters`` and ``counts`` default to the sketches; their exact twins (:func:`term_sets`,
    :func:`exact_counts`) give the rule without them.
    """
    texts = [" ".join(lines[n - 1].strip() for n in range(first, last + 1)) for first, last in units]
    unit_terms = [terms(text) for text in texts]
    if mode == "air":
        keep = {i for i, unit in enumerate(unit_terms) if any(term in filters.air for term in unit)}
    elif mode == "bloom":
        frequency = counts(unit_terms)
        keep = set()
        for i, unit in enumerate(unit_terms):
            if any(term in filters.air_price or term in filters.veto for term in unit):
                keep.add(i)
                continue
            weight = {term: math.log(len(units) / max(1, frequency(term))) for term in unit}
            score = sum(weight[term] for term in unit if term in filters.reasons) - sum(weight[term] for term in unit if term in filters.nonair)
            if score >= 0:
                keep.add(i)
    else:
        raise ValueError(f"no units to select in mode {mode!r}")
    if not units:
        return keep

    # Closure, so that what is kept still reads: the title block (it often states the handbook's scope), every
    # short heading, the lead-ins ("...:") before a kept unit, and a lead-in together with its bullets.
    def lead_in(i: int) -> bool:
        return texts[i].rstrip().endswith(":")

    keep.add(0)
    for i in sorted(keep):
        before = i - 1
        while before >= 0 and before not in keep and lead_in(before):
            keep.add(before)
            before -= 1
    keep.update(i for i, text in enumerate(texts) if len(text.split()) <= MIN_UNIT_WORDS and is_heading(text))
    i = 0
    while i < len(units):
        end = i + 1
        if lead_in(i):
            while end < len(units) and _BULLET.match(lines[units[end][0] - 1]):
                end += 1
            if end > i + 1 and any(member in keep for member in range(i, end)):
                keep.update(range(i, end))
        i = end
    return keep


def render(lines: list[str], units: list[tuple[int, int]], keep: set[int]) -> tuple[str, int]:
    """The kept units verbatim and in order, each run of dropped units as one marker line; and the marker count."""
    parts: list[str] = []
    markers = 0
    dropped: list[str] = []

    def close_run() -> None:
        nonlocal markers
        if dropped:
            words = " ".join(dropped).split()
            parts.append(f'[... {len(words)} words omitted, beginning: "{" ".join(words[:6])}" ...]')
            markers += 1
            dropped.clear()

    for i, (first, last) in enumerate(units):
        if i in keep:
            close_run()
            parts.append("\n".join(lines[first - 1 : last]))
        else:
            dropped.append(" ".join(line.strip() for line in lines[first - 1 : last]))
    close_run()
    return "\n\n".join(parts), markers


@dataclass(frozen=True)
class Compressed:
    """What :func:`compress` made of a handbook.

    ``sent`` says how the text came about: ``full`` or ``none`` as asked, ``small`` or ``low_saving`` when a
    handbook was sent whole in mode ``bloom`` or ``air``, and otherwise ``compressed``.
    """

    text: str
    mode: str
    sent: str
    words_in: int
    words_sent: int
    units: int
    kept_units: int
    markers: int

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


def compress(text: str, mode: str) -> Compressed:
    """The handbook ``text`` as mode ``mode`` sends it. The same text always gives the same bytes."""
    if mode not in MODES:
        raise ValueError(f"no handbook mode {mode!r}: one of {', '.join(MODES)}")
    words = len(text.split())
    if mode == "none":
        return Compressed("", mode, "none", words, 0, 0, 0, 0)

    def whole(sent: str) -> Compressed:
        return Compressed(text, mode, sent, words, words, 0, 0, 0)

    if mode == "full":
        return whole("full")
    if words < SMALL_HANDBOOK_WORDS:
        return whole("small")
    lines = text.splitlines()
    units = split_units(lines)
    keep = select(lines, units, mode)
    if sum(_words(lines, *units[i]) for i in keep) > MAX_KEPT_SHARE * words:
        return whole("low_saving")
    out, markers = render(lines, units, keep)
    return Compressed(out, mode, "compressed", words, len(out.split()), len(units), len(keep), markers)
