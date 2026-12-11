from __future__ import annotations

import math

import pytest

from nanoagent.handbook import compress as cp

AIR = "Employees must book the lowest logical coach airfare for every flight and may not upgrade the cabin at company expense."
SPOUSE = "A spouse or companion may accompany the employee only when the Vice President has agreed in writing before the trip begins."
SANCTIONED = "Travel to a sanctioned country is prohibited, and a trip to any restricted destination abroad needs a written exception."
HOTEL = "Hotel rooms are booked at the standard rate, and the hotel bill, meals, parking, laundry and tips are itemized on the expense report with every receipt."
MIXED = "Meals and lodging on international trips follow the per diem table, and hotel receipts are attached to the expense report."
NEUTRAL = "This document replaces every earlier edition, and questions about its wording go to the office named on the last page."


def handbook(*paragraphs: str, filler: int = 400) -> str:
    """A handbook: a title, ``paragraphs``, then ``filler`` distinct neutral paragraphs."""
    padding = [f"Section {n} of this document explains how the office files paperwork {n} and who answers questions about it." for n in range(filler)]
    return "\n\n".join(["Travel Policy Handbook\nApplies to every employee of the company and its divisions.", *paragraphs, *padding]) + "\n"


def test_stem_and_terms() -> None:
    assert [cp.stem(w) for w in ("flights", "approved", "approve", "authorization", "eligible", "2024", "gas")] == ["flight", "approv", "approv", "authoriz", "eligibl", "2024", "gas"]
    assert cp.terms("The Employee’s FLIGHTS, a per-diem & 3 nights") == {"the", "employe", "flight", "per", "diem", "3", "night"}
    assert cp.vocabulary("cost-effective pre-approved") == {"cost", "effectiv", "pre", "approv"}


def test_bloom_has_no_false_negatives_and_is_sized_for_its_rate() -> None:
    items = [f"term{i}" for i in range(200)]
    bloom = cp.Bloom(items, 1e-4, "t")
    assert all(item in bloom for item in items)
    assert bloom.m == math.ceil(-200 * math.log(1e-4) / math.log(2) ** 2) and bloom.k == 13
    others = [f"other{i}" for i in range(20000)]
    assert sum(other in bloom for other in others) <= 10  # 2 expected at 1e-4
    assert cp.Bloom(items, 1e-4, "t")._bits == bloom._bits and cp.Bloom(items, 1e-4, "u")._bits != bloom._bits


def test_count_min_never_undercounts() -> None:
    sketch = cp.CountMin(eps=0.05, delta=0.01)  # narrow on purpose, so cells collide
    truth = {f"t{i}": 1 + i % 7 for i in range(500)}
    for term, count in truth.items():
        for _ in range(count):
            sketch.add(term)
    assert (sketch.width, sketch.depth) == (55, 5)
    assert all(sketch[term] >= count for term, count in truth.items())
    wide = cp.CountMin()
    for term, count in truth.items():
        for _ in range(count):
            wide.add(term)
    assert (wide.width, wide.depth) == (2719, 5) and all(wide[term] == count for term, count in truth.items())


def test_the_shipped_filters_hold_their_vocabularies() -> None:
    exact = cp.term_sets()
    assert (len(exact.air_price), len(exact.veto), len(exact.reasons), len(exact.nonair)) == (37, 20, 70, 57)
    assert (cp.FILTERS.air_price.m, cp.FILTERS.reasons.m, cp.FILTERS.nonair.m, cp.FILTERS.air_price.k) == (710, 1342, 1093, 13)
    for name in ("air", "air_price", "veto", "reasons", "nonair"):
        assert all(term in getattr(cp.FILTERS, name) for term in getattr(exact, name))
    # A term votes on one side only.
    assert not exact.reasons & exact.air_price and not exact.nonair & (exact.air_price | exact.reasons)


def test_units_split_long_blocks_and_join_headings() -> None:
    sentence = "The traveler files the form with the office before the end of the month following the trip."  # 17 words
    lines = ["Air Travel", "", "Booking", *[sentence] * 10, "", "- " + sentence, "- " + sentence, "", "Tail"]
    units = cp.split_units(lines)
    assert units[0] == (1, 6)  # two headings, each under 12 words, join the first piece of the long block (cut at 40 words)
    assert all(sum(len(lines[n - 1].split()) for n in range(a, b + 1)) <= cp.MAX_UNIT_WORDS for a, b in units)
    assert units[-1][1] == len(lines)  # the short tail joins the unit before it
    assert [n for a, b in units for n in range(a, b + 1) if lines[n - 1].strip()] == [n for n, line in enumerate(lines, 1) if line.strip()]


def test_bloom_mode_keeps_air_and_who_and_reasons_and_drops_expenses() -> None:
    made = cp.compress(handbook(AIR, HOTEL, SPOUSE, SANCTIONED, HOTEL.replace("Hotel rooms", "Motel rooms"), NEUTRAL, MIXED, filler=600), "bloom")
    assert made.sent == "compressed" and HOTEL not in made.text and AIR in made.text  # no minimum saving: two paragraphs go

    text = handbook(AIR, SPOUSE, SANCTIONED, NEUTRAL, MIXED, *[f"{HOTEL} Rule {n}." for n in range(120)], filler=150)
    made = cp.compress(text, "bloom")
    assert made.sent == "compressed" and made.mode == "bloom"
    for kept in (AIR, SPOUSE, SANCTIONED, NEUTRAL, "Travel Policy Handbook"):
        assert kept in made.text
    assert "Hotel rooms" not in made.text.replace('beginning: "Hotel rooms', "")
    # MIXED: "international" is rarer here than its expense words are common, yet three expense terms outweigh it.
    assert MIXED not in made.text
    assert made.markers == 1 and '[... ' in made.text and 'words omitted, beginning: "Meals and lodging on international trips" ...]' in made.text
    assert made.words_in == len(text.split()) and made.words_sent == len(made.text.split()) < 0.9 * made.words_in
    assert made.kept_units < made.units


def test_a_kept_unit_is_verbatim_and_the_text_is_the_same_every_time() -> None:
    text = handbook(AIR, *[f"{HOTEL} Rule {n}." for n in range(120)], "  Indented:   spacing\tstays  as written, with the cheapest fare.", filler=150)
    first, second = cp.compress(text, "bloom"), cp.compress(text, "bloom")
    assert first.text == second.text and first.sha256 == second.sha256 and len(first.sha256) == 64
    assert "  Indented:   spacing\tstays  as written, with the cheapest fare." in first.text
    source = set(text.splitlines())
    assert all(line in source or line.startswith("[... ") for line in first.text.splitlines())


def test_air_mode_keeps_only_units_that_name_air_travel() -> None:
    text = handbook(AIR, SPOUSE, SANCTIONED, *[f"{HOTEL} Rule {n}." for n in range(120)], filler=150)
    made = cp.compress(text, "air")
    assert made.sent == "compressed" and AIR in made.text and "Travel Policy Handbook" in made.text
    assert SPOUSE not in made.text and SANCTIONED not in made.text
    assert made.words_sent < cp.compress(text, "bloom").words_sent


def test_a_lead_in_stays_with_its_bullets() -> None:
    bullets = "\n\n".join(f"- {HOTEL} Item {n}." for n in range(3)) + f"\n\n- {AIR}"
    text = handbook("The following rules apply to every trip the company pays for, without exception:\n\n" + bullets, *[f"{HOTEL} Rule {n}." for n in range(120)], filler=150)
    made = cp.compress(text, "bloom")
    assert "The following rules apply" in made.text and all(f"Item {n}." in made.text for n in range(3)) and "Rule 7." not in made.text


def test_small_handbooks_full_and_none() -> None:
    small = handbook(AIR, HOTEL, filler=10)
    for mode in ("bloom", "air"):  # no minimum size: a short handbook is compressed too
        made = cp.compress(small, mode)
        assert made.sent == "compressed" and AIR in made.text and HOTEL not in made.text and made.words_sent < made.words_in
    only_air = handbook(AIR, filler=10)
    assert cp.compress(only_air, "bloom").sent == "all_kept" and cp.compress(only_air, "bloom").text == only_air
    large = handbook(AIR, *[f"{HOTEL} Rule {n}." for n in range(120)], filler=150)
    assert cp.compress(large, "full").text == large and cp.compress(large, "full").sent == "full"
    nothing = cp.compress(large, "none")
    assert (nothing.text, nothing.sent, nothing.words_sent) == ("", "none", 0) and nothing.words_in == len(large.split())
    with pytest.raises(ValueError, match="no handbook mode 'zip'"):
        cp.compress(large, "zip")


def test_exact_twins_select_the_same_units_here() -> None:
    lines = handbook(AIR, SPOUSE, SANCTIONED, MIXED, *[f"{HOTEL} Rule {n}." for n in range(120)], filler=150).splitlines()
    units = cp.split_units(lines)
    assert cp.select(lines, units, "bloom") == cp.select(lines, units, "bloom", cp.term_sets(), cp.exact_counts)
