"""The handbook and its line-numbered chunks (nanoagent.plugin.handbook)."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from nanoagent.plugin import handbook as handbooks
from nanoagent.plugin.handbook import DEFAULT_FILE, MAX_CHUNK_WORDS, Handbook

SMALL = """Acme Travel Policy

1. Air travel
Book the lowest logical economy fare.
Business class needs a vice president's approval.


2. Lodging
The nightly cap is $250 in major cities.
"""


def handbook_text(sections: int = 60, seed: int = 7) -> str:
    """A handbook of the shape real ones have: a title, numbered sections with a heading, paragraphs of a few
    lines, bullet lists, and now and then a long unbroken block. The same arguments give the same text."""
    rng = random.Random(seed)
    nouns = ["traveller", "manager", "fare", "booking", "approval", "receipt", "carrier", "itinerary", "class", "agency"]
    verbs = ["must book", "may claim", "shall record", "cannot approve", "should confirm", "needs"]

    def sentence() -> str:
        return f"The {rng.choice(nouns)} {rng.choice(verbs)} the {rng.choice(nouns)} within {rng.randint(1, 30)} days."

    out = ["Example Organisation Travel Handbook", ""]
    for number in range(1, sections + 1):
        out += [f"{number}. {rng.choice(nouns).title()} rules", ""]
        for _ in range(rng.randint(1, 3)):
            out += [" ".join(sentence() for _ in range(rng.randint(1, 3))) for _ in range(rng.randint(1, 4))]
            out.append("")
        if number % 7 == 0:
            out += [f"- {sentence()}" for _ in range(40)] + [""]
    return "\n".join(out)


def test_chunks_are_runs_of_lines_between_blank_lines() -> None:
    book = Handbook.parse(SMALL)
    assert [(c.first, c.last, c.words) for c in book.chunks] == [(1, 1, 3), (3, 5, 16), (8, 9, 10)]
    assert book.words == 29 == len(SMALL.split())
    assert len({c.fingerprint for c in book.chunks}) == 3 and all(len(c.fingerprint) == 16 for c in book.chunks)


def test_every_non_blank_line_is_in_exactly_one_chunk_of_bounded_size() -> None:
    book = Handbook.parse(handbook_text())
    covered = [n for chunk in book.chunks for n in range(chunk.first, chunk.last + 1)]
    assert covered == [n for n, line in enumerate(book.lines, 1) if line.strip()]
    assert all(chunk.words <= MAX_CHUNK_WORDS for chunk in book.chunks)
    assert max(chunk.words for chunk in book.chunks) > MAX_CHUNK_WORDS // 2  # the long lists were cut, not left whole
    assert len(book.chunks) > 150


def test_a_long_run_is_cut_at_line_ends_and_a_longer_line_stands_alone() -> None:
    line = " ".join(["word"] * 90)
    book = Handbook.parse("\n".join([line] * 5))
    assert [(c.first, c.last, c.words) for c in book.chunks] == [(1, 2, 180), (3, 4, 180), (5, 5, 90)]
    giant = " ".join(["word"] * (MAX_CHUNK_WORDS + 50))
    assert [(c.first, c.last) for c in Handbook.parse(f"short line\n{giant}\nshort line").chunks] == [(1, 1), (2, 2), (3, 3)]


def test_the_same_text_gives_the_same_chunks_and_another_text_another_identity() -> None:
    assert Handbook.parse(handbook_text()) == Handbook.parse(handbook_text())
    assert Handbook.parse(SMALL).sha256 != Handbook.parse(SMALL + "One more rule.\n").sha256
    assert Handbook.parse("").chunks == () and Handbook.parse("\n\n  \n").chunks == ()


def test_two_chunks_with_the_same_text_are_different_chunks() -> None:
    book = Handbook.parse("See Appendix A.\n\nFly economy.\n\nSee Appendix A.\n")
    assert len({chunk.fingerprint for chunk in book.chunks}) == 3


def test_cited_line_ranges_map_to_the_chunks_they_touch() -> None:
    book = Handbook.parse(SMALL)
    assert book.cited([(4, 4)]) == [1]
    assert book.cited([(5, 8)]) == [1, 2]  # across the blank lines between two chunks
    assert book.cited([(9, 8), (1, 1)]) == [0, 2]  # either order of ends; the result is in handbook order
    assert book.cited([(6, 7)]) == []  # blank lines only
    assert book.cited([(0, 0), (500, 900)]) == [] and book.cited([]) == []
    assert book.cited([(1, 10_000)]) == [0, 1, 2]


def test_the_whole_handbook_is_shown_as_written_or_with_line_numbers() -> None:
    book = Handbook.parse(SMALL)
    assert book.show() == SMALL.strip()
    numbered = book.show(numbered=True).split("\n")
    assert numbered[:4] == ["1| Acme Travel Policy", "", "3| 1. Air travel", "4| Book the lowest logical economy fare."]
    assert numbered[-1] == "9| The nightly cap is $250 in major cities."


def test_chosen_chunks_are_shown_in_handbook_order_with_the_same_line_numbers() -> None:
    book = Handbook.parse(SMALL)
    assert book.show([2, 0, 2]) == "Acme Travel Policy\n\n2. Lodging\nThe nightly cap is $250 in major cities."
    assert book.show([2, 0], numbered=True) == "1| Acme Travel Policy\n\n8| 2. Lodging\n9| The nightly cap is $250 in major cities."
    assert set(book.show([1], numbered=True).split("\n")) <= set(book.show(numbered=True).split("\n"))
    assert book.show([]) == ""


def test_the_handbook_is_read_from_the_plugin_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="harness.policy_file"):
        handbooks.read(tmp_path)
    (tmp_path / "src/plugin/data").mkdir(parents=True)
    (tmp_path / DEFAULT_FILE).write_text(SMALL, encoding="utf-8")
    (tmp_path / "other.txt").write_text("Another handbook.\n", encoding="utf-8")
    assert handbooks.read(tmp_path) == Handbook.parse(SMALL)
    assert handbooks.read(tmp_path, "other.txt").text == "Another handbook.\n"


def test_crlf_line_ends_give_the_same_handbook() -> None:
    unix = Handbook.parse(handbook_text())
    for end in ("\r\n", "\r"):
        other = Handbook.parse(handbook_text().replace("\n", end))
        assert (other.lines, other.chunks, other.sha256) == (unix.lines, unix.chunks, unix.sha256)
        assert other.show(numbered=True) == unix.show(numbered=True) and "\r" not in other.show([0, 1])
