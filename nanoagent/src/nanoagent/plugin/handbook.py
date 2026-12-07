"""A plugin's handbook: the policy text an agent may be shown, cut into line-numbered chunks.

The handbook is one text file in the plugin folder, ``src/plugin/data/policy.txt`` unless the run's
``harness.policy_file`` names another (:func:`read`). Lines are numbered from 1 as ``text.split("\\n")``
counts them, the numbers an editor shows; a CRLF or CR line end counts as one line end.

A chunk is a run of consecutive non-blank lines. Blank lines separate chunks, and a run of more than
:data:`MAX_CHUNK_WORDS` words is cut at line ends into pieces of at most that many words (one longer line
is a chunk of its own). So every non-blank line is in exactly one chunk, a chunk is the line range
``first..last``, and a cited line range maps to the chunks it overlaps (:meth:`Handbook.cited`). The rule
reads no headings, numbering or vocabulary, so it cuts any handbook the same way; the same text always
gives the same chunks. A chunk's fingerprint is a SHA-256 of its first line number and its text, equal in
every process and different for two chunks of one handbook even when their text is the same.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

DEFAULT_FILE = "src/plugin/data/policy.txt"
MAX_CHUNK_WORDS = 200


@dataclass(frozen=True)
class Chunk:
    """Lines ``first..last`` of a handbook (1-based, inclusive, none blank)."""

    first: int
    last: int
    words: int
    fingerprint: str  # 16 hex digits of the SHA-256 of ``first`` and the chunk's lines, joined by newlines


@dataclass(frozen=True)
class Handbook:
    """A handbook's text, its lines and its chunks, in order."""

    text: str
    lines: tuple[str, ...]
    chunks: tuple[Chunk, ...]
    sha256: str  # of the text's UTF-8 bytes: the handbook's identity

    @classmethod
    def parse(cls, text: str) -> Handbook:
        text = text.replace("\r\n", "\n").replace("\r", "\n")  # as a text-mode read gives it: no line keeps a \r
        lines = tuple(text.split("\n"))
        return cls(text=text, lines=lines, chunks=tuple(_chunks(lines)), sha256=hashlib.sha256(text.encode()).hexdigest())

    @property
    def words(self) -> int:
        return sum(chunk.words for chunk in self.chunks)

    def cited(self, ranges: Iterable[tuple[int, int]]) -> list[int]:
        """The indices of the chunks that share a line with one of ``ranges`` (inclusive line ranges; either
        order of ends), in handbook order. Lines outside the handbook match nothing."""
        spans = [(min(a, b), max(a, b)) for a, b in ranges]
        return [i for i, chunk in enumerate(self.chunks) if any(low <= chunk.last and chunk.first <= high for low, high in spans)]

    def show(self, chunk_ids: Iterable[int] | None = None, *, numbered: bool = False) -> str:
        """The handbook as an agent reads it: whole when ``chunk_ids`` is None, else those chunks in handbook
        order with a blank line between them. ``numbered`` starts every non-blank line with its line number
        and ``| ``, the same number whether the whole handbook or a few chunks are shown."""
        if chunk_ids is None:
            if not numbered:
                return self.text.strip()
            return "\n".join(self._line(n) if line.strip() else "" for n, line in enumerate(self.lines, 1)).strip("\n")
        chunks = [self.chunks[i] for i in sorted(set(chunk_ids))]
        shown = self._line if numbered else lambda n: self.lines[n - 1]
        return "\n\n".join("\n".join(shown(n) for n in range(chunk.first, chunk.last + 1)) for chunk in chunks)

    def _line(self, number: int) -> str:
        return f"{number}| {self.lines[number - 1]}"


def _chunks(lines: tuple[str, ...]) -> list[Chunk]:
    """The chunks of ``lines`` (see the module docstring)."""
    chunks: list[Chunk] = []
    first, words = 0, 0  # the open chunk's first line (0: none is open) and its words so far

    def close(last: int) -> None:
        nonlocal first, words
        if first:
            body = "\n".join([str(first), *lines[first - 1 : last]])
            chunks.append(Chunk(first, last, words, hashlib.sha256(body.encode()).hexdigest()[:16]))
        first, words = 0, 0

    for number, line in enumerate(lines, 1):
        count = len(line.split())
        if count == 0 or words + count > MAX_CHUNK_WORDS:
            close(number - 1)
        if count:
            first, words = first or number, words + count
    close(len(lines))
    return chunks


def read(root: Path, file: str = DEFAULT_FILE) -> Handbook:
    """The handbook of the plugin in ``root``: ``file``, a path inside the plugin folder (or an absolute one)."""
    path = root / file
    if not path.is_file():
        raise FileNotFoundError(f"harness.policy needs the plugin's handbook at {path} (harness.policy_file names it)")
    return Handbook.parse(path.read_text(encoding="utf-8"))
