"""Sentence-aware chunking that keeps exact character offsets.

Chunks are slices of the *original* document text, so the invariant
``chunk.text == source[chunk.start:chunk.end]`` always holds.  That makes
every citation auditable: a reader can open the source file and land on
exactly the passage the answer quoted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Sentence terminators.  A '.' only terminates when followed by whitespace
# or closing punctuation, so domains and decimals ("atillai.ir", "3.5")
# stay inside their sentence.  Newlines also end a sentence, so headings
# and list lines stay intact.
_TERMINATOR_RE = re.compile(r"[؟!]+|\.+(?=[\s»)\]]|$)|\n+")


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage of a document."""

    doc_id: str
    chunk_id: int
    text: str
    start: int  # character offset into the original document text
    end: int    # exclusive end offset

    @property
    def citation(self) -> str:
        """Citation marker used in answers, e.g. ``[contracts:1]``."""
        return f"[{self.doc_id}:{self.chunk_id}]"


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Return ``(start, end)`` spans of sentences, trimmed of whitespace.

    The terminator itself stays inside the span (except newlines).
    """
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _TERMINATOR_RE.finditer(text):
        end = match.start() if match.group().startswith("\n") else match.end()
        _append_span(spans, text, cursor, end)
        cursor = match.end()
    _append_span(spans, text, cursor, len(text))
    return spans


def _append_span(spans: list[tuple[int, int]], text: str, start: int, end: int) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        spans.append((start, end))


def _hard_split(text: str, start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    """Split an over-long span at word boundaries (last resort: mid-word)."""
    pieces: list[tuple[int, int]] = []
    cursor = start
    while end - cursor > max_chars:
        limit = cursor + max_chars
        cut = text.rfind(" ", cursor, limit)
        if cut <= cursor:  # no usable word boundary; cut at the limit
            cut = limit
        piece_end = cut
        while piece_end > cursor and text[piece_end - 1].isspace():
            piece_end -= 1
        if piece_end > cursor:
            pieces.append((cursor, piece_end))
        cursor = cut
        while cursor < end and text[cursor].isspace():
            cursor += 1
    if cursor < end:
        pieces.append((cursor, end))
    return pieces


def chunk_text(text: str, *, doc_id: str, max_chars: int = 600) -> list[Chunk]:
    """Split ``text`` into sentence-packed chunks of at most ``max_chars``.

    Sentences are packed greedily; a single sentence longer than
    ``max_chars`` is split at word boundaries.  Chunk ids are assigned in
    document order starting at 0.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")

    spans: list[tuple[int, int]] = []
    current: tuple[int, int] | None = None

    def flush() -> None:
        nonlocal current
        if current is not None:
            spans.append(current)
            current = None

    for start, end in sentence_spans(text):
        if end - start > max_chars:
            flush()
            spans.extend(_hard_split(text, start, end, max_chars))
        elif current is None:
            current = (start, end)
        elif end - current[0] <= max_chars:
            current = (current[0], end)  # extend over the gap between sentences
        else:
            flush()
            current = (start, end)
    flush()

    return [
        Chunk(doc_id=doc_id, chunk_id=i, text=text[s:e], start=s, end=e)
        for i, (s, e) in enumerate(spans)
    ]
