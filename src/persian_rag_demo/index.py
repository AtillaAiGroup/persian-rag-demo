"""Document store: index a folder of ``.txt``/``.md`` files, query it.

The index keeps the original document texts plus their chunks and can be
saved to / loaded from a single JSON file.  The BM25 structure itself is
rebuilt from the chunks on load, so the saved file stays human-inspectable.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .answer import Answer, compose_answer
from .bm25 import BM25Index, ScoredChunk
from .chunking import Chunk, chunk_text

SUPPORTED_SUFFIXES = {".txt", ".md"}
_FORMAT_VERSION = 1


class RagIndex:
    """A small collection of documents with BM25 search and grounded answers."""

    def __init__(self, *, max_chars: int = 600) -> None:
        self.max_chars = max_chars
        self.documents: dict[str, str] = {}
        self._chunks: list[Chunk] = []
        self._bm25: BM25Index | None = None  # rebuilt lazily after changes

    # -- ingestion ---------------------------------------------------------
    def add_document(self, doc_id: str, text: str) -> int:
        """Add (or replace) one document; returns its chunk count."""
        self.documents[doc_id] = text
        self._chunks = [c for c in self._chunks if c.doc_id != doc_id]
        new_chunks = chunk_text(text, doc_id=doc_id, max_chars=self.max_chars)
        self._chunks.extend(new_chunks)
        self._chunks.sort(key=lambda c: (c.doc_id, c.chunk_id))
        self._bm25 = None
        return len(new_chunks)

    def add_file(self, path: str | Path) -> int:
        """Add one ``.txt``/``.md`` file; its stem becomes the ``doc_id``."""
        path = Path(path)
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(f"unsupported file type: {path.suffix} (use .txt or .md)")
        return self.add_document(path.stem, path.read_text(encoding="utf-8"))

    def index_folder(self, folder: str | Path) -> int:
        """Index every ``.txt``/``.md`` file in ``folder``; returns doc count."""
        folder = Path(folder)
        if not folder.is_dir():
            raise NotADirectoryError(f"not a folder: {folder}")
        count = 0
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
                self.add_file(path)
                count += 1
        return count

    # -- querying ----------------------------------------------------------
    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    @property
    def bm25(self) -> BM25Index:
        if self._bm25 is None:
            self._bm25 = BM25Index(self._chunks)
        return self._bm25

    def search(self, query: str, *, top_k: int = 5) -> list[ScoredChunk]:
        return self.bm25.search(query, top_k=top_k)

    def ask(self, question: str, *, top_k: int = 5) -> Answer:
        """Answer ``question`` from the documents, or refuse (see answer.py)."""
        return compose_answer(question, self.search(question, top_k=top_k))

    def stats(self) -> dict[str, Any]:
        """Corpus statistics: documents, chunks, tokens, vocabulary."""
        chunks = self._chunks
        return {
            "documents": len(self.documents),
            "chunks": len(chunks),
            "tokens": self.bm25.total_tokens,
            "vocabulary": self.bm25.vocabulary_size,
            "avg_chunk_chars": (
                round(sum(len(c.text) for c in chunks) / len(chunks), 1) if chunks else 0.0
            ),
            "doc_ids": sorted(self.documents),
        }

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> None:
        payload = {
            "format_version": _FORMAT_VERSION,
            "max_chars": self.max_chars,
            "documents": self.documents,
            "chunks": [asdict(c) for c in self._chunks],
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "RagIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_version") != _FORMAT_VERSION:
            raise ValueError(f"unsupported index format in {path}")
        index = cls(max_chars=payload["max_chars"])
        index.documents = dict(payload["documents"])
        index._chunks = [Chunk(**c) for c in payload["chunks"]]
        return index
