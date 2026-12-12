"""BM25 retrieval implemented from scratch (standard library only).

Okapi BM25 with the non-negative Robertson idf::

    idf(t)   = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))
    score(q) = sum over query terms t of
               idf(t) * f(t) * (k1 + 1) / (f(t) + k1 * (1 - b + b * dl / avgdl))

where ``N`` is the number of chunks, ``n_t`` the number of chunks containing
``t``, ``f(t)`` its frequency in the chunk, ``dl`` the chunk length in
tokens and ``avgdl`` the mean chunk length.  Defaults are the usual
``k1 = 1.5`` and ``b = 0.75``.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .chunking import Chunk
from .normalize import tokenize


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk plus its BM25 score and the query terms it matched."""

    chunk: Chunk
    score: float
    matched_terms: tuple[str, ...]


class BM25Index:
    """In-memory BM25 index over a fixed list of chunks."""

    def __init__(self, chunks: list[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._term_freqs: list[Counter[str]] = [
            Counter(tokenize(chunk.text, remove_stopwords=True)) for chunk in self.chunks
        ]
        self._doc_lengths = [sum(tf.values()) for tf in self._term_freqs]
        self._avgdl = (
            sum(self._doc_lengths) / len(self._doc_lengths) if self._doc_lengths else 0.0
        )
        doc_freq: Counter[str] = Counter()
        for tf in self._term_freqs:
            doc_freq.update(tf.keys())
        self._doc_freq = doc_freq
        n = len(self.chunks)
        self._idf = {
            term: math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    @property
    def vocabulary_size(self) -> int:
        return len(self._doc_freq)

    @property
    def total_tokens(self) -> int:
        return sum(self._doc_lengths)

    def idf(self, term: str) -> float:
        """Inverse document frequency of a (normalised) term; 0 if unseen."""
        return self._idf.get(term, 0.0)

    def search(self, query: str, *, top_k: int = 5) -> list[ScoredChunk]:
        """Return the ``top_k`` chunks with positive BM25 score, best first.

        Ties break deterministically by ``(doc_id, chunk_id)`` so results
        are reproducible across runs.
        """
        if top_k < 1 or not self.chunks or self._avgdl == 0:
            return []
        # Distinct query terms, order preserved: repeating a word in the
        # question should not inflate its weight.
        query_terms = list(dict.fromkeys(tokenize(query, remove_stopwords=True)))
        if not query_terms:
            return []

        results: list[ScoredChunk] = []
        for chunk, tf, dl in zip(self.chunks, self._term_freqs, self._doc_lengths):
            score = 0.0
            matched: list[str] = []
            length_norm = 1.0 - self.b + self.b * (dl / self._avgdl)
            for term in query_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                matched.append(term)
                score += self._idf[term] * (freq * (self.k1 + 1.0)) / (
                    freq + self.k1 * length_norm
                )
            if score > 0:
                results.append(ScoredChunk(chunk, score, tuple(matched)))

        results.sort(key=lambda r: (-r.score, r.chunk.doc_id, r.chunk.chunk_id))
        return results[:top_k]
