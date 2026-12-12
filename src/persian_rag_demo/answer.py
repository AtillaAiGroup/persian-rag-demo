"""Extractive, citation-grounded answer composition.

There is no language model in this demo.  An answer is assembled *only*
from sentences copied verbatim out of retrieved chunks, each followed by
its ``[doc:chunk]`` citation.  When the retrieved evidence is too weak —
best BM25 score below ``min_score``, or the top chunks together cover less
than ``min_coverage`` of the question's content terms — the composer
refuses with :data:`REFUSAL` instead of guessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .bm25 import ScoredChunk
from .chunking import sentence_spans
from .normalize import tokenize

#: Exact refusal sentence returned when the documents hold no answer.
REFUSAL = "در اسناد موجود پاسخی یافت نشد"

DEFAULT_MIN_SCORE = 1.0
DEFAULT_MIN_COVERAGE = 0.5
_MAX_SENTENCES = 3
# Only chunks scoring at least this fraction of the best chunk may be cited,
# so a weak tail result never pads an answer with near-irrelevant text.
_RELATIVE_FLOOR = 0.3

@dataclass(frozen=True)
class Answer:
    """A grounded answer (or a refusal) with its supporting chunks."""

    text: str
    grounded: bool
    citations: list[str] = field(default_factory=list)
    sources: list[ScoredChunk] = field(default_factory=list)


def _sentences(text: str) -> list[str]:
    return [text[start:end] for start, end in sentence_spans(text)]


def compose_answer(
    question: str,
    results: list[ScoredChunk],
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
) -> Answer:
    """Compose an extractive answer to ``question`` from ``results``.

    ``results`` should come from :meth:`BM25Index.search` (best first).
    Returns a refusal :class:`Answer` when the evidence is below threshold.
    """
    query_terms = set(tokenize(question, remove_stopwords=True))
    if not query_terms or not results or results[0].score < min_score:
        return Answer(text=REFUSAL, grounded=False)

    covered: set[str] = set()
    for result in results[:_MAX_SENTENCES]:
        covered.update(result.matched_terms)
    if len(covered & query_terms) / len(query_terms) < min_coverage:
        return Answer(text=REFUSAL, grounded=False)

    floor = max(min_score, _RELATIVE_FLOOR * results[0].score)
    picked: list[tuple[str, ScoredChunk]] = []
    covered_terms: set[str] = set()
    for result in results:
        if result.score < floor or len(picked) >= _MAX_SENTENCES:
            continue
        # Best sentence of this chunk = most distinct query terms matched.
        best_sentence, best_terms = "", set()
        for sentence in _sentences(result.chunk.text):
            terms = query_terms & set(tokenize(sentence, remove_stopwords=True))
            if len(terms) > len(best_terms):
                best_sentence, best_terms = sentence, terms
        # Greedy set cover: a further chunk is cited only when its best
        # sentence covers a query term the answer does not cover yet, so
        # citations never pad the answer with redundant passages.
        if best_terms and (not picked or best_terms - covered_terms):
            picked.append((best_sentence, result))
            covered_terms |= best_terms

    if not picked:
        return Answer(text=REFUSAL, grounded=False)

    text = " ".join(f"{sentence} {result.chunk.citation}" for sentence, result in picked)
    return Answer(
        text=text,
        grounded=True,
        citations=[result.chunk.citation for _, result in picked],
        sources=[result for _, result in picked],
    )
