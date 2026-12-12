"""persian-rag-demo — citation-grounded Persian RAG demo by AtillAI.

BM25 retrieval from scratch, Persian normalisation, extractive answers with
``[doc:chunk]`` citations, and an explicit refusal when the documents hold
no answer.  No LLM and no embeddings in this demo; the production hybrid
RAG system lives at https://atillai.ir
"""

from .answer import REFUSAL, Answer, compose_answer
from .bm25 import BM25Index, ScoredChunk
from .chunking import Chunk, chunk_text
from .index import RagIndex
from .normalize import normalize, tokenize

__version__ = "0.1.0"

__all__ = [
    "REFUSAL",
    "Answer",
    "BM25Index",
    "Chunk",
    "RagIndex",
    "ScoredChunk",
    "__version__",
    "chunk_text",
    "compose_answer",
    "normalize",
    "tokenize",
]
