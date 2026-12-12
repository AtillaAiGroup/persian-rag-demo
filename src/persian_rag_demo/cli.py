"""Command-line interface: ``atillai-rag``.

Subcommands: ``index`` a folder, ``query`` it, ``add-doc``, ``stats``,
``demo`` (bundled sample documents) and ``serve`` (web UI).

Index resolution for query/stats/serve, in order: ``--docs FOLDER`` if
given, else ``--index-file`` if given, else a saved default index file in
the current directory, else the bundled ``examples/docs`` sample folder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .answer import REFUSAL
from .index import RagIndex
from .web import serve

DEFAULT_INDEX_FILE = ".atillai-rag-index.json"

DEMO_QUESTIONS = [
    "مبلغ قرارداد نمونه چقدر است و پرداخت در چند مرحله انجام می‌شود؟",
    "آب‌وهوای سیارهٔ مریخ فردا چگونه است؟",
]


def find_examples_docs() -> Path | None:
    """Locate the bundled sample documents (repo checkout or cwd)."""
    candidates = [
        Path.cwd() / "examples" / "docs",
        Path(__file__).resolve().parents[2] / "examples" / "docs",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _load_index(args: argparse.Namespace) -> RagIndex:
    if getattr(args, "docs", None):
        index = RagIndex()
        index.index_folder(args.docs)
        return index
    index_file = getattr(args, "index_file", None)
    if index_file:
        return RagIndex.load(index_file)
    if Path(DEFAULT_INDEX_FILE).is_file():
        return RagIndex.load(DEFAULT_INDEX_FILE)
    examples = find_examples_docs()
    if examples is not None:
        index = RagIndex()
        index.index_folder(examples)
        return index
    raise SystemExit(
        "No documents found: pass --docs FOLDER, or run `atillai-rag index FOLDER` first."
    )


def _print_answer(index: RagIndex, question: str, *, top_k: int, show_chunks: bool) -> None:
    results = index.search(question, top_k=top_k)
    from .answer import compose_answer

    answer = compose_answer(question, results)
    print(f"پرسش: {question}")
    print(f"پاسخ: {answer.text}")
    if answer.grounded:
        print("منابع:")
        for result in answer.sources:
            print(f"  {result.chunk.citation}  score={result.score:.3f}")
    if show_chunks:
        print("بخش‌های بازیابی‌شده:")
        if not results:
            print("  —")
        for result in results:
            print(
                f"  {result.chunk.citation}  score={result.score:.3f}  "
                f"chars {result.chunk.start}–{result.chunk.end}"
            )
            print(f"    {result.chunk.text}")


def _cmd_index(args: argparse.Namespace) -> int:
    index = RagIndex(max_chars=args.max_chars)
    count = index.index_folder(args.folder)
    index.save(args.index_file)
    stats = index.stats()
    print(
        f"Indexed {count} document(s), {stats['chunks']} chunk(s), "
        f"{stats['vocabulary']} distinct terms -> {args.index_file}"
    )
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    index = _load_index(args)
    _print_answer(index, args.question, top_k=args.top_k, show_chunks=args.show_chunks)
    return 0


def _cmd_add_doc(args: argparse.Namespace) -> int:
    path = Path(args.index_file)
    index = RagIndex.load(path) if path.is_file() else RagIndex()
    chunks = index.add_file(args.file)
    index.save(path)
    print(f"Added {args.file} ({chunks} chunk(s)); index now holds "
          f"{index.stats()['documents']} document(s) -> {path}")
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    stats = _load_index(args).stats()
    for key in ("documents", "chunks", "tokens", "vocabulary", "avg_chunk_chars"):
        print(f"{key}: {stats[key]}")
    print("doc_ids: " + ", ".join(stats["doc_ids"]))
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    docs = args.docs or find_examples_docs()
    if docs is None:
        raise SystemExit("Sample documents not found; pass --docs FOLDER.")
    index = RagIndex()
    count = index.index_folder(docs)
    stats = index.stats()
    print(f"Demo over {count} sample document(s) in {docs} "
          f"({stats['chunks']} chunks, {stats['vocabulary']} terms)\n")
    for question in DEMO_QUESTIONS:
        _print_answer(index, question, top_k=5, show_chunks=args.show_chunks)
        print()
    print(f"(The second question is unanswerable from the documents, so the "
          f"system refuses: «{REFUSAL}»)")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    serve(_load_index(args), host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atillai-rag",
        description="Citation-grounded Persian RAG demo (BM25, no LLM). "
                    "Production hybrid RAG: https://atillai.ir",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def docs_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--docs", metavar="FOLDER",
                       help="index this folder of .txt/.md files on the fly")
        p.add_argument("--index-file", metavar="PATH",
                       help=f"saved index file (default: {DEFAULT_INDEX_FILE} if present)")

    p = sub.add_parser("index", help="index a folder of .txt/.md documents")
    p.add_argument("folder")
    p.add_argument("--index-file", default=DEFAULT_INDEX_FILE)
    p.add_argument("--max-chars", type=int, default=600, help="max chunk size (chars)")
    p.set_defaults(func=_cmd_index)

    p = sub.add_parser("query", help="ask a question; answer cites its sources")
    p.add_argument("question")
    docs_options(p)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--show-chunks", action="store_true",
                   help="also print retrieved chunks with BM25 scores")
    p.set_defaults(func=_cmd_query)

    p = sub.add_parser("add-doc", help="add one .txt/.md file to the saved index")
    p.add_argument("file")
    p.add_argument("--index-file", default=DEFAULT_INDEX_FILE)
    p.set_defaults(func=_cmd_add_doc)

    p = sub.add_parser("stats", help="show corpus statistics")
    docs_options(p)
    p.set_defaults(func=_cmd_stats)

    p = sub.add_parser("demo", help="run two canned questions over the sample docs")
    p.add_argument("--docs", metavar="FOLDER", help="sample docs folder")
    p.add_argument("--show-chunks", action="store_true")
    p.set_defaults(func=_cmd_demo)

    p = sub.add_parser("serve", help="start the Persian RTL web UI")
    docs_options(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
