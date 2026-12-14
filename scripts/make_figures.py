#!/usr/bin/env python3
"""Regenerate docs/assets/{results,architecture}.svg from a real demo run.

Stdlib only, like the package itself. Scores, citations and corpus counts
are read from indexing ``examples/docs`` and asking the two canned demo
questions at generation time — the same run as ``atillai-rag demo``.
Run from the repository root:

    python scripts/make_figures.py
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persian_rag_demo.answer import DEFAULT_MIN_SCORE, REFUSAL  # noqa: E402
from persian_rag_demo.cli import DEMO_QUESTIONS  # noqa: E402
from persian_rag_demo.index import RagIndex  # noqa: E402

# Night-library palette: deep indigo ground, cyan retrieval glow, amber
# for the refusal path. Deliberately unlike the other AtillAI samples.
BG, PANEL, INK, MUTED = "#14102E", "#1E1845", "#EDEAFF", "#9A92C7"
CYAN, AMBER, PINK, RULE = "#38E1C6", "#FFB84D", "#FF6E9A", "#332A63"
SANS = "Helvetica, Arial, sans-serif"
MONO = "'DejaVu Sans Mono', Consolas, monospace"
W, H = 1240, 800


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def text(x, y, s, size=15, fill=INK, font=SANS, weight=400, anchor="start",
         spacing=None):
    ls = f' letter-spacing="{spacing}"' if spacing else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" '
            f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}"{ls}>{esc(s)}</text>')


def demo_index() -> RagIndex:
    index = RagIndex()
    index.index_folder(ROOT / "examples" / "docs")
    return index


def results_svg() -> str:
    index = demo_index()
    stats = index.stats()
    q1, q2 = DEMO_QUESTIONS
    results = index.search(q1, top_k=5)
    answer = index.ask(q1, top_k=5)
    refusal = index.ask(q2, top_k=5)
    assert answer.grounded and not refusal.grounded

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" role="img">',
           "<title>Persian RAG demo: BM25 scores, grounded answer and "
           "explicit refusal</title>",
           f'<rect width="{W}" height="{H}" fill="{BG}"/>']
    # Faint starfield of index dots.
    for i in range(90):
        cx = (i * 137) % W
        cy = (i * 89) % 210
        out.append(f'<circle cx="{cx}" cy="{cy}" r="1.6" fill="{RULE}"/>')
    out.append(text(64, 72, "PERSIAN-RAG-DEMO · REAL DEMO OUTPUT", 14, CYAN,
                    SANS, 700, spacing=2.5))
    out.append(text(64, 126, "Cited, or it refuses.", 48, INK, SANS, 700))
    out.append(text(64, 160,
                    "BM25 from scratch over the bundled sample documents. "
                    "No LLM, no embeddings — answers are sentences copied "
                    "verbatim from retrieved chunks.", 16, MUTED))
    chips = [f"{stats['documents']} documents", f"{stats['chunks']} chunks",
             f"{stats['tokens']} tokens",
             f"{stats['vocabulary']} distinct terms",
             f"avg chunk {stats['avg_chunk_chars']:.0f} chars"]
    cx = 64
    for chip in chips:
        wch = 30 + len(chip) * 8.6
        out.append(f'<rect x="{cx}" y="182" width="{wch:.0f}" height="34" '
                   f'rx="17" fill="{PANEL}" stroke="{RULE}"/>')
        out.append(text(cx + wch / 2, 204, chip, 14.5, INK, MONO, 400,
                        anchor="middle"))
        cx += wch + 14

    # ---- Q1: BM25 bars ----------------------------------------------------
    out.append(f'<rect x="64" y="244" width="712" height="392" rx="14" '
               f'fill="{PANEL}" stroke="{RULE}"/>')
    out.append(text(92, 284, "Q1 · ANSWERABLE", 13, CYAN, SANS, 700,
                    spacing=2))
    out.append(text(748, 286, q1, 17, INK, SANS, 600, anchor="end"))
    out.append(text(92, 314, "“How much is the sample contract, and in how "
                             "many instalments is it paid?”", 14.5, MUTED))
    best = results[0].score
    floor = max(DEFAULT_MIN_SCORE, 0.3 * best)
    bx0, bx1 = 268, 622
    scale = (bx1 - bx0) / (best * 1.12)
    by = 344
    for res in results:
        cited = res.chunk.citation in answer.citations
        colour = CYAN if cited else RULE
        out.append(text(92, by + 5, res.chunk.citation, 15,
                        INK if cited else MUTED, MONO, 700 if cited else 400))
        out.append(f'<rect x="{bx0}" y="{by-13}" width="{bx1-bx0}" '
                   f'height="20" rx="4" fill="{BG}"/>')
        out.append(f'<rect x="{bx0}" y="{by-13}" '
                   f'width="{res.score*scale:.1f}" height="20" rx="4" '
                   f'fill="{colour}"/>')
        out.append(text(bx0 + res.score * scale + 10, by + 5,
                        f"{res.score:.3f}", 14.5, INK, MONO, 700))
        if cited:
            out.append(text(748, by + 5, "CITED ✓", 12.5, CYAN, SANS, 700,
                            anchor="end", spacing=1))
        by += 42
    for value, label, colour, anchor, dx in (
            (DEFAULT_MIN_SCORE, f"min {DEFAULT_MIN_SCORE:.1f}", AMBER,
             "end", -6),
            (floor, f"citation floor 0.3×best = {floor:.2f}", PINK,
             "start", 6)):
        fx = bx0 + value * scale
        out.append(f'<line x1="{fx:.1f}" y1="326" x2="{fx:.1f}" y2="528" '
                   f'stroke="{colour}" stroke-dasharray="4 4"/>')
        out.append(text(fx + dx, 548, label, 12.5, colour, MONO,
                        anchor=anchor))
    words = answer.text.split()
    half = (len(words) + 1) // 2
    for j, line in enumerate((" ".join(words[:half]),
                              " ".join(words[half:]))):
        out.append(text(748, 584 + 26 * j, line, 16, INK, SANS, 600,
                        anchor="end"))

    # ---- Q2: refusal ------------------------------------------------------
    out.append(f'<rect x="804" y="244" width="372" height="392" rx="14" '
               f'fill="{PANEL}" stroke="{AMBER}" stroke-width="1.5"/>')
    out.append(text(832, 284, "Q2 · UNANSWERABLE", 13, AMBER, SANS, 700,
                    spacing=2))
    out.append(text(1148, 322, q2, 17, INK, SANS, 600, anchor="end"))
    out.append(text(832, 352, "“What is the weather on Mars", 14.5, MUTED))
    out.append(text(832, 374, "tomorrow?” — nothing in the", 14.5, MUTED))
    out.append(text(832, 396, "documents covers it.", 14.5, MUTED))
    out.append(text(990, 478, "0", 84, AMBER, SANS, 700, anchor="middle"))
    out.append(text(990, 512, "chunks retrieved", 15, MUTED,
                    anchor="middle"))
    out.append(f'<line x1="832" y1="540" x2="1148" y2="540" stroke="{RULE}"/>')
    out.append(text(1148, 578, REFUSAL, 19, AMBER, SANS, 700, anchor="end"))
    out.append(text(832, 612, "explicit refusal — never a guess", 14.5,
                    MUTED))

    out.append(text(64, 692,
                    "Why only [contracts:0] is cited: a further chunk is "
                    "quoted only when its best sentence covers a query term "
                    "the answer does not cover yet (greedy set cover) — "
                    "citations never pad.", 14.5, MUTED))
    out.append(text(64, 722,
                    "Chunk offsets are exact: chunk.text == "
                    "source[start:end], so every citation is verifiable in "
                    "the original file.", 14.5, MUTED))
    out.append(text(64, H - 40,
                    "Source: atillai-rag demo over examples/docs, rerun by "
                    "scripts/make_figures.py · sample documents only; "
                    "production hybrid RAG lives at atillai.ir.", 13.5, MUTED))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def architecture_svg() -> str:
    h = 640
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" '
           f'viewBox="0 0 {W} {h}" role="img">',
           "<title>Architecture: Persian normalisation, BM25 retrieval, "
           "citation-grounded extractive answers</title>",
           f'<rect width="{W}" height="{h}" fill="{BG}"/>',
           text(64, 72, "PERSIAN-RAG-DEMO · ARCHITECTURE", 14, CYAN, SANS,
                700, spacing=2.5),
           text(64, 126, "Right to left, end to end.", 44, INK, SANS, 700),
           text(64, 160, "The pipeline reads in Persian direction: documents "
                          "enter at the right, the cited answer leaves at "
                          "the left.", 16, MUTED)]
    # RTL flow: first stage rightmost.
    steps = [
        ("اسناد", "Documents", "examples/docs · .txt/.md",
         ["Your Persian (or mixed)", "documents, kept verbatim", "for offset verification."]),
        ("بخش‌بندی", "Chunking", "chunking.py",
         ["Sentences packed to ≤600", "chars; start/end offsets", "into the source kept."]),
        ("نرمال‌سازی", "Normalise + tokenise", "normalize.py",
         ["ي/ك → ی/ک, three digit", "systems unified, ZWNJ-", "aware tokenisation."]),
        ("بازیابی", "BM25 index", "bm25.py · k1=1.5, b=0.75",
         ["From scratch, stdlib only;", "non-negative Robertson", "idf; matched terms kept."]),
        ("پاسخ مستند", "Grounded answer", "answer.py",
         ["Verbatim sentences with", "[doc:chunk] citations —", "or an explicit refusal."]),
    ]
    card_w, gap, cy, card_h = 204, 23, 212, 262
    for i, (fa, title, module, lines) in enumerate(steps):
        cx = W - 64 - card_w - i * (card_w + gap)
        accent = CYAN if i < len(steps) - 1 else AMBER
        out.append(f'<rect x="{cx}" y="{cy}" width="{card_w}" '
                   f'height="{card_h}" rx="14" fill="{PANEL}" '
                   f'stroke="{RULE}"/>')
        out.append(f'<rect x="{cx}" y="{cy}" width="{card_w}" height="8" '
                   f'rx="4" fill="{accent}"/>')
        out.append(text(cx + card_w - 18, cy + 58, fa, 24, accent, SANS, 700,
                        anchor="end"))
        out.append(text(cx + 18, cy + 96, title, 17, INK, SANS, 700))
        out.append(text(cx + 18, cy + 122, module, 12.5, MUTED, MONO))
        for j, line in enumerate(lines):
            out.append(text(cx + 18, cy + 154 + 22 * j, line, 13.5, MUTED))
        if i < len(steps) - 1:
            out.append(text(cx - gap / 2, cy + card_h / 2 + 8, "‹", 30,
                            CYAN, SANS, 700, anchor="middle"))
    out.append(text(64, 540,
                    "Refusal rule: best BM25 score < 1.0, or top chunks cover "
                    "< 50% of the question's content terms → "
                    f"«{REFUSAL}»", 15.5, INK))
    out.append(text(64, 572,
                    "Zero dependencies · Python 3.10+ · CLI: atillai-rag "
                    "index|query|demo|serve · Persian RTL web UI",
                    14, MUTED, MONO))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> int:
    assets = ROOT / "docs" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "results.svg").write_text(results_svg(), encoding="utf-8")
    (assets / "architecture.svg").write_text(architecture_svg(),
                                            encoding="utf-8")
    index = demo_index()
    stats = index.stats()
    top = index.search(DEMO_QUESTIONS[0], top_k=5)
    print(f"wrote {assets}/results.svg and architecture.svg")
    print(f"stats={stats}")
    print("q1 scores=" + ", ".join(
        f"{r.chunk.citation} {r.score:.3f}" for r in top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
