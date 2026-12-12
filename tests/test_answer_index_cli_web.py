"""Grounded answers, refusal, index persistence, CLI and web UI."""

import contextlib
import io
import json
import re
import tempfile
import threading
import urllib.parse
import urllib.request
from pathlib import Path

from persian_rag_demo import REFUSAL, RagIndex
from persian_rag_demo.cli import main
from persian_rag_demo.web import make_server

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "docs"
CITATION_RE = re.compile(r"\[[A-Za-z0-9_-]+:\d+\]")


def _sample_index() -> RagIndex:
    index = RagIndex()
    index.index_folder(EXAMPLES)
    return index


def test_answerable_question_is_grounded_with_citation():
    answer = _sample_index().ask(
        "مبلغ قرارداد نمونه چقدر است و پرداخت در چند مرحله انجام می‌شود؟"
    )
    assert answer.grounded
    assert answer.citations
    assert all(c in answer.text for c in answer.citations)
    assert CITATION_RE.search(answer.text)
    assert "پانصد میلیون تومان" in answer.text


def test_answer_sentences_come_verbatim_from_chunks():
    index = _sample_index()
    answer = index.ask("مهلت پرداخت فاکتور نمونه چند روز کاری است؟")
    assert answer.grounded
    quoted = CITATION_RE.sub("", answer.text).strip()
    assert any(quoted in source.chunk.text for source in answer.sources)


def test_irrelevant_question_is_refused_exactly():
    answer = _sample_index().ask("آب‌وهوای سیارهٔ مریخ فردا چگونه است؟")
    assert not answer.grounded
    assert answer.text == REFUSAL == "در اسناد موجود پاسخی یافت نشد"
    assert answer.citations == []


def test_weak_partial_match_is_refused_by_coverage_gate():
    # Shares only «قرارداد» with the corpus; the rest is unsupported.
    answer = _sample_index().ask("قرارداد سفر فضایی به ماه و هزینهٔ موشک چقدر است؟")
    assert not answer.grounded
    assert answer.text == REFUSAL


def test_empty_index_refuses():
    assert RagIndex().ask("مبلغ قرارداد چقدر است؟").text == REFUSAL


def test_arabic_script_document_answers_persian_query():
    # support.txt is intentionally written with Arabic ي/ك.
    answer = _sample_index().ask("ساعات پشتیبانی نمونه چه زمانی است؟")
    assert answer.grounded
    assert any(c.startswith("[support:") for c in answer.citations)


def test_index_folder_counts_and_stats():
    index = _sample_index()
    stats = index.stats()
    assert stats["documents"] == 6
    assert stats["chunks"] >= 6
    assert stats["vocabulary"] > 0
    assert "contracts" in stats["doc_ids"]


def test_add_document_replaces_same_doc_id():
    index = RagIndex()
    index.add_document("d", "متن نخست دربارهٔ قرارداد است.")
    index.add_document("d", "متن دوم دربارهٔ فاکتور است.")
    assert index.stats()["documents"] == 1
    assert index.search("فاکتور")
    assert not index.search("قرارداد")


def test_save_load_roundtrip_preserves_answers():
    index = _sample_index()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "index.json"
        index.save(path)
        loaded = RagIndex.load(path)
    question = "مبلغ قرارداد نمونه چقدر است؟"
    assert loaded.ask(question).text == index.ask(question).text
    assert loaded.stats() == index.stats()


def test_cli_index_query_add_doc_stats():
    with tempfile.TemporaryDirectory() as tmp:
        index_file = str(Path(tmp) / "idx.json")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert main(["index", str(EXAMPLES), "--index-file", index_file]) == 0
            assert main(["query", "مبلغ قرارداد نمونه چقدر است؟",
                         "--index-file", index_file]) == 0
            assert main(["query", "آب‌وهوای مریخ چگونه است؟",
                         "--index-file", index_file]) == 0
            extra = Path(tmp) / "extra.txt"
            extra.write_text("سند تازه دربارهٔ گارانتی محصول است.", encoding="utf-8")
            assert main(["add-doc", str(extra), "--index-file", index_file]) == 0
            assert main(["stats", "--index-file", index_file]) == 0
        text = out.getvalue()
    assert "[contracts:" in text
    assert REFUSAL in text
    assert "documents: 7" in text


def test_cli_demo_runs_answerable_and_refusal():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert main(["demo", "--docs", str(EXAMPLES)]) == 0
    text = out.getvalue()
    assert "پانصد میلیون تومان" in text
    assert REFUSAL in text


def test_web_ui_rtl_answer_refusal_and_api():
    server = make_server(_sample_index(), host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/", timeout=5) as response:
            page = response.read().decode("utf-8")
        assert 'dir="rtl"' in page and 'lang="fa"' in page

        query = urllib.parse.quote("مبلغ قرارداد نمونه چقدر است؟")
        with urllib.request.urlopen(f"{base}/api/query?q={query}", timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
        assert payload["grounded"] is True
        assert payload["citations"]
        assert payload["sources"][0]["score"] > 0

        query = urllib.parse.quote("آب‌وهوای مریخ چگونه است؟")
        with urllib.request.urlopen(f"{base}/?q={query}", timeout=5) as response:
            page = response.read().decode("utf-8")
        assert REFUSAL in page
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
