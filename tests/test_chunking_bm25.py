"""Chunk offsets and from-scratch BM25 ranking."""

from persian_rag_demo import BM25Index, RagIndex, chunk_text

TEXT = (
    "قرارداد نمونه میان کارفرما و پیمانکار تنظیم شده است. "
    "مبلغ قرارداد پانصد میلیون تومان است و پرداخت در سه مرحله انجام می‌شود. "
    "مدت اجرای قرارداد شش ماه است."
)


def test_chunk_offsets_slice_the_original_text():
    source = TEXT + "\n" + TEXT
    for chunk in chunk_text(source, doc_id="doc", max_chars=120):
        assert chunk.text == source[chunk.start : chunk.end]
        assert chunk.end - chunk.start <= 120


def test_chunk_ids_and_citation_format():
    chunks = chunk_text(TEXT, doc_id="contracts", max_chars=60)
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))
    assert chunks[0].citation == "[contracts:0]"


def test_chunking_keeps_domain_inside_sentence():
    chunks = chunk_text("برای اطلاعات بیشتر به atillai.ir مراجعه کنید.", doc_id="d")
    assert len(chunks) == 1
    assert "atillai.ir" in chunks[0].text


def test_chunking_empty_text_yields_no_chunks():
    assert chunk_text("", doc_id="d") == []
    assert chunk_text("   \n  ", doc_id="d") == []


def test_chunking_long_sentence_hard_split_keeps_offsets():
    source = "واژه " * 200
    chunks = chunk_text(source.strip(), doc_id="d", max_chars=100)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text == source.strip()[chunk.start : chunk.end]
        assert len(chunk.text) <= 100


def _index() -> RagIndex:
    index = RagIndex()
    index.add_document("contracts", TEXT)
    index.add_document(
        "invoices",
        "فاکتور فروش پس از تحویل هر مرحله صادر می‌شود. مهلت پرداخت فاکتور چهارده روز است.",
    )
    index.add_document(
        "statistics",
        "میانه در برابر داده‌های پرت مقاوم‌تر از میانگین است. انحراف معیار پراکندگی را نشان می‌دهد.",
    )
    return index


def test_bm25_ranks_relevant_document_first():
    results = _index().search("مبلغ قرارداد و پرداخت آن")
    assert results
    assert results[0].chunk.doc_id == "contracts"
    assert results[0].score > 0
    assert "قرارداد" in results[0].matched_terms


def test_bm25_rare_term_beats_common_term():
    index = RagIndex()
    index.add_document("a", "سامانه سامانه سامانه گزارش گزارش")
    index.add_document("b", "سامانه فاکتور")
    index.add_document("c", "سامانه گزارش")
    assert index.bm25.idf("فاکتور") > index.bm25.idf("سامانه")
    assert index.search("فاکتور")[0].chunk.doc_id == "b"


def test_bm25_no_match_returns_empty():
    assert _index().search("آب‌وهوای مریخ") == []


def test_bm25_respects_top_k_and_is_deterministic():
    index = _index()
    first = index.search("پرداخت مرحله قرارداد فاکتور", top_k=2)
    second = index.search("پرداخت مرحله قرارداد فاکتور", top_k=2)
    assert len(first) == 2
    assert [(r.chunk.citation, r.score) for r in first] == [
        (r.chunk.citation, r.score) for r in second
    ]


def test_bm25_digit_normalisation_matches_across_digit_systems():
    index = RagIndex()
    index.add_document("d", "قرارداد در سال ۱۴۰۳ امضا شد و تا سال ۱۴۰۴ معتبر است.")
    assert index.search("قرارداد سال 1403")
    assert isinstance(index.bm25, BM25Index)
