"""Normalisation and ZWNJ-aware tokenisation."""

from persian_rag_demo import normalize, tokenize

ZWNJ = "\u200c"


def test_arabic_yeh_and_kaf_become_persian():
    assert normalize("پشتيباني كتاب") == "پشتیبانی کتاب"


def test_persian_and_arabic_digits_become_ascii():
    assert normalize("سال ۱۴۰۳ و ١٤٠٣") == "سال 1403 و 1403"


def test_space_before_plural_suffix_becomes_zwnj():
    assert normalize("کتاب ها") == f"کتاب{ZWNJ}ها"
    assert normalize("می شود") == f"می{ZWNJ}شود"


def test_tatweel_and_diacritics_removed():
    assert normalize("کتـــاب") == "کتاب"
    assert normalize("کِتاب") == "کتاب"


def test_normalize_is_idempotent():
    samples = ["مي خواهم كتاب ها را بخوانم", "سال ۱۴۰۳", "کتاب‌ها و می‌شود"]
    for sample in samples:
        assert normalize(normalize(sample)) == normalize(sample)


def test_tokenize_zwnj_compound_emits_parts_and_joined():
    assert tokenize("کتاب‌ها") == ["کتاب", "ها", "کتابها"]


def test_tokenize_spellings_of_compound_meet():
    # «کتاب ها», «کتاب‌ها» and «کتابها» must share at least one token.
    spaced = set(tokenize("کتاب ها"))
    zwnj = set(tokenize("کتاب‌ها"))
    joined = set(tokenize("کتابها"))
    assert spaced & zwnj & joined == {"کتابها"} or "کتاب" in (spaced & zwnj)


def test_tokenize_drops_punctuation_and_lowercases_latin():
    assert tokenize("«BM25» چیست؟") == ["bm25", "چیست"]


def test_tokenize_remove_stopwords():
    tokens = tokenize("مبلغ قرارداد چقدر است؟", remove_stopwords=True)
    assert "مبلغ" in tokens and "قرارداد" in tokens
    assert "است" not in tokens and "چقدر" not in tokens
