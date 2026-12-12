"""Persian text normalisation and ZWNJ-aware tokenisation.

The normaliser is deliberately conservative and deterministic: it collapses
orthographic variants that carry no meaning (Arabic/Persian code points,
three digit systems, tatweel and vowel marks, inconsistent ZWNJ spacing)
and never guesses at meaning.  ``normalize`` is idempotent.

Tokenisation is ZWNJ-aware: a compound such as «کتاب‌ها» yields its parts
(«کتاب», «ها») *and* the joined form («کتابها»), so a query typed as
«کتاب ها», «کتاب‌ها» or «کتابها» all meet the same document terms.
"""

from __future__ import annotations

import re

ZWNJ = "\u200c"

# Arabic-script code points that Persian text routinely mixes up.
_CHAR_MAP = {
    "\u064a": "\u06cc",  # ي (Arabic yeh)      -> ی (Persian yeh)
    "\u0643": "\u06a9",  # ك (Arabic kaf)      -> ک (Persian kaf)
    "\u0629": "\u0647",  # ة (teh marbuta)     -> ه
    "\u0649": "\u06cc",  # ى (alef maksura)    -> ی
    "\u0623": "\u0627",  # أ                   -> ا
    "\u0625": "\u0627",  # إ                   -> ا
    "\u00a0": " ",       # non-breaking space  -> space
    "\u066c": "",        # ٬ thousands separator -> dropped
}
_TRANSLATE = {ord(k): v for k, v in _CHAR_MAP.items()}
# Persian digits ۰-۹ and Arabic-Indic digits ٠-٩ -> ASCII 0-9.
for _i in range(10):
    _TRANSLATE[0x06F0 + _i] = str(_i)
    _TRANSLATE[0x0660 + _i] = str(_i)

# Tatweel (ـ) and Arabic vowel marks / diacritics carry no lexical meaning here.
_DIACRITICS_RE = re.compile(r"[\u0640\u064b-\u0652\u0670]")
_ZWNJ_SPACING_RE = re.compile(r"[ \t]*\u200c[ \t]*")
_MULTI_ZWNJ_RE = re.compile(r"\u200c{2,}")
_SPACES_RE = re.compile(r"[ \t]+")
# Common suffix/prefix spellings written with a plain space instead of ZWNJ:
# «کتاب ها» -> «کتاب‌ها», «می شود» -> «می‌شود».
_SUFFIX_SPACE_RE = re.compile(r"(\S)[ \t]+(ها|های|هایی)(?=[\s.!؟?،؛:»)]|$)")
_PREFIX_SPACE_RE = re.compile(r"(^|[\s(«])(می|نمی)[ \t]+(?=\S)")

_TOKEN_RE = re.compile(r"[^\W_]+(?:\u200c[^\W_]+)*", re.UNICODE)

#: Small, high-frequency Persian stopword set used for retrieval only.
STOPWORDS: frozenset[str] = frozenset(
    {
        "و", "در", "به", "از", "که", "این", "آن", "را", "با", "است", "هست",
        "بود", "می", "نمی", "شود", "شد", "خواهد", "برای", "بر", "تا", "نیز",
        "هم", "یا", "اما", "اگر", "چه", "چون", "هر", "یک", "دو", "ها", "های",
        "هایی", "من", "تو", "او", "ما", "شما", "آنها", "چه‌قدر", "چقدر",
        "چگونه", "کجا", "کی", "آیا", "دارد", "دارند", "کرد", "کند", "شود",
    }
)


def normalize(text: str) -> str:
    """Return the normalised form of ``text``.

    >>> normalize("مي خواهم كتاب ها را در سال ۱۴۰۳ بخوانم")
    'می‌خواهم کتاب‌ها را در سال 1403 بخوانم'
    """
    text = text.translate(_TRANSLATE)
    text = _DIACRITICS_RE.sub("", text)
    text = _ZWNJ_SPACING_RE.sub(ZWNJ, text)
    text = _MULTI_ZWNJ_RE.sub(ZWNJ, text)
    text = _SUFFIX_SPACE_RE.sub(r"\1" + ZWNJ + r"\2", text)
    text = _PREFIX_SPACE_RE.sub(r"\1\2" + ZWNJ, text)
    text = _SPACES_RE.sub(" ", text)
    return text.strip()


def tokenize(text: str, *, remove_stopwords: bool = False) -> list[str]:
    """Split ``text`` into normalised tokens.

    ZWNJ compounds emit their parts plus the joined form, e.g.
    ``tokenize("کتاب‌ها") == ["کتاب", "ها", "کتابها"]``.  Punctuation
    (including «» ؟ ، ؛) is dropped and Latin text is lower-cased.
    """
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(normalize(text).lower()):
        if ZWNJ in raw:
            parts = raw.split(ZWNJ)
            tokens.extend(parts)
            joined = "".join(parts)
            # A compound made only of stopwords («می‌شود») adds no signal.
            if not (remove_stopwords and all(p in STOPWORDS for p in parts)):
                tokens.append(joined)
        else:
            tokens.append(raw)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens
