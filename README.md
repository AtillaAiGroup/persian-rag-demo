# Persian RAG Demo — دموی پرسش‌وپاسخ اسنادی فارسی

![Real demo output: BM25 scores with citation, and explicit refusal on an unanswerable question](docs/assets/results.svg)

![Architecture: Persian normalisation, BM25 retrieval, citation-grounded answers](docs/assets/architecture.svg)

**دموی کوچک و شفاف RAG فارسی: بازیابی BM25 از صفر، نرمال‌سازی فارسی، و پاسخ
استخراجیِ مستند به منبع با ارجاع `[doc:chunk]` — یا خودداری صریح از پاسخ
وقتی سند کافی نیست.**

*A small, transparent Persian RAG demo: BM25 retrieval from scratch, Persian
normalisation, and extractive answers grounded in retrieved chunks with
`[doc:chunk]` citations — or an explicit refusal when the evidence is not
there.*

[![CI](https://github.com/AtillaAiGroup/persian-rag-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/AtillaAiGroup/persian-rag-demo/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![AtillAI](https://img.shields.io/badge/by-AtillAI-orange)](https://atillai.ir)

---

## فارسی

### دامنهٔ صادقانهٔ این دمو

این مخزن یک **دموی آموزشی** است، نه سامانهٔ تولیدی:

- **مدل زبانی (LLM) و امبدینگ در این دمو نیست.** پاسخ، جمله‌های عیناً
  کپی‌شده از بخش‌های بازیابی‌شده است؛ هیچ متنی تولید یا بازنویسی نمی‌شود.
- بازیابی فقط **واژگانی (BM25)** است؛ هم‌معنایی و بازنویسی معنایی پرسش
  پوشش داده نمی‌شود.
- اسناد داخل `examples/docs/` **دادهٔ نمونه**‌اند (خدمات، قرارداد، فاکتور،
  آمار، پشتیبانی، راهنمای سامانه) و هیچ عدد یا ادعای واقعی در آن‌ها نیست.
- سامانهٔ تولیدی آتیلا از RAG ترکیبی (واژگانی + معنایی) و مدل زبانی
  استفاده می‌کند: **[atillai.ir](https://atillai.ir)**

### چطور کار می‌کند؟

```text
اسناد .txt/.md ──► بخش‌بندی جمله‌ای (با آفست دقیق در متن اصلی)
                        │
پرسش ──► نرمال‌سازی فارسی ──► BM25 ──► بهترین بخش‌ها + امتیاز
                        │
                        ▼
        پاسخ استخراجی با ارجاع [doc:chunk]
        یا خودداری: «در اسناد موجود پاسخی یافت نشد»
```

1. **نرمال‌سازی فارسی** (`normalize.py`): ی/ک عربی به فارسی، هر سه نظام
   رقم (۰۱۲، ٠١٢، 012) به رقم لاتین، حذف کشیدگی و اعراب، و یکدست‌سازی
   نیم‌فاصله («کتاب ها» ← «کتاب‌ها»، «می شود» ← «می‌شود»). توکن‌سازی
   نیم‌فاصله‌آگاه است: «کتاب‌ها» هم اجزا («کتاب»، «ها») و هم شکل چسبیده
   («کتابها») را تولید می‌کند تا هر سه املای رایج به هم برسند.
2. **بخش‌بندی** (`chunking.py`): جمله‌ها تا سقف ۶۰۰ نویسه کنار هم چیده
   می‌شوند و آفست شروع/پایان هر بخش در متن اصلی نگه داشته می‌شود؛ یعنی
   همیشه `chunk.text == source[chunk.start:chunk.end]` و هر ارجاع قابل
   راستی‌آزمایی در فایل اصلی است. نقطهٔ داخل دامنه و عدد اعشاری
   (`atillai.ir`، `3.5`) جمله را نمی‌شکند.
3. **BM25 از صفر** (`bm25.py`): فقط کتابخانهٔ استاندارد، با
   `k1=1.5` و `b=0.75` و idf نامنفی رابرتسون:
   `idf(t) = ln(1 + (N − n_t + 0.5) / (n_t + 0.5))`.
4. **پاسخ مستند** (`answer.py`): از هر بخش بازیابی‌شده بهترین جمله
   (بیشترین واژهٔ مشترک با پرسش) انتخاب می‌شود؛ بخش بعدی فقط وقتی ارجاع
   می‌گیرد که واژهٔ تازه‌ای از پرسش را پوشش دهد. اگر بهترین امتیاز BM25
   کمتر از آستانه باشد یا بخش‌های برتر کمتر از نیمی از واژه‌های محتوایی
   پرسش را پوشش دهند، پاسخ دقیقاً این است:
   **«در اسناد موجود پاسخی یافت نشد»** — حدس زده نمی‌شود.

### نصب و اجرا

پایتون ۳٫۱۰+ و **بدون هیچ وابستگی اجرایی**:

```bash
git clone https://github.com/AtillaAiGroup/persian-rag-demo.git
cd persian-rag-demo
pip install -e .          # دستور atillai-rag را نصب می‌کند
# یا بدون نصب:
PYTHONPATH=src python -m persian_rag_demo demo
```

### مثال

```bash
atillai-rag demo
```

```text
پرسش: مبلغ قرارداد نمونه چقدر است و پرداخت در چند مرحله انجام می‌شود؟
پاسخ: مبلغ قرارداد نمونه پانصد میلیون تومان است و پرداخت آن در سه مرحله انجام می‌شود. [contracts:0]
منابع:
  [contracts:0]  score=9.623

پرسش: آب‌وهوای سیارهٔ مریخ فردا چگونه است؟
پاسخ: در اسناد موجود پاسخی یافت نشد
```

نکتهٔ جالب: سند `support.txt` عمداً با حروف عربی ي/ك نوشته شده، اما پرسش
فارسی به آن می‌رسد:

```bash
atillai-rag query "ساعات پشتیبانی نمونه چه زمانی است؟" --show-chunks
# پاسخ: ساعات پشتيباني نمونه از شنبه تا چهارشنبه، ساعت ۹ تا ۱۷ است. [support:0]
```

### دستورها

| دستور | کار |
|---|---|
| `atillai-rag index FOLDER` | نمایه‌سازی پوشه‌ای از فایل‌های `.txt`/`.md` و ذخیرهٔ نمایه |
| `atillai-rag query "پرسش"` | پاسخ مستند یا خودداری (`--show-chunks` برای دیدن بخش‌ها و امتیازها) |
| `atillai-rag add-doc FILE` | افزودن یک سند به نمایهٔ ذخیره‌شده |
| `atillai-rag stats` | آمار پیکره: اسناد، بخش‌ها، توکن‌ها، واژگان |
| `atillai-rag demo` | دو پرسش آماده روی اسناد نمونه (یکی پاسخ‌پذیر، یکی خودداری) |
| `atillai-rag serve` | رابط وب فارسی راست‌چین روی `http://127.0.0.1:8000` |

بدون `--docs` و بدون نمایهٔ ذخیره‌شده، دستورها روی اسناد نمونهٔ
`examples/docs/` کار می‌کنند. رابط وب فقط با `http.server` کتابخانهٔ
استاندارد ساخته شده (سفید/نارنجی، راست‌چین، بدون جاوااسکریپت) و
`/api/query?q=...` همان نتیجه را JSON برمی‌گرداند.

### استفاده به‌عنوان کتابخانه

```python
from persian_rag_demo import RagIndex

index = RagIndex()
index.index_folder("examples/docs")
answer = index.ask("مبلغ قرارداد نمونه چقدر است؟")
print(answer.text)        # ... [contracts:0]
print(answer.grounded)    # True
print(index.ask("آب‌وهوای مریخ چگونه است؟").text)
# در اسناد موجود پاسخی یافت نشد
```

### آزمون‌ها

```bash
pip install -e ".[dev]"
python -m pytest -q
```

۳۱ آزمون: نرمال‌سازی و توکن‌سازی نیم‌فاصله، آفست بخش‌ها، رتبه‌بندی BM25،
حضور ارجاع، خودداری در پرسش نامرتبط و کم‌پوشش، ذخیره/بارگذاری نمایه،
CLI و رابط وب.

### نسخهٔ تولیدی

این دمو اسکلت شفافِ ایده است. سامانهٔ تولیدی آتیلا — بازیابی ترکیبی
واژگانی و معنایی، مدل زبانی فارسی، اتصال به اسناد سازمانی و پشتیبانی —
در **[atillai.ir](https://atillai.ir)** ارائه می‌شود.

---

## English

### Honest scope

This repository is a **teaching demo**, not a production system:

- **No LLM and no embeddings.** Answers are sentences copied verbatim from
  retrieved chunks; nothing is generated or paraphrased.
- Retrieval is **lexical only (BM25)** — synonyms and semantic paraphrase
  of the question are out of scope.
- The documents in `examples/docs/` are **sample data** (services,
  contract, invoices, statistics, support, system guide) with no real
  figures or claims.
- AtillAI's production system uses hybrid lexical + semantic retrieval and
  a language model: **[atillai.ir](https://atillai.ir)**

### How it works

1. **Persian normalisation** (`normalize.py`): Arabic ي/ك → Persian ی/ک,
   all three digit systems (۰۱۲, ٠١٢, 012) → ASCII, tatweel/diacritics
   removed, ZWNJ spacing unified («کتاب ها» → «کتاب‌ها»). Tokenisation is
   ZWNJ-aware: «کتاب‌ها» emits its parts («کتاب», «ها») plus the joined
   form («کتابها»), so all common spellings meet.
2. **Chunking** (`chunking.py`): sentences packed up to 600 chars with
   exact character offsets into the original text, so
   `chunk.text == source[chunk.start:chunk.end]` and every citation is
   auditable in the source file. Dots inside domains/decimals
   (`atillai.ir`, `3.5`) do not split sentences.
3. **BM25 from scratch** (`bm25.py`): stdlib only, `k1=1.5`, `b=0.75`,
   non-negative Robertson idf
   `ln(1 + (N − n_t + 0.5) / (n_t + 0.5))`.
4. **Grounded answers** (`answer.py`): the best sentence of each retrieved
   chunk is quoted with its `[doc:chunk]` citation; a further chunk is
   cited only if it covers a new query term. If the best BM25 score is
   below threshold, or the top chunks cover less than half of the
   question's content terms, the answer is exactly
   **«در اسناد موجود پاسخی یافت نشد»** ("no answer was found in the
   available documents") — it never guesses.

### Install and usage

Python 3.10+, **zero runtime dependencies**:

```bash
git clone https://github.com/AtillaAiGroup/persian-rag-demo.git
cd persian-rag-demo
pip install -e .          # installs the atillai-rag command
atillai-rag demo          # one answerable question + one refusal
atillai-rag index ./my-docs
atillai-rag query "مبلغ قرارداد چقدر است؟" --show-chunks
atillai-rag add-doc ./new-doc.txt
atillai-rag stats
atillai-rag serve         # RTL web UI on http://127.0.0.1:8000
```

Without `--docs` or a saved index, commands run over the bundled sample
documents in `examples/docs/`. The web UI is stdlib `http.server` only
(white/orange, RTL, no JavaScript); `/api/query?q=...` returns JSON.

### Tests

```bash
pip install -e ".[dev]"
python -m pytest -q
```

31 tests covering normalisation/ZWNJ tokenisation, chunk offsets, BM25
ranking, citation presence, refusal on irrelevant and low-coverage
questions, index persistence, the CLI and the web UI.

### Production

This demo is the transparent skeleton of the idea. AtillAI's production
system — hybrid lexical + semantic retrieval, a Persian language model,
organisational document connectors and support — is at
**[atillai.ir](https://atillai.ir)**.

## شکل‌ها | Figures

شکل‌های بالای این صفحه خروجی واقعی `atillai-rag demo` روی اسناد نمونه‌اند و با `python scripts/make_figures.py` (فقط کتابخانهٔ استاندارد) از نو ساخته می‌شوند.

The figures at the top are the real `atillai-rag demo` output over the sample documents, regenerated by `python scripts/make_figures.py` (stdlib only).

## License

[MIT](LICENSE) © AtillAI (atillai.ir)
