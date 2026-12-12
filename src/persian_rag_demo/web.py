"""Tiny Persian RTL web UI on the standard-library ``http.server``.

White/orange, right-to-left, no JavaScript and no dependencies: a question
form, the grounded answer with its citations, and the retrieved chunks with
their BM25 scores.  ``/api/query?q=...`` returns the same result as JSON.
"""

from __future__ import annotations

import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .index import RagIndex

_CSS = """
*{box-sizing:border-box}
body{margin:0;font-family:Tahoma,'Segoe UI',sans-serif;background:#fff7ed;color:#1f2937}
header{background:#fff;border-bottom:3px solid #f97316;padding:20px 16px;text-align:center}
header h1{margin:0;color:#ea580c;font-size:24px}
header p{margin:6px 0 0;color:#6b7280;font-size:14px}
main{max-width:760px;margin:24px auto;padding:0 16px 40px}
form{display:flex;gap:8px}
input[type=text]{flex:1;padding:12px;border:2px solid #fed7aa;border-radius:10px;
  font:inherit;background:#fff}
input[type=text]:focus{outline:none;border-color:#f97316}
button{padding:12px 22px;border:0;border-radius:10px;background:#f97316;color:#fff;
  font:inherit;cursor:pointer}
button:hover{background:#ea580c}
.card{background:#fff;border:1px solid #ffedd5;border-radius:12px;padding:16px 18px;
  margin-top:18px;box-shadow:0 1px 4px rgba(249,115,22,.12)}
.card h2{margin:0 0 8px;font-size:16px;color:#ea580c}
.answer{font-size:17px;line-height:2}
.refusal{color:#b91c1c}
.chunk{border-top:1px dashed #fed7aa;padding:10px 0;line-height:1.9}
.chunk:first-of-type{border-top:0}
.meta{color:#9a3412;font-size:13px;direction:ltr;text-align:left}
footer{text-align:center;color:#9ca3af;font-size:13px;padding:0 16px 28px;line-height:1.9}
footer a{color:#ea580c}
"""


def render_page(index: RagIndex, question: str = "") -> str:
    """Render the search page, with an answer block when ``question`` is set."""
    result_html = ""
    if question:
        results = index.search(question, top_k=5)
        from .answer import compose_answer  # local import: keeps module graph flat

        answer = compose_answer(question, results)
        answer_class = "answer" if answer.grounded else "answer refusal"
        chunks_html = "".join(
            f'<div class="chunk"><div class="meta">{html.escape(r.chunk.citation)}'
            f" · score={r.score:.3f} · chars {r.chunk.start}–{r.chunk.end}</div>"
            f"<div>{html.escape(r.chunk.text)}</div></div>"
            for r in results
        ) or '<div class="chunk">—</div>'
        result_html = (
            f'<section class="card"><h2>پاسخ</h2>'
            f'<p class="{answer_class}">{html.escape(answer.text)}</p></section>'
            f'<section class="card"><h2>بخش‌های بازیابی‌شده</h2>{chunks_html}</section>'
        )
    stats = index.stats()
    return f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>جست‌وجوی اسناد فارسی | AtillAI</title><style>{_CSS}</style></head>
<body>
<header><h1>جست‌وجوی اسناد فارسی</h1>
<p>دموی RAG با بازیابی BM25 و پاسخ مستند به منبع — {stats["documents"]} سند،
{stats["chunks"]} بخش</p></header>
<main>
<form method="get" action="/">
<input type="text" name="q" value="{html.escape(question, quote=True)}"
 placeholder="پرسش خود را به فارسی بنویسید…" autofocus>
<button type="submit">بپرس</button>
</form>
{result_html}
</main>
<footer>این یک دموی آموزشی بدون مدل زبانی است؛ پاسخ فقط از متن اسناد و با ارجاع
ساخته می‌شود و در نبود سند، سامانه از پاسخ‌دادن خودداری می‌کند.<br>
نسخهٔ تولیدی (RAG ترکیبی): <a href="https://atillai.ir">atillai.ir</a></footer>
</body></html>"""


def make_handler(index: RagIndex) -> type[BaseHTTPRequestHandler]:
    """Build a request-handler class bound to ``index`` (testable, no globals)."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            parsed = urlparse(self.path)
            question = parse_qs(parsed.query).get("q", [""])[0].strip()
            if parsed.path == "/":
                body = render_page(index, question).encode("utf-8")
                self._send(body, "text/html; charset=utf-8")
            elif parsed.path == "/api/query":
                answer = index.ask(question)
                payload = {
                    "question": question,
                    "answer": answer.text,
                    "grounded": answer.grounded,
                    "citations": answer.citations,
                    "sources": [
                        {
                            "citation": r.chunk.citation,
                            "score": round(r.score, 4),
                            "text": r.chunk.text,
                        }
                        for r in index.search(question, top_k=5)
                    ],
                }
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send(body, "application/json; charset=utf-8")
            elif parsed.path == "/health":
                self._send(b'{"status": "ok"}', "application/json")
            else:
                self.send_error(404)

        def _send(self, body: bytes, content_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:  # keep the console clean
            pass

    return Handler


def make_server(index: RagIndex, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(index))


def serve(index: RagIndex, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Serve the web UI until interrupted (Ctrl+C)."""
    server = make_server(index, host, port)
    print(f"Serving on http://{host}:{server.server_address[1]}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
