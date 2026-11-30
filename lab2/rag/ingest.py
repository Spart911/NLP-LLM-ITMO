"""Загрузка страниц PostgreSQL 17 и сборка дерева Markdown."""

import json
from datetime import date
from pathlib import Path
from urllib.request import Request, urlopen

from rag.config import DOCS_ROOT, HTML_ROOT, SOURCES_ROOT
from rag.htmlmd import html_to_markdown
from rag.pages import PAGES

_NOTICE = (
    "Документация PostgreSQL 17. "
    "Copyright 1996-2026 The PostgreSQL Global Development Group."
)


def ingest(*, download: bool = True) -> dict:
    HTML_ROOT.mkdir(parents=True, exist_ok=True)
    fetched = date.today().isoformat()
    pages: list[dict] = []
    for page in PAGES:
        html_path = HTML_ROOT / page.filename
        if download or not html_path.is_file():
            html_path.write_bytes(_download(page.url))
        html = html_path.read_text(encoding="utf-8")
        markdown = _document(html_to_markdown(html), page.url, fetched)
        destination = DOCS_ROOT / page.relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(markdown, encoding="utf-8")
        pages.append(
            {
                "url": page.url,
                "html": str(html_path.relative_to(SOURCES_ROOT.parent)),
                "markdown": str(destination.relative_to(DOCS_ROOT)),
                "bytes": html_path.stat().st_size,
            }
        )
    manifest = {"fetched": fetched, "pages": pages}
    SOURCES_ROOT.joinpath("manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    check_samples()
    return manifest


def check_samples() -> None:
    introduction = (DOCS_ROOT / "indexes" / "introduction.md").read_text(encoding="utf-8")
    explain = (DOCS_ROOT / "query-plans" / "using-explain.md").read_text(encoding="utf-8")
    if "CREATE INDEX test1_id_index ON test1 (id);" not in introduction:
        raise RuntimeError("В введении не сохранился пример CREATE INDEX")
    if "EXPLAIN ANALYZE" not in explain or "QUERY PLAN" not in explain:
        raise RuntimeError("На странице EXPLAIN не сохранился план запроса")


def _document(body: str, url: str, fetched: str) -> str:
    header = f"Источник: {url}\nЗагружено: {fetched}\n\n{_NOTICE}\n\n"
    return header + body


def _download(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=60) as response:
        return response.read()


def read_docs() -> list[tuple[str, str]]:
    files: list[tuple[str, str]] = []
    for path in sorted(DOCS_ROOT.rglob("*.md")):
        relative = path.relative_to(DOCS_ROOT).as_posix()
        files.append((relative, path.read_text(encoding="utf-8")))
    if not files:
        raise RuntimeError("Дерево документации пустое. Сначала выполните python -m rag ingest")
    return files


def resolve_inside_docs(relative: str) -> Path:
    raw = (relative or ".").strip().replace("\\", "/")
    if raw.startswith("docs/"):
        raw = raw[5:]
    if raw.startswith("/"):
        raise ValueError("путь вне корпуса")
    candidate = (DOCS_ROOT / raw).resolve()
    root = DOCS_ROOT.resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError("путь вне корпуса")
    return candidate
