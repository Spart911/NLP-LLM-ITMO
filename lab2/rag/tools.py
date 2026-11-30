"""Четыре способа читать корпус. Все пути остаются внутри docs/."""

import re

from rag.chunks import chunks_covering
from rag.config import FULLTEXT_LIMIT, GREP_LIMIT, K, LIST_LIMIT, READ_LIMIT
from rag.index import CorpusIndex
from rag.ingest import resolve_inside_docs

_SNIPPET = 500


def search_docs(index: CorpusIndex, query: str, vector, limit: int = K) -> dict:
    hits = index.vector_search(vector, limit)
    return _hits("search_docs", hits)


def search_fulltext(index: CorpusIndex, query: str, limit: int = FULLTEXT_LIMIT) -> dict:
    hits = index.fulltext_search(query, limit)
    return _hits("search_fulltext", hits)


def grep_corpus(index: CorpusIndex, pattern: str, directory: str | None = None, limit: int = GREP_LIMIT) -> dict:
    cleaned = pattern.strip()
    if not cleaned:
        return _error("Пустой шаблон")
    if len(cleaned) > 200:
        return _error("Слишком длинный шаблон")
    try:
        compiled = re.compile(cleaned)
    except re.error as exc:
        return _error(f"Ошибка шаблона: {exc}")
    try:
        root = resolve_inside_docs(directory or ".")
    except ValueError as exc:
        return _error(str(exc))
    if not root.exists():
        return _error("Каталога нет")
    if root.is_file():
        files = [root]
    else:
        files = sorted(path for path in root.rglob("*.md") if path.is_file())
    matches: list[dict] = []
    for path in files:
        relative = path.resolve().relative_to(resolve_inside_docs(".").resolve()).as_posix()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if compiled.search(line):
                matches.append(
                    {
                        "path": relative,
                        "line": number,
                        "text": line.strip()[:300],
                        "chunk_ids": chunks_covering(index.chunks, relative, number, number),
                    }
                )
                if len(matches) >= limit:
                    return _grep(matches, truncated=True)
    return _grep(matches, truncated=False)


def list_dir(relative: str) -> dict:
    try:
        path = resolve_inside_docs(relative or ".")
    except ValueError as exc:
        return _error(str(exc))
    if not path.exists():
        return _error("Каталога нет")
    if not path.is_dir():
        return _error("Это файл, а не каталог")
    entries = []
    for child in sorted(path.iterdir(), key=lambda item: (item.is_file(), item.name)):
        if child.name.startswith("."):
            continue
        kind = "file" if child.is_file() else "dir"
        entries.append({"name": child.name, "kind": kind})
        if len(entries) >= LIST_LIMIT:
            break
    if not entries:
        return {"ok": True, "error": None, "summary": "Каталог пуст", "entries": [], "chunk_ids": [], "locations": []}
    lines = [f"{entry['kind']}: {entry['name']}" for entry in entries]
    return {
        "ok": True,
        "error": None,
        "summary": "\n".join(lines),
        "entries": entries,
        "chunk_ids": [],
        "locations": [{"path": path.resolve().relative_to(resolve_inside_docs(".").resolve()).as_posix() or ".", "start_line": None, "end_line": None}],
    }


def read_file(index: CorpusIndex, relative: str, start_line: int | None = None, end_line: int | None = None) -> dict:
    try:
        path = resolve_inside_docs(relative)
    except ValueError as exc:
        return _error(str(exc))
    if not path.exists():
        return _error("Файла нет")
    if path.is_dir():
        return _error("Это каталог, а не файл")
    lines = path.read_text(encoding="utf-8").splitlines()
    start = 1 if start_line is None else start_line
    stop = len(lines) if end_line is None else end_line
    if start < 1 or stop < start:
        return _error("Некорректный диапазон строк")
    selected = lines[start - 1 : stop]
    truncated = False
    if len(selected) > READ_LIMIT:
        selected = selected[:READ_LIMIT]
        stop = start + READ_LIMIT - 1
        truncated = True
    relative_path = path.resolve().relative_to(resolve_inside_docs(".").resolve()).as_posix()
    body = "\n".join(selected)
    note = "\nПоказаны первые строки диапазона." if truncated else ""
    chunk_ids = chunks_covering(index.chunks, relative_path, start, stop)
    return {
        "ok": True,
        "error": None,
        "summary": f"{relative_path}:{start}-{stop}\nchunk_ids: {', '.join(chunk_ids) or 'нет'}\n{body}{note}",
        "chunk_ids": chunk_ids,
        "locations": [{"path": relative_path, "start_line": start, "end_line": stop}],
        "text": body,
    }


def _hits(tool: str, hits) -> dict:
    if not hits:
        return {
            "ok": True,
            "error": None,
            "summary": "Ничего не найдено.",
            "chunk_ids": [],
            "locations": [],
            "chunks": [],
            "scores": {},
            "tool": tool,
        }
    blocks: list[str] = []
    chunks = []
    scores: dict[str, float] = {}
    locations = []
    for hit in hits:
        chunk = hit.chunk
        scores[chunk.id] = hit.score
        chunks.append(chunk)
        locations.append({"path": chunk.path, "start_line": chunk.start_line, "end_line": chunk.end_line})
        snippet = chunk.text[:_SNIPPET]
        blocks.append(
            f"[{chunk.id}] {chunk.title} score={hit.score:.3f}\n"
            f"{chunk.path}:{chunk.start_line}-{chunk.end_line}\n{snippet}"
        )
    return {
        "ok": True,
        "error": None,
        "summary": "\n\n".join(blocks),
        "chunk_ids": [chunk.id for chunk in chunks],
        "locations": locations,
        "chunks": chunks,
        "scores": scores,
        "tool": tool,
    }


def _grep(matches: list[dict], *, truncated: bool) -> dict:
    if not matches:
        return {
            "ok": True,
            "error": None,
            "summary": "Ничего не найдено.",
            "chunk_ids": [],
            "locations": [],
        }
    lines = [f"{item['path']}:{item['line']}: {item['text']}" for item in matches]
    if truncated:
        lines.append("Выдача обрезана по лимиту.")
    chunk_ids: list[str] = []
    for item in matches:
        for chunk_id in item["chunk_ids"]:
            if chunk_id not in chunk_ids:
                chunk_ids.append(chunk_id)
    return {
        "ok": True,
        "error": None,
        "summary": "\n".join(lines) + (f"\nchunk_ids: {', '.join(chunk_ids)}" if chunk_ids else ""),
        "chunk_ids": chunk_ids,
        "locations": [{"path": item["path"], "start_line": item["line"], "end_line": item["line"]} for item in matches],
    }


def _error(message: str) -> dict:
    return {"ok": False, "error": message, "summary": message, "chunk_ids": [], "locations": []}
