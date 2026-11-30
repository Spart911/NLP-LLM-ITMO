"""Два способа разрезать одни и те же Markdown-файлы."""

import re
from dataclasses import asdict, dataclass

from rag.config import FIXED_CHARS, FIXED_OVERLAP, STRUCTURE_CHARS

_HEADING = re.compile(r"^(#{1,4})\s+(.+)$")
_ANCHOR = re.compile(r"^<!-- section: ([A-Z0-9-]+) -->$")
_SOURCE = re.compile(r"^Источник: (\S+)\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source_type: str
    path: str
    start_line: int
    end_line: int
    url: str
    title: str
    split: str

    def as_dict(self) -> dict:
        return asdict(self)


def chunk_file(path: str, text: str, split: str) -> list[Chunk]:
    lines = text.splitlines()
    page_url = _page_url(lines)
    anchors = _anchors(lines)
    if split == "fixed":
        return _fixed(path, lines, page_url, anchors)
    if split == "structure":
        return _structure(path, lines, page_url, anchors)
    raise ValueError(f"Неизвестное разбиение: {split}")


def chunks_covering(chunks: list[Chunk], path: str, start: int, end: int) -> list[str]:
    found: list[str] = []
    for chunk in chunks:
        if chunk.path != path:
            continue
        if chunk.start_line <= end and chunk.end_line >= start:
            found.append(chunk.id)
    return found


def _fixed(path: str, lines: list[str], page_url: str, anchors: list[tuple[int, str]]) -> list[Chunk]:
    chunks: list[Chunk] = []
    start = 0
    slug = _slug(path)
    while start < len(lines):
        total = 0
        end = start
        while end < len(lines) and (total < FIXED_CHARS or end == start):
            total += len(lines[end]) + 1
            end += 1
        text = "\n".join(lines[start:end]).strip()
        if text:
            chunks.append(
                _make(
                    slug=slug,
                    ordinal=len(chunks) + 1,
                    split="fixed",
                    path=path,
                    lines=lines,
                    start=start,
                    end=end,
                    page_url=page_url,
                    anchors=anchors,
                    title=_title_near(lines, start),
                )
            )
        if end >= len(lines):
            break
        overlap = 0
        next_start = end
        while next_start > start + 1 and overlap < FIXED_OVERLAP:
            next_start -= 1
            overlap += len(lines[next_start]) + 1
        start = next_start if next_start > start else start + 1
    return chunks


def _structure(path: str, lines: list[str], page_url: str, anchors: list[tuple[int, str]]) -> list[Chunk]:
    ranges = _section_ranges(lines)
    chunks: list[Chunk] = []
    slug = _slug(path)
    for begin, end in ranges:
        if not any(_HEADING.match(lines[index]) for index in range(begin, end)):
            continue
        pieces = _fit(lines, begin, end)
        heading = _heading_text(lines[begin]) if _HEADING.match(lines[begin]) else _title_near(lines, begin)
        for piece_start, piece_end in pieces:
            text = "\n".join(lines[piece_start:piece_end]).strip()
            if not text:
                continue
            chunks.append(
                _make(
                    slug=slug,
                    ordinal=len(chunks) + 1,
                    split="structure",
                    path=path,
                    lines=lines,
                    start=piece_start,
                    end=piece_end,
                    page_url=page_url,
                    anchors=anchors,
                    title=heading,
                )
            )
    return chunks


def _fit(lines: list[str], begin: int, end: int) -> list[tuple[int, int]]:
    if sum(len(lines[index]) + 1 for index in range(begin, end)) <= STRUCTURE_CHARS:
        return [(begin, end)]
    pieces: list[tuple[int, int]] = []
    cursor = begin
    while cursor < end:
        total = 0
        stop = cursor
        while stop < end and (total < STRUCTURE_CHARS or stop == cursor):
            total += len(lines[stop]) + 1
            stop += 1
        pieces.append((cursor, stop))
        cursor = stop
    return pieces


def _section_ranges(lines: list[str]) -> list[tuple[int, int]]:
    headings = [index for index, line in enumerate(lines) if _HEADING.match(line)]
    if not headings:
        return [(0, len(lines))] if lines else []
    ranges: list[tuple[int, int]] = []
    if headings[0] > 0:
        ranges.append((0, headings[0]))
    for position, begin in enumerate(headings):
        stop = headings[position + 1] if position + 1 < len(headings) else len(lines)
        ranges.append((begin, stop))
    return ranges


def _make(
    *,
    slug: str,
    ordinal: int,
    split: str,
    path: str,
    lines: list[str],
    start: int,
    end: int,
    page_url: str,
    anchors: list[tuple[int, str]],
    title: str,
) -> Chunk:
    marker = "f" if split == "fixed" else "s"
    anchor = _anchor_at(anchors, start)
    url = f"{page_url}#{anchor}" if anchor else page_url
    return Chunk(
        id=f"{slug}-{marker}{ordinal:03d}",
        text="\n".join(lines[start:end]).strip(),
        source_type="documentation",
        path=path,
        start_line=start + 1,
        end_line=end,
        url=url,
        title=title,
        split=split,
    )


def _page_url(lines: list[str]) -> str:
    for line in lines:
        match = _SOURCE.match(line.strip())
        if match:
            return match.group(1)
    return ""


def _anchors(lines: list[str]) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for index, line in enumerate(lines):
        match = _ANCHOR.match(line.strip())
        if match:
            found.append((index, match.group(1)))
    return found


def _anchor_at(anchors: list[tuple[int, str]], start: int) -> str:
    current = ""
    for index, anchor in anchors:
        if index <= start:
            current = anchor
        else:
            break
    return current


def _title_near(lines: list[str], start: int) -> str:
    for index in range(start, -1, -1):
        match = _HEADING.match(lines[index])
        if match:
            return match.group(2).strip()
    return _slug(lines and "" or "")


def _heading_text(line: str) -> str:
    match = _HEADING.match(line)
    return match.group(2).strip() if match else line.strip()


def _slug(path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    if name.endswith(".md"):
        name = name[:-3]
    return name
