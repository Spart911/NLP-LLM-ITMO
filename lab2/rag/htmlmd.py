"""Перевод страницы документации PostgreSQL в Markdown."""

import re

from bs4 import BeautifulSoup, NavigableString, Tag

_SECTION_CLASS = {"sect1": 1, "sect2": 2, "sect3": 3, "sect4": 4}


def html_to_markdown(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    root = soup.select_one("#docContent .sect1")
    if root is None:
        raise ValueError("На странице нет раздела документации")
    body = _render_section(root).strip()
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body + "\n"


def _render_section(node: Tag) -> str:
    level = 1
    for name, value in _SECTION_CLASS.items():
        if name in (node.get("class") or []):
            level = value
    title = node.select_one(":scope > div.titlepage .title")
    heading = _inline(title) if title is not None else ""
    anchor = node.get("id") or ""
    parts = [f"{'#' * level} {heading}"]
    if anchor:
        parts.append(f"<!-- section: {anchor} -->")
    parts.append("")
    parts.append(_render_children(node))
    return "\n".join(parts)


def _render_children(node: Tag) -> str:
    chunks: list[str] = []
    for child in node.children:
        if isinstance(child, Tag):
            classes = child.get("class") or []
            if "titlepage" in classes or "toc" in classes:
                continue
            if any(name in classes for name in _SECTION_CLASS):
                chunks.append(_render_section(child))
                continue
            chunks.append(_render_node(child))
    return "".join(chunks)


def _render_node(node: Tag) -> str:
    classes = node.get("class") or []
    if node.name in {"script", "style"} or "navfooter" in classes:
        return ""
    if node.name in {"h2", "h3", "h4", "h5"}:
        text = _inline(node)
        return f"**{text}**\n\n" if text else ""
    if node.name == "p":
        text = _inline(node)
        return f"{text}\n\n" if text else ""
    if node.name == "pre":
        text = node.get_text().replace("\xa0", " ").strip("\n")
        return f"```\n{text}\n```\n\n"
    if node.name in {"ul", "ol"}:
        return _render_list(node) + "\n"
    if node.name == "table":
        return _render_table(node)
    if node.name == "br":
        return "\n"
    return _render_children(node)


def _render_list(node: Tag) -> str:
    lines: list[str] = []
    items = node.find_all("li", recursive=False)
    for index, item in enumerate(items, start=1):
        marker = f"{index}." if node.name == "ol" else "-"
        lines.append(f"{marker} {_inline(item)}")
    return "\n".join(lines) + "\n"


def _render_table(node: Tag) -> str:
    rows: list[list[str]] = []
    for row in node.find_all("tr"):
        cells = [_inline(cell) for cell in row.find_all(["th", "td"])]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    lines = ["| " + " | ".join(row) + " |" for row in padded]
    separator = "| " + " | ".join("---" for _ in padded[0]) + " |"
    return "\n" + "\n".join([lines[0], separator, *lines[1:]]) + "\n\n"


def _inline(node: Tag) -> str:
    parts: list[str] = []
    for child in node.children:
        if isinstance(child, NavigableString):
            parts.append(str(child))
            continue
        if not isinstance(child, Tag):
            continue
        if child.name == "a" and "id_link" in (child.get("class") or []):
            continue
        if child.name == "br":
            parts.append(" ")
            continue
        if child.name == "code":
            parts.append(f"`{child.get_text()}`")
            continue
        parts.append(_inline(child))
    text = "".join(parts).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()
