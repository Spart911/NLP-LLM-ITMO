"""Поиск и чтение страниц. Ссылки в отчет попадают только отсюда."""

import ipaddress
import json
import re
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup

_TAG = re.compile(r"<[^>]+>")


def web_search(query: str, *, limit: int = 5, enabled: bool = True) -> dict:
    if not enabled:
        return {"ok": False, "error": "Веб-поиск недоступен.", "results": []}
    cleaned = query.strip()
    if not cleaned:
        return {"ok": False, "error": "Пустой запрос", "results": []}
    results: list[dict] = []
    errors: list[str] = []
    for finder in (_wiki_search, _ddg_search):
        try:
            results.extend(finder(cleaned, limit))
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))
    unique = []
    seen = set()
    for item in results:
        url = item.get("url") or ""
        if not url or url in seen:
            continue
        seen.add(url)
        unique.append(item)
        if len(unique) >= limit:
            break
    if not unique:
        return {"ok": False, "error": "Поиск ничего не вернул. " + "; ".join(errors), "results": []}
    return {"ok": True, "query": cleaned, "results": unique}


def read_page(url: str, *, enabled: bool = True, opener=None) -> dict:
    if not enabled:
        return {"ok": False, "error": "Чтение страниц недоступно."}
    try:
        _public_http(url)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        published = ""
        if opener is None:
            with urlopen(request, timeout=20) as response:
                final = response.geturl()
                _public_http(final)
                raw = response.read(500_000)
                content_type = response.headers.get("Content-Type", "")
                published = response.headers.get("Last-Modified", "")
        else:
            opened = opener(url)
            final, content_type, raw = opened[:3]
            published = opened[3] if len(opened) > 3 else ""
            _public_http(final)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"Страница не открылась: {exc}"}
    if "html" in content_type or raw.lstrip().startswith(b"<"):
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        text = soup.get_text("\n", strip=True)
    else:
        title = ""
        text = raw.decode("utf-8", errors="replace")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    edited = re.search(r"last edited on (\d{1,2} \w+ \d{4})", text, re.IGNORECASE)
    if edited:
        published = edited.group(1)
    return {"ok": True, "url": final, "title": title, "text": text[:4000], "published": published}


def _wiki_search(query: str, limit: int) -> list[dict]:
    url = (
        "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&utf8=1"
        f"&srlimit={limit}&srprop=snippet|timestamp&srsearch={quote(query)}"
    )
    payload = json.loads(_get(url))
    found = []
    for item in payload.get("query", {}).get("search", []):
        title = item.get("title") or ""
        found.append(
            {
                "title": title,
                "url": "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_")),
                "snippet": _TAG.sub("", item.get("snippet") or ""),
                "source": "Wikipedia",
                "published": str(item.get("timestamp") or "")[:10],
            }
        )
    return found


def _ddg_search(query: str, limit: int) -> list[dict]:
    from ddgs import DDGS

    error: Exception | None = None
    rows: list[dict] = []
    for _attempt in range(4):
        try:
            with DDGS() as client:
                rows = list(client.text(query, max_results=limit) or [])
            error = None
            break
        except Exception as exc:  # noqa: BLE001
            error = exc
            if "impersonate" not in str(exc).lower():
                raise
    if error is not None:
        raise error
    return [
        {
            "title": row.get("title") or "",
            "url": row.get("href") or "",
            "snippet": row.get("body") or "",
            "source": "DuckDuckGo",
            "published": "",
        }
        for row in rows
    ]


def _get(url: str) -> str:
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=20) as response:
        return response.read().decode("utf-8", errors="replace")


def _public_http(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Нужен публичный http(s)-адрес")
    host = parsed.hostname.lower().rstrip(".")
    if host in {"localhost", "metadata.google.internal"} or host.endswith(".local"):
        raise ValueError("Локальный адрес закрыт")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return
    if address.is_private or address.is_loopback or address.is_link_local or address.is_reserved:
        raise ValueError("Внутренний адрес закрыт")
