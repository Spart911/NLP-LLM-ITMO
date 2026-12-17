"""HTML-отчет. Числа, графики и ссылки подставляет программа из результатов инструментов."""

import base64
import json
import re
from html import escape
from pathlib import Path

from energy.config import SOURCE_PATH


def build_html(
    query: str,
    narrative: dict,
    analyses: list[dict],
    research: list[dict],
    *,
    web_unavailable: bool,
    source: dict | None = None,
) -> str:
    if source is None:
        source = json.loads(SOURCE_PATH.read_text(encoding="utf-8")) if SOURCE_PATH.is_file() else {}
    metrics = _metrics(analyses)
    charts = _charts(analyses)
    facts = _facts(research)
    allowed = _allowed_numbers(query, source, metrics, facts)
    narrative = {
        key: _mark_causes(_ground(narrative.get(key) or "", allowed, metrics))
        for key in ("summary", "analysis", "external", "discussion", "conclusions")
    } | {
        key: _ground(narrative.get(key) or "", allowed, metrics)
        for key in ("title", "limitations", "further")
    }
    narrative["discussion"] = _with_hypothesis(narrative.get("discussion") or "", facts)
    countries = ", ".join(item["country"] for item in source.get("countries", []))
    period = source.get("period") or ["", ""]
    title = narrative.get("title") or "Структура выработки электроэнергии"
    parts = [
        "<!DOCTYPE html>",
        "<html lang=\"ru\"><head><meta charset=\"utf-8\">",
        f"<title>{escape(title)}</title>",
        _STYLE,
        "</head><body><article>",
        f"<h1>{escape(title)}</h1>",
        "<h2>Цель</h2>",
        f"<p>{escape(query)}</p>",
        "<h2>Данные</h2>",
        "<p>"
        + escape(
            f"{source.get('title', 'Набор данных')}. Загружено {source.get('fetched', '—')}. "
            f"Страны: {countries}. Период: {period[0]}–{period[1]}. "
            "Выработка электроэнергии — в ТВт·ч, доли — в процентах выработки."
        )
        + "</p>",
        _source_link(source),
        "<h2>Резюме</h2>",
        _paragraphs(narrative.get("summary") or _fallback_summary(analyses)),
        "<h2>Анализ</h2>",
        _paragraphs(narrative.get("analysis") or ""),
        _table(metrics),
        _figures(charts),
        "<h2>Внешние сведения</h2>",
        _paragraphs(_external_text(narrative, research, web_unavailable)),
        _facts_html(facts),
        _section("Связь расчетов и источников", narrative.get("discussion")),
        _paragraphs(narrative.get("discussion") or ""),
        _section("Выводы", narrative.get("conclusions")),
        _paragraphs(narrative.get("conclusions") or ""),
        "<h2>Ограничения</h2>",
        _paragraphs(narrative.get("limitations") or _fallback_limits(analyses, research, web_unavailable)),
        "<h2>Дальше</h2>",
        _paragraphs(narrative.get("further") or "Имеет смысл добавить цены на топливо и разобрать годы между сравниваемыми точками."),
        "<h2>Источники</h2>",
        _bibliography(source, facts),
        "</article></body></html>",
    ]
    return "\n".join(part for part in parts if part)


def _source_link(source: dict) -> str:
    url = source.get("csv_url") or ""
    name = source.get("repository") or source.get("title") or "файл"
    if url:
        return f"<p>Источник данных: <a href=\"{escape(url)}\">{escape(name)}</a>.</p>"
    return f"<p>Файл данных: {escape(str(name))}.</p>"


def _section(title: str, body) -> str:
    if body is False or body is None or body == "":
        return ""
    return f"<h2>{escape(title)}</h2>"


def _paragraphs(text: str) -> str:
    if not text:
        return ""
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
    if not blocks:
        blocks = [text.strip()]
    return "\n".join(f"<p>{escape(block)}</p>" for block in blocks)


def _metrics(analyses: list[dict]) -> list[dict]:
    seen = set()
    rows = []
    for analysis in analyses:
        for metric in analysis.get("metrics") or []:
            key = (metric.get("group"), metric.get("label"), metric.get("period"))
            if key in seen or metric.get("value") is None:
                continue
            seen.add(key)
            rows.append(metric)
    return rows


def _charts(analyses: list[dict]) -> list[dict]:
    charts = []
    seen = set()
    for analysis in analyses:
        for chart in analysis.get("charts") or []:
            path = chart.get("path")
            if not path or path in seen:
                continue
            seen.add(path)
            charts.append(chart)
    return charts


def _facts(research: list[dict]) -> list[dict]:
    facts = []
    seen = set()
    for item in research:
        for fact in item.get("facts") or []:
            url = fact.get("url") or ""
            if not url or url in seen:
                continue
            seen.add(url)
            copied = dict(fact)
            if _CAUSAL.search(f"{copied.get('fact') or ''} {copied.get('relation') or ''}"):
                copied["hypothesis"] = True
            facts.append(copied)
    return facts


def _table(metrics: list[dict]) -> str:
    if not metrics:
        return "<p>Программа не получила посчитанных показателей.</p>"
    rows = [
        "<table><thead><tr><th>Показатель</th><th>Страна</th><th>Период</th><th>Значение</th></tr></thead><tbody>"
    ]
    for metric in metrics:
        rows.append(
            "<tr><td>{label}</td><td>{group}</td><td>{period}</td><td>{value} {unit}</td></tr>".format(
                label=escape(str(metric.get("label") or "")),
                group=escape(str(metric.get("group") or "")),
                period=escape(str(metric.get("period") or "")),
                value=escape(str(metric.get("value"))),
                unit=escape(str(metric.get("unit") or "")),
            )
        )
    rows.append("</tbody></table>")
    return "\n".join(rows)


def _figures(charts: list[dict]) -> str:
    blocks = []
    for chart in charts:
        path = Path(chart["path"])
        if not path.is_file():
            continue
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        title = chart.get("title") or "График"
        caption = chart.get("explanation") or title
        visible = title if caption == title else f"{title}. {caption}"
        blocks.append(
            "<figure>"
            f"<img alt=\"{escape(visible)}\" src=\"data:image/png;base64,{encoded}\">"
            f"<figcaption>{escape(visible)}</figcaption>"
            "</figure>"
        )
    return "\n".join(blocks)


def _facts_html(facts: list[dict]) -> str:
    if not facts:
        return ""
    items = []
    for fact in facts:
        mark = " Гипотеза." if fact.get("hypothesis") else ""
        published = f" ({fact['published']})" if fact.get("published") else ""
        items.append(
            "<li>"
            f"{escape(fact.get('fact') or '')} {escape(fact.get('relation') or '')}{escape(mark)}"
            f" <a href=\"{escape(fact.get('url') or '')}\">{escape(fact.get('source') or fact.get('url') or '')}</a>"
            f"{escape(published)}</li>"
        )
    return "<ul>\n" + "\n".join(items) + "\n</ul>"


def _bibliography(source: dict, facts: list[dict]) -> str:
    items = [
        f"<li><a href=\"{escape(source.get('csv_url', ''))}\">{escape(source.get('title', 'Our World in Data'))}</a>, загружено {escape(str(source.get('fetched', '')))}.</li>"
    ]
    for fact in facts:
        items.append(
            f"<li><a href=\"{escape(fact.get('url') or '')}\">{escape(fact.get('source') or fact.get('url') or '')}</a></li>"
        )
    return "<ol>\n" + "\n".join(items) + "\n</ol>"


_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_CAUSAL = re.compile(
    r"объясн|причин|прив[её]л|из-за|связан|совпад|повлия|благодаря|вследствие|следстви|за счет|за счёт|способств",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_ABBREV_END = re.compile(r"(п\.п\.|т\.д\.|т\.п\.|гг\.|(?<![\w.])г\.)(?:(\s+)([A-Za-zА-Яа-яЁё]))?")


def _allowed_numbers(query: str, source: dict, metrics: list[dict], facts: list[dict]) -> set[str]:
    allowed: set[str] = set()

    def add_value(value) -> None:
        if value is None or value == "":
            return
        token = str(value).replace(",", ".").replace("−", "-").strip()
        allowed.add(token)
        for match in _NUMBER.findall(token):
            number = match.replace(",", ".")
            allowed.add(number)
            try:
                parsed = float(number)
            except ValueError:
                continue
            allowed.add(f"{parsed:.1f}")
            allowed.add(f"{abs(parsed):.1f}")
            if abs(parsed - round(parsed)) < 0.05:
                allowed.add(str(int(round(parsed))))
                allowed.add(str(int(round(abs(parsed)))))

    def add_text(text) -> None:
        for match in _NUMBER.findall(str(text or "")):
            add_value(match)

    for metric in metrics:
        add_value(metric.get("value"))
        add_text(metric.get("period"))
    for fact in facts:
        add_text(fact.get("fact"))
        add_text(fact.get("relation"))
        add_text(fact.get("published"))
    add_text(query)
    period = source.get("period") or []
    if len(period) == 2 and all(str(item).isdigit() for item in period):
        for year in range(int(period[0]), int(period[1]) + 1):
            allowed.add(str(year))
    return allowed


def _number_allowed(raw: str, allowed: set[str]) -> bool:
    token = raw.replace(",", ".")
    if token in allowed:
        return True
    try:
        value = float(token)
    except ValueError:
        return False
    if f"{value:.1f}" in allowed or f"{abs(value):.1f}" in allowed:
        return True
    for item in allowed:
        try:
            if abs(float(item) - value) <= 0.15 or abs(abs(float(item)) - abs(value)) <= 0.15:
                return True
        except ValueError:
            continue
    return False


_ABSOLUTE = re.compile(r"полность\w*\s+вывед|полн\w+\s+вывод|полн\w+\s+ликвидац", re.IGNORECASE)


def _false_absolute(sentence: str, metrics: list[dict]) -> bool:
    if not _ABSOLUTE.search(sentence):
        return False
    for metric in metrics:
        if "том" not in str(metric.get("label") or "").lower():
            continue
        try:
            if abs(float(metric.get("value"))) > 0.2:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _sentences(text: str) -> list[str]:
    def protect(match: re.Match) -> str:
        hidden = match.group(1).replace(".", "·")
        space = match.group(2) or ""
        letter = match.group(3) or ""
        if letter.isupper():
            return hidden + "." + space + letter
        if letter:
            return hidden + space + letter
        return hidden

    protected = _ABBREV_END.sub(protect, text.strip())
    parts = [part.strip() for part in _SENTENCE.split(protected) if part.strip()]
    return [part.replace("·", ".") for part in parts]


def _ground(text: str, allowed: set[str], metrics: list[dict] | None = None) -> str:
    if not text:
        return ""
    kept = []
    for block in text.split("\n\n"):
        accepted = [
            sentence
            for sentence in _sentences(block)
            if all(_number_allowed(number, allowed) for number in _NUMBER.findall(sentence)) and not _false_absolute(sentence, metrics or [])
        ]
        if accepted:
            kept.append(" ".join(accepted))
    return "\n\n".join(kept)


def _mark_causes(text: str) -> str:
    if not text:
        return ""
    blocks = []
    for block in text.split("\n\n"):
        marked = []
        for sentence in _sentences(block):
            if _CAUSAL.search(sentence) and "гипотез" not in sentence.lower():
                sentence = sentence.rstrip(".") + ". Это гипотеза."
            marked.append(sentence)
        if marked:
            blocks.append(" ".join(marked))
    return "\n\n".join(blocks)


def _with_hypothesis(text: str, facts: list[dict]) -> str:
    causal = any(fact.get("hypothesis") for fact in facts) or bool(_CAUSAL.search(text))
    note = "Причинная связь с внешними событиями — гипотеза, если страница прямо ее не устанавливает."
    if causal and "гипотез" not in text.lower():
        return f"{note}\n\n{text}".strip()
    return text


def _fallback_summary(analyses: list[dict]) -> str:
    texts = [item.get("summary") or "" for item in analyses if item.get("summary")]
    return "\n\n".join(texts)


def _external_text(narrative: dict, research: list[dict], web_unavailable: bool) -> str:
    text = narrative.get("external") or _fallback_external(research, web_unavailable)
    notice = "Веб-поиск был недоступен, внешние источники не проверялись."
    if web_unavailable and notice not in text:
        return f"{notice}\n\n{text}".strip()
    return text


def _fallback_external(research: list[dict], web_unavailable: bool) -> str:
    if web_unavailable:
        return "Веб-поиск был недоступен, внешние источники не проверялись."
    notes = []
    for item in research:
        notes.extend(item.get("unconfirmed") or [])
    return "\n\n".join(notes)


def _fallback_limits(analyses: list[dict], research: list[dict], web_unavailable: bool) -> str:
    lines = []
    if web_unavailable:
        lines.append("Поиск в интернете для этого прогона отключен.")
    for item in analyses:
        lines.extend(item.get("limits") or [])
    for item in research:
        if item.get("status") == "error" and item.get("error"):
            lines.append(item["error"])
    return "\n\n".join(lines)


_STYLE = """
<style>
  body { margin: 0; background: #fff; color: #1c1c1c; font: 16px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  article { max-width: 860px; margin: 0 auto; padding: 32px 20px 64px; }
  h1 { font-size: 28px; line-height: 1.25; margin: 0 0 16px; }
  h2 { font-size: 20px; margin: 28px 0 8px; }
  p { margin: 8px 0; }
  a { color: #1c1c1c; }
  table { width: 100%; border-collapse: collapse; margin: 12px 0 20px; font-size: 14px; }
  th, td { border: 1px solid #e4e4e4; padding: 6px 8px; text-align: left; vertical-align: top; }
  th { background: #fafafa; }
  figure { margin: 16px 0 24px; }
  img { width: 100%; height: auto; border: 1px solid #e4e4e4; }
  figcaption { margin-top: 6px; color: #5c5c5c; font-size: 14px; }
</style>
"""
