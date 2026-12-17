"""Координатор и две дочерние сессии. Пользователь вызывает только координатора."""

import json
import re
import shutil
import uuid
from datetime import date
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError

from energy.config import DATA_CSV, MAIN_DELEGATIONS, MAIN_TURNS, RESULTS_ROOT, SOURCE_PATH, SUB_STEPS
from energy.data_tools import LABELS, AnalystBoard
from energy.dataset import load_table
from energy.document import build_html
from energy.journal import Journal
from energy.llm import build_chat_model
from energy.loop import run_tool_loop
from energy.roles import ANALYST, COORDINATOR, RESEARCHER
from energy.schema import AnalystNotes, DelegationArgs, FinishArgs, WebNotes
from energy.web_tools import read_page, web_search

_CAUSAL = re.compile(r"объясн|причин|прив[её]л|из-за|связан|совпад|повлия|благодаря|вследствие", re.IGNORECASE)


class _DescribeArgs(BaseModel):
    note: str = Field(default="", description="Зачем смотришь структуру файла")


class _AggregateArgs(BaseModel):
    countries: list[str]
    year_from: int
    year_to: int
    columns: list[str]
    operation: str = "mean"


class _CompareArgs(BaseModel):
    countries: list[str]
    year_a: int
    year_b: int
    columns: list[str]


class _ChangesArgs(BaseModel):
    countries: list[str]
    column: str
    year_from: int
    year_to: int


class _LineArgs(BaseModel):
    countries: list[str]
    column: str
    year_from: int
    year_to: int
    title: str


class _BarArgs(BaseModel):
    countries: list[str]
    columns: list[str]
    years: list[int]
    title: str


class _SearchArgs(BaseModel):
    query: str = Field(description="Поисковый запрос на английском")


class _ReadArgs(BaseModel):
    url: str


def run_request(
    query: str,
    *,
    web_unavailable: bool = False,
    run_id: str | None = None,
    llm=None,
    out_dir: Path | None = None,
    csv_path: Path | None = None,
) -> dict:
    run_id = run_id or uuid.uuid4().hex[:8]
    directory = out_dir or (RESULTS_ROOT / run_id)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    journal = Journal()
    parent_id = "main"
    model = llm or build_chat_model(max_tokens=2000)
    table = csv_path or DATA_CSV
    state = {"delegations": 0, "analyses": [], "research": [], "narrative": {}}
    attached = "Пользователь приложил свой CSV." if table.resolve() != DATA_CSV.resolve() else "Данные уже подготовлены."

    def execute(name: str, arguments: dict):
        if name == "delegate":
            return _delegate(arguments, state, journal, parent_id, model, directory, web_unavailable, table)
        if name == "finish":
            try:
                state["narrative"] = FinishArgs.model_validate(arguments).model_dump()
            except ValidationError as exc:
                return {"ok": False, "error": str(exc)}
            return {"ok": True, "saved": True}
        return {"ok": False, "error": "Неизвестный инструмент"}

    messages = [
        SystemMessage(content=COORDINATOR),
        HumanMessage(content=f"Запрос пользователя:\n{query}\n\n{attached} Путь исполнителю передает программа."),
    ]
    run_tool_loop(
        model,
        [_delegate_tool(), _finish_tool()],
        execute,
        messages,
        limit=MAIN_TURNS,
        journal=journal,
        session_id=parent_id,
        parent_id=None,
        role="coordinator",
        should_stop=lambda: bool(state["narrative"]),
    )
    if state["delegations"] >= MAIN_DELEGATIONS:
        journal.add(kind="stop", status="ok", session_id=parent_id, parent_id=None, role="coordinator", reason="delegation_limit")
    html = build_html(
        query,
        state["narrative"],
        state["analyses"],
        state["research"],
        web_unavailable=web_unavailable,
        source=_source_for(table),
    )
    report_path = directory / "report.html"
    report_path.write_text(html, encoding="utf-8")
    (directory / "journal.json").write_text(
        json.dumps({"query": query, "web_unavailable": web_unavailable, "events": journal.events}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "id": run_id,
        "query": query,
        "html": html,
        "report": str(report_path),
        "journal": journal.events,
        "analyses": state["analyses"],
        "research": state["research"],
        "narrative": state["narrative"],
        "web_unavailable": web_unavailable,
    }


def _delegate(arguments, state, journal, parent_id, model, directory, web_unavailable, csv_path) -> dict:
    if state["delegations"] >= MAIN_DELEGATIONS:
        return {"ok": False, "error": "Лимит поручений исчерпан."}
    try:
        task = DelegationArgs.model_validate(arguments)
    except ValidationError as exc:
        return {"ok": False, "error": str(exc)}
    state["delegations"] += 1
    child_id = f"{task.agent}-{state['delegations']}"
    journal.add(
        kind="delegation",
        status="started",
        session_id=child_id,
        parent_id=parent_id,
        role=task.agent,
        task=task.task,
        expected=task.expected,
        context=task.context,
    )
    try:
        if task.agent == "data_analyst":
            result = _analyst(task.task, task.expected, task.context, child_id, parent_id, journal, model, directory, csv_path)
            state["analyses"].append(result)
        elif task.agent == "web_researcher":
            result = _researcher(task.task, task.expected, task.context, child_id, parent_id, journal, model, web_unavailable)
            state["research"].append(result)
        else:
            result = {"ok": False, "error": "Неизвестный исполнитель"}
    except Exception as exc:  # noqa: BLE001
        result = {"ok": False, "status": "error", "error": str(exc), "summary": "Поручение не выполнено."}
        journal.add(kind="error", status="error", session_id=child_id, parent_id=parent_id, role=task.agent, summary=str(exc))
    journal.add(
        kind="delegation",
        status=result.get("status", "ok" if result.get("ok", True) else "error"),
        session_id=child_id,
        parent_id=parent_id,
        role=task.agent,
        summary=_brief(result),
        reason="returned",
    )
    return _brief_payload(result)


def _analyst(task, expected, context, session_id, parent_id, journal, model, directory, csv_path) -> dict:
    board = AnalystBoard(csv_path, directory / "charts")
    tools = _analyst_tools()

    def execute(name: str, arguments: dict):
        try:
            if name == "describe_table":
                return board.describe()
            if name in {"aggregate", "compare_years", "changes"} and board.calculations >= 4:
                return {"ok": False, "error": "Показателей достаточно. Построй один линейный график и одну столбчатую диаграмму по уже посчитанным столбцам, затем верни JSON."}
            if name == "aggregate":
                return board.aggregate(arguments.get("countries") or [], int(arguments["year_from"]), int(arguments["year_to"]), arguments.get("columns") or [], arguments.get("operation") or "mean")
            if name == "compare_years":
                return board.compare_years(arguments.get("countries") or [], int(arguments["year_a"]), int(arguments["year_b"]), arguments.get("columns") or [])
            if name == "changes":
                return board.changes(arguments.get("countries") or [], arguments.get("column") or "", int(arguments["year_from"]), int(arguments["year_to"]))
            if name == "plot_line":
                return board.plot_line(arguments.get("countries") or [], arguments.get("column") or "", int(arguments["year_from"]), int(arguments["year_to"]), arguments.get("title") or "")
            if name == "plot_bar":
                return board.plot_bar(arguments.get("countries") or [], arguments.get("columns") or [], arguments.get("years") or [], arguments.get("title") or "")
        except (KeyError, TypeError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": False, "error": "Неизвестный инструмент"}

    text = run_tool_loop(
        model,
        tools,
        execute,
        [SystemMessage(content=ANALYST), HumanMessage(content=_child_message(task, expected, context) + f"\n\nФайл данных: {csv_path.name}")],
        limit=12,
        journal=journal,
        session_id=session_id,
        parent_id=parent_id,
        role="data_analyst",
        ready=lambda: board.calculations >= 1 and {chart["kind"] for chart in board.charts} >= {"line", "bar"},
    )
    _complete_charts(board, journal, session_id, parent_id)
    notes = _parse(text, AnalystNotes) or AnalystNotes()
    charts = _with_notes(board.charts, notes.chart_notes)
    return {
        "ok": True,
        "status": "ok",
        "summary": notes.summary,
        "limits": notes.limits,
        "open_questions": notes.open_questions,
        "metrics": board.metrics,
        "charts": charts,
    }


def _researcher(task, expected, context, session_id, parent_id, journal, model, web_unavailable) -> dict:
    if web_unavailable:
        journal.add(kind="session", status="started", session_id=session_id, parent_id=parent_id, role="web_researcher")
        journal.add(
            kind="tool",
            status="error",
            session_id=session_id,
            parent_id=parent_id,
            role="web_researcher",
            tool="web_search",
            arguments={"query": task[:180]},
            summary="Веб-поиск недоступен.",
        )
        journal.add(kind="stop", status="error", session_id=session_id, parent_id=parent_id, role="web_researcher", reason="web_unavailable")
        return {
            "ok": False,
            "status": "error",
            "error": "Веб-поиск недоступен.",
            "facts": [],
            "unconfirmed": ["Поиск в интернете для этого прогона отключен."],
            "queries": [],
        }
    board = {"queries": [], "urls": set(), "pages": [], "dates": {}, "searches": 0, "reads": 0}
    tools = _research_tools()

    def execute(name: str, arguments: dict):
        if name == "web_search":
            if board["searches"] >= 3:
                return {"ok": False, "error": "Поисковых запросов достаточно. Прочитай страницы или верни JSON."}
            board["searches"] += 1
            found = web_search(str(arguments.get("query") or ""))
            if found.get("ok"):
                board["queries"].append(found["query"])
                for item in found["results"]:
                    board["urls"].add(item["url"])
                    if item.get("published"):
                        board["dates"][item["url"]] = item["published"]
            return found
        if name == "read_page":
            if board["reads"] >= 3:
                return {"ok": False, "error": "Страниц достаточно. Верни JSON."}
            board["reads"] += 1
            page = read_page(str(arguments.get("url") or ""))
            if page.get("ok"):
                board["urls"].add(page["url"])
                board["pages"].append(page)
                if page.get("published"):
                    board["dates"][page["url"]] = page["published"]
            return page
        return {"ok": False, "error": "Неизвестный инструмент"}

    text = run_tool_loop(
        model,
        tools,
        execute,
        [SystemMessage(content=RESEARCHER), HumanMessage(content=_child_message(task, expected, context))],
        limit=SUB_STEPS,
        journal=journal,
        session_id=session_id,
        parent_id=parent_id,
        role="web_researcher",
        ready=lambda: len(board["pages"]) >= 3,
    )
    notes = _parse(text, WebNotes) or WebNotes()
    facts = [fact.model_dump() for fact in notes.facts if fact.url in board["urls"]]
    dropped = [fact.url for fact in notes.facts if fact.url not in board["urls"]]
    unconfirmed = list(notes.unconfirmed)
    if dropped:
        unconfirmed.append("Отброшены ссылки, которых не было в поиске или чтении страниц.")
    if not facts:
        for page in board["pages"][:3]:
            facts.append(
                {
                    "fact": page["text"][:400],
                    "relation": "Фрагмент прочитанной страницы.",
                    "url": page["url"],
                    "source": page.get("title") or page["url"],
                    "published": page.get("published") or "",
                    "hypothesis": True,
                }
            )
    for fact in facts:
        if not fact.get("published"):
            fact["published"] = board["dates"].get(fact["url"], "")
        if _causal(fact.get("fact") or "", fact.get("relation") or ""):
            fact["hypothesis"] = True
    status = "ok"
    return {
        "ok": status == "ok",
        "status": status,
        "error": "Веб-поиск недоступен." if web_unavailable else "",
        "facts": facts,
        "unconfirmed": unconfirmed,
        "queries": board["queries"],
    }


def _complete_charts(board: AnalystBoard, journal: Journal, session_id: str, parent_id: str) -> None:
    kinds = {chart["kind"] for chart in board.charts}
    if {"line", "bar"} <= kinds:
        return
    countries = []
    columns = []
    years = []
    by_label = {label: column for column, label in LABELS.items()}
    for metric in board.metrics:
        group = str(metric.get("group") or "")
        if group and group not in countries:
            countries.append(group)
        label = str(metric.get("label") or "").removeprefix("Изменение: ")
        label = label.split(",")[0] + "," + label.split(",")[1] if label.count(",") else label
        column = by_label.get(label) or by_label.get(str(metric.get("label") or ""))
        if column is None:
            for known, name in by_label.items():
                if known in str(metric.get("label") or "") and name not in columns:
                    column = name
                    break
        if column and column not in columns:
            columns.append(column)
        for match in re.findall(r"\d{4}", str(metric.get("period") or "")):
            year = int(match)
            if year not in years:
                years.append(year)
    if not countries:
        countries = [str(country) for country in board.frame["country"].dropna().unique()][:4]
    if not columns:
        columns = ["renewables_share_elec"]
    if len(years) < 2 and "year" in board.frame.columns:
        years = [int(board.frame["year"].min()), int(board.frame["year"].max())]
    start, end = min(years), max(years)
    if "line" not in kinds:
        outcome = board.plot_line(countries, columns[0], start, end, "")
        _journal_chart(journal, session_id, parent_id, "plot_line", {"countries": countries, "column": columns[0], "year_from": start, "year_to": end}, outcome)
    if "bar" not in {chart["kind"] for chart in board.charts}:
        bar_years = [start, end] if start != end else [end]
        outcome = board.plot_bar(countries, columns[:6], bar_years, "")
        _journal_chart(journal, session_id, parent_id, "plot_bar", {"countries": countries, "columns": columns[:6], "years": bar_years}, outcome)


def _journal_chart(journal: Journal, session_id: str, parent_id: str, tool: str, arguments: dict, outcome: dict) -> None:
    journal.add(
        kind="tool",
        status="ok" if outcome.get("ok") else "error",
        session_id=session_id,
        parent_id=parent_id,
        role="data_analyst",
        tool=tool,
        arguments=arguments,
        summary="График построен по уже посчитанным столбцам.",
    )


def _causal(*parts: str) -> bool:
    return bool(_CAUSAL.search(" ".join(parts)))


def _source_for(csv_path: Path) -> dict:
    if csv_path.resolve() == DATA_CSV.resolve() and SOURCE_PATH.is_file():
        return json.loads(SOURCE_PATH.read_text(encoding="utf-8"))
    frame = load_table(csv_path)
    countries = []
    if "country" in frame.columns:
        for country, group in frame.groupby("country"):
            code = str(group["iso_code"].iloc[0]) if "iso_code" in group.columns else ""
            countries.append({"country": str(country), "iso_code": code})
    years = frame["year"].dropna() if "year" in frame.columns else []
    period = [int(years.min()), int(years.max())] if len(years) else ["", ""]
    return {
        "title": f"Загруженный файл {csv_path.name}",
        "fetched": date.today().isoformat(),
        "countries": countries,
        "period": period,
        "csv_url": "",
        "repository": csv_path.name,
    }


def _child_message(task: str, expected: str, context: str) -> str:
    return f"Поручение:\n{task}\n\nОжидаемый результат:\n{expected}\n\nКонтекст координатора:\n{context or 'нет'}"


def _delegate_tool():
    @tool("delegate", args_schema=DelegationArgs)
    def delegate(agent: str, task: str, expected: str, context: str = "") -> str:
        """Передает поручение субагенту и возвращает его результат."""
        return agent

    return delegate


def _finish_tool():
    @tool("finish", args_schema=FinishArgs)
    def finish(title: str, summary: str, analysis: str, external: str, discussion: str, conclusions: str, limitations: str, further: str) -> str:
        """Сохраняет итоговый отчет по уже полученным результатам."""
        return title

    return finish


def _analyst_tools():
    @tool("describe_table", args_schema=_DescribeArgs)
    def describe_table(note: str = "") -> str:
        """Показывает столбцы, пропуски, страны и годы файла."""
        return note

    @tool("aggregate", args_schema=_AggregateArgs)
    def aggregate(countries: list[str], year_from: int, year_to: int, columns: list[str], operation: str = "mean") -> str:
        """Считает mean, min или max по странам за интервал лет."""
        return operation

    @tool("compare_years", args_schema=_CompareArgs)
    def compare_years(countries: list[str], year_a: int, year_b: int, columns: list[str]) -> str:
        """Сравнивает показатели двух лет и считает разницу."""
        return str(year_a)

    @tool("changes", args_schema=_ChangesArgs)
    def changes(countries: list[str], column: str, year_from: int, year_to: int) -> str:
        """Считает изменение показателя от начала интервала к концу и самый резкий годовой шаг."""
        return column

    @tool("plot_line", args_schema=_LineArgs)
    def plot_line(countries: list[str], column: str, year_from: int, year_to: int, title: str) -> str:
        """Строит линейный график динамики показателя."""
        return title

    @tool("plot_bar", args_schema=_BarArgs)
    def plot_bar(countries: list[str], columns: list[str], years: list[int], title: str) -> str:
        """Строит столбчатую диаграмму сравнения стран или долей."""
        return title

    return [describe_table, aggregate, compare_years, changes, plot_line, plot_bar]


def _research_tools():
    @tool("web_search", args_schema=_SearchArgs)
    def search(query: str) -> str:
        """Ищет страницы по запросу и возвращает заголовки, ссылки и фрагменты."""
        return query

    @tool("read_page", args_schema=_ReadArgs)
    def read(url: str) -> str:
        """Читает текст публичной страницы по адресу из выдачи."""
        return url

    return [search, read]


def _parse(text: str, model):
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return model.model_validate(json.loads(text[start : end + 1]))
    except (json.JSONDecodeError, ValidationError):
        return None


def _with_notes(charts: list[dict], notes) -> list[dict]:
    by_path = {note.path: note.explanation for note in notes if note.path}
    merged = []
    for chart in charts:
        item = dict(chart)
        if by_path.get(item["path"]) and not item.get("explanation"):
            item["explanation"] = by_path[item["path"]]
        merged.append(item)
    return merged


def _brief(result: dict) -> str:
    if result.get("status") == "error" and not result.get("facts") and not result.get("metrics"):
        return result.get("error") or "Поручение не выполнено."
    chunks = [result.get("summary") or ""]
    metrics = result.get("metrics") or []
    if metrics:
        grouped: dict[str, list] = {}
        preferred = [item for item in metrics if str(item.get("label") or "").startswith("Изменение")] or metrics
        for item in preferred:
            grouped.setdefault(str(item.get("group") or ""), []).append(item)
        parts = []
        for group, items in grouped.items():
            parts.append(group + ": " + ", ".join(f"{item['label']} {item['period']}={item['value']}" for item in items[:4]))
        chunks.append("Показатели: " + "; ".join(parts))
    if result.get("open_questions"):
        chunks.append("Вопросы: " + "; ".join(result["open_questions"]))
    if result.get("facts"):
        chunks.append("Источники: " + "; ".join(fact["url"] for fact in result["facts"][:5]))
    if result.get("unconfirmed"):
        chunks.append("Не подтверждено: " + "; ".join(result["unconfirmed"]))
    if result.get("error"):
        chunks.append(result["error"])
    return "\n".join(chunk for chunk in chunks if chunk)[:2000]


def _brief_payload(result: dict) -> dict:
    payload = {
        "ok": result.get("ok", True),
        "status": result.get("status", "ok"),
        "summary": _brief(result),
        "charts": [{"title": chart.get("title"), "kind": chart.get("kind"), "path": chart.get("path")} for chart in result.get("charts") or []],
        "open_questions": result.get("open_questions") or [],
        "facts": result.get("facts") or [],
        "unconfirmed": result.get("unconfirmed") or [],
    }
    if result.get("error"):
        payload["error"] = result["error"]
    return payload
