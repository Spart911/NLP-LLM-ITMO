"""Проверки расчетов, изоляции сессий и сборки отчета без живой модели."""

import tempfile
import unittest
from pathlib import Path

from langchain_core.messages import AIMessage

from energy.agents import run_request
from energy.config import DATA_CSV, LAB_ROOT
from energy.data_tools import AnalystBoard, _bar_pivot
from energy.dataset import select_countries
from energy.dataset import resolve_data
from energy.document import build_html
from energy.journal import Journal
from energy.loop import run_tool_loop
from energy.web_tools import read_page, web_search


class Scripted:
    def __init__(self, replies: list) -> None:
        self.replies = list(replies)
        self.seen: list[list] = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.seen.append(list(messages))
        if not self.replies:
            raise AssertionError("Модель вызвана лишний раз")
        return self.replies.pop(0)


def _call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


class DataTests(unittest.TestCase):
    def test_changes_and_other_country(self) -> None:
        board = AnalystBoard(DATA_CSV, Path(tempfile.mkdtemp()))
        described = board.describe()
        self.assertEqual(described["rows"], 42)
        self.assertEqual(described["years"], [2010, 2023])
        changed = board.changes(["Germany"], "renewables_share_elec", 2010, 2023)
        row = changed["rows"][0]
        self.assertEqual(row["from_year"], 2010)
        self.assertEqual(row["to_year"], 2023)
        self.assertGreater(row["delta"], 30)
        line = board.plot_line(["Germany", "France", "Poland"], "renewables_share_elec", 2010, 2023, "Доля ВИЭ")
        bar = board.plot_bar(
            ["Germany", "France", "Poland"],
            ["coal_share_elec", "nuclear_share_elec", "renewables_share_elec"],
            [2023],
            "Структура 2023",
        )
        self.assertEqual(line["chart"]["kind"], "line")
        self.assertEqual(bar["chart"]["kind"], "bar")
        self.assertTrue(Path(line["chart"]["path"]).is_file())
        self.assertFalse(board.plot_line(["Germany"], "coal_share_elec", 2010, 2023, "Еще одна линия")["ok"])
        self.assertFalse(board.plot_bar(["Germany"], ["coal_share_elec"], [2023], "Еще столбцы")["ok"])
        both_years = AnalystBoard(DATA_CSV, Path(tempfile.mkdtemp()))
        compared = both_years.plot_bar(
            ["Germany", "France", "Poland"],
            ["coal_share_elec", "gas_share_elec", "nuclear_share_elec", "renewables_share_elec"],
            [2020, 2023],
            "только газ",
        )
        self.assertEqual(compared["chart"]["series"], ["Уголь, %", "Газ, %", "Атомная генерация, %", "ВИЭ, %"])
        self.assertIn("2020", compared["chart"]["title"])
        self.assertIn("2023", compared["chart"]["title"])
        self.assertNotIn("только газ", compared["chart"]["title"])
        span = AnalystBoard(DATA_CSV, Path(tempfile.mkdtemp()))
        many_years = span.plot_bar(["Germany", "France", "Poland"], ["renewables_share_elec"], [2010, 2015, 2020, 2023], "ключевые годы")
        self.assertIn("2010, 2015, 2020 и 2023", many_years["chart"]["title"])
        endpoints = span.plot_line(["Germany"], "coal_share_elec", 2010, 2023, "линия")
        self.assertEqual(endpoints["chart"]["kind"], "line")
        wide = AnalystBoard(DATA_CSV, Path(tempfile.mkdtemp()))
        ends = wide.plot_bar(
            ["Germany"],
            ["coal_share_elec", "gas_share_elec", "nuclear_share_elec", "renewables_share_elec"],
            [2010, 2015, 2020, 2023],
            "промежуточные годы",
        )
        self.assertIn("2010 и 2023", ends["chart"]["title"])
        self.assertNotIn("2015", ends["chart"]["title"])
        columns = ["gas_share_elec", "coal_share_elec", "nuclear_share_elec", "renewables_share_elec"]
        pivot = _bar_pivot(select_countries(both_years.frame, ["Poland"]), columns, [2020, 2023])
        self.assertEqual(list(pivot.columns), columns)
        self.assertGreater(pivot.loc["Poland 2020", "coal_share_elec"], 60)
        self.assertLess(pivot.loc["Poland 2020", "gas_share_elec"], 15)

    def test_missing_charts_follow_the_metrics(self) -> None:
        from energy.agents import _complete_charts
        from energy.journal import Journal

        board = AnalystBoard(DATA_CSV, Path(tempfile.mkdtemp()))
        board.changes(["Germany", "France", "Poland"], "coal_share_elec", 2010, 2023)
        board.changes(["Germany", "France", "Poland"], "renewables_share_elec", 2010, 2023)
        journal = Journal()
        _complete_charts(board, journal, "data_analyst-1", "main")
        self.assertEqual({chart["kind"] for chart in board.charts}, {"line", "bar"})
        self.assertEqual([event["tool"] for event in journal.events], ["plot_line", "plot_bar"])
        self.assertIn("Уголь, %", board.charts[1]["series"])
        self.assertIn("ВИЭ, %", board.charts[1]["series"])
        foreign = LAB_ROOT / "data" / "extra-test.csv"
        try:
            foreign.write_text("country,iso_code,year,renewables_share_elec\nSpain,ESP,2020,40\n", encoding="utf-8")
            extra = AnalystBoard(foreign, Path(tempfile.mkdtemp()))
            aggregated = extra.aggregate(["Spain"], 2020, 2020, ["renewables_share_elec"], "mean")
            self.assertEqual(aggregated["rows"][0]["renewables_share_elec"], 40.0)
        finally:
            foreign.unlink(missing_ok=True)

    def test_path_stays_inside_the_lab(self) -> None:
        with self.assertRaises(ValueError):
            resolve_data(LAB_ROOT.parent / ".env")


class LoopTests(unittest.TestCase):
    def test_step_limit_stops_the_session(self) -> None:
        journal = Journal()
        model = Scripted([_call("ping", {}, "1"), _call("ping", {}, "2"), AIMessage(content='{"ok": true}')])
        text = run_tool_loop(
            model,
            [],
            lambda name, arguments: {"ok": True},
            [],
            limit=2,
            journal=journal,
            session_id="child",
            parent_id="main",
            role="data_analyst",
        )
        self.assertIn("ok", text)
        self.assertEqual(journal.events[-1]["reason"], "step_limit")
        self.assertEqual(journal.events[-1]["parent_id"], "main")

    def test_ready_answers_before_the_limit(self) -> None:
        journal = Journal()
        state = {"done": False}

        def execute(name: str, arguments: dict):
            state["done"] = True
            return {"ok": True}

        model = Scripted([_call("ping", {}, "1"), AIMessage(content='{"summary": "готово"}')])
        text = run_tool_loop(
            model,
            [],
            execute,
            [],
            limit=8,
            journal=journal,
            session_id="child",
            parent_id="main",
            role="data_analyst",
            ready=lambda: state["done"],
        )
        self.assertIn("готово", text)
        self.assertEqual(journal.events[-1]["reason"], "model_answered")
        self.assertFalse(model.replies)


class WebTests(unittest.TestCase):
    def test_disabled_search_and_closed_addresses(self) -> None:
        disabled = web_search("energy policy", enabled=False)
        self.assertFalse(disabled["ok"])
        self.assertIn("недоступен", disabled["error"])
        for url in ("file:///etc/passwd", "http://127.0.0.1/secret", "http://10.0.0.5/"):
            page = read_page(url)
            self.assertFalse(page["ok"])
        page = read_page("https://example.test/energy", opener=lambda url: (url, "text/html", b"<html><title>Example</title><body>Coal phase-out 2023</body></html>"))
        self.assertTrue(page["ok"])
        self.assertIn("Coal phase-out", page["text"])


class InterfaceTests(unittest.TestCase):
    def test_page_only_starts_the_coordinator(self) -> None:
        page = (LAB_ROOT / "energy" / "static" / "index.html").read_text(encoding="utf-8")
        server = (LAB_ROOT / "energy" / "ui.py").read_text(encoding="utf-8")
        self.assertIn("/api/ask", page)
        self.assertIn("renderArticle", page)
        self.assertIn("renderTrace", page)
        self.assertNotIn("/api/delegate", page)
        self.assertNotIn("<select", page)
        self.assertIn('!= "/api/ask"', server)
        self.assertNotIn("data_analyst", server)

    def test_saved_run_includes_the_journal(self) -> None:
        from energy.ui import saved_payload

        payload = saved_payload("full")
        self.assertIsNotNone(payload)
        self.assertIn("Сравни", payload["query"])
        roles = {event.get("role") for event in payload["events"]}
        self.assertIn("data_analyst", roles)
        self.assertIn("web_researcher", roles)
        self.assertTrue(any(event.get("kind") == "delegation" and event.get("context") for event in payload["events"]))

    def test_uploaded_csv_stays_inside_the_lab(self) -> None:
        from energy.ui import store_csv

        path = store_csv("country,iso_code,year,renewables_share_elec\nSpain,ESP,2020,40\n")
        self.assertIsNotNone(path)
        try:
            self.assertEqual(path.suffix, ".csv")
            self.assertTrue(LAB_ROOT.resolve() in path.resolve().parents)
            with self.assertRaises(ValueError):
                store_csv("country,iso_code\nSpain,ESP\n")
        finally:
            path.unlink(missing_ok=True)


class ReportTests(unittest.TestCase):
    def test_report_keeps_only_grounded_numbers_and_marks_causes(self) -> None:
        html = build_html(
            "Сравни 2010 и 2023",
            {
                "title": "Отчет",
                "summary": "ВИЭ Германии 54.7. Прогноз 280 ТВт·ч не из таблицы.",
                "analysis": "Уголь 42.1.",
                "external": "Остановлены 12 реакторов.",
                "discussion": "Это объясняет спад.",
                "conclusions": "Атом 1.4.",
                "limitations": "",
                "further": "",
            },
            [
                {
                    "metrics": [
                        {"label": "ВИЭ, %", "value": 54.7, "unit": "%", "period": "2023", "group": "Germany"},
                        {"label": "Уголь, %", "value": 42.1, "unit": "%", "period": "2010", "group": "Germany"},
                        {"label": "Атомная генерация, %", "value": 1.4, "unit": "%", "period": "2023", "group": "Germany"},
                    ],
                    "charts": [],
                }
            ],
            [
                {
                    "facts": [
                        {
                            "fact": "Реакторы остановлены.",
                            "relation": "Объясняет падение атома.",
                            "url": "https://en.wikipedia.org/wiki/Nuclear_power_in_Germany",
                            "source": "Wikipedia",
                            "published": "2026-11-30",
                            "hypothesis": False,
                        }
                    ]
                }
            ],
            web_unavailable=False,
        )
        self.assertIn("54.7", html)
        self.assertIn("42.1", html)
        self.assertIn("1.4", html)
        self.assertNotIn("280", html)
        self.assertNotIn("12 реакторов", html)
        self.assertIn("Гипотеза.", html)
        self.assertIn("гипотеза", html.lower())
        absolute = build_html(
            "Сравни 2010 и 2023",
            {"title": "Отчет", "summary": "Атомная генерация полностью выведена в 2023 г. Остаток 1.4.", "analysis": "", "external": "", "discussion": "", "conclusions": "", "limitations": "", "further": ""},
            [{"metrics": [{"label": "Атомная генерация, %", "value": 1.4, "unit": "%", "period": "2023", "group": "Germany"}], "charts": []}],
            [],
            web_unavailable=False,
        )
        self.assertNotIn("полностью выведена", absolute)
        self.assertIn("1.4", absolute)
        kept = build_html(
            "Сравни 2020 и 2023",
            {
                "title": "Отчет",
                "summary": "Рост ВИЭ на 10,3 п.п. Остановка 12 реакторов для инспекции.",
                "analysis": "",
                "external": "",
                "discussion": "",
                "conclusions": "Спад из-за закрытия Фесенхайма.",
                "limitations": "",
                "further": "",
            },
            [{"metrics": [{"label": "ВИЭ, %", "value": 10.3, "unit": "п.п.", "period": "2020–2023", "group": "Germany"}], "charts": []}],
            [],
            web_unavailable=False,
        )
        self.assertIn("10,3 п.п.", kept)
        self.assertNotIn("для инспекции", kept)
        self.assertIn("Это гипотеза.", kept)
        self.assertIn("Фесенхайм", kept)
    def test_coordinator_isolates_children_and_embeds_charts(self) -> None:
        query = "USER-QUERY-TOKEN сравни страны"
        model = Scripted(
            [
                _call(
                    "delegate",
                    {
                        "agent": "data_analyst",
                        "task": "Построй динамику ВИЭ и структуру 2023 года",
                        "expected": "Два графика и изменения",
                        "context": "",
                    },
                    "d1",
                ),
                _call(
                    "plot_line",
                    {
                        "countries": ["Germany", "France", "Poland"],
                        "column": "renewables_share_elec",
                        "year_from": 2010,
                        "year_to": 2023,
                        "title": "Доля ВИЭ",
                    },
                    "a1",
                ),
                _call(
                    "plot_bar",
                    {
                        "countries": ["Germany", "France", "Poland"],
                        "columns": ["coal_share_elec", "renewables_share_elec"],
                        "years": [2023],
                        "title": "Структура 2023",
                    },
                    "a2",
                ),
                AIMessage(content='{"summary": "Доля ВИЭ выросла.", "limits": [], "open_questions": ["Что произошло в Германии в 2023?"], "chart_notes": []}'),
                _call(
                    "delegate",
                    {
                        "agent": "web_researcher",
                        "task": "Найди решения по углю и атому в Германии около 2023 года",
                        "expected": "Ссылки",
                        "context": "Доля ВИЭ в Германии выросла, атомная генерация почти исчезла к 2023.",
                    },
                    "d2",
                ),
                _call(
                    "finish",
                    {
                        "title": "Энергия трех стран",
                        "summary": "ВИЭ выросли.",
                        "analysis": "Смотри таблицу показателей.",
                        "external": "Внешние страницы не открылись.",
                        "discussion": "Связь с политикой не проверена.",
                        "conclusions": "Структура изменилась.",
                        "limitations": "Поиск отключен.",
                        "further": "Добавить цены на топливо.",
                    },
                    "f1",
                ),
            ]
        )
        with tempfile.TemporaryDirectory() as folder:
            result = run_request(query, web_unavailable=True, llm=model, out_dir=Path(folder))
        analyst_messages = [batch for batch in model.seen if batch and "Файл данных" in _text(batch[-1])]
        self.assertTrue(analyst_messages)
        self.assertNotIn("USER-QUERY-TOKEN", _text(analyst_messages[0][-1]))
        roles = [event.get("role") for event in result["journal"] if event.get("kind") == "delegation"]
        self.assertIn("data_analyst", roles)
        self.assertIn("web_researcher", roles)
        self.assertIn("data:image/png;base64,", result["html"])
        self.assertIn("Веб-поиск был недоступен", result["html"])
        self.assertGreaterEqual(result["html"].count("<img "), 2)
        searches = [event for event in result["journal"] if event.get("tool") == "web_search"]
        self.assertEqual(searches, [searches[0]])
        self.assertEqual(searches[0]["status"], "error")
        self.assertFalse(model.replies)
        tasks = [event.get("task") for event in result["journal"] if event.get("kind") == "delegation"]
        self.assertTrue(any("2023" in (task or "") for task in tasks))


def _text(message) -> str:
    content = getattr(message, "content", "")
    return content if isinstance(content, str) else str(content)


if __name__ == "__main__":
    unittest.main()
