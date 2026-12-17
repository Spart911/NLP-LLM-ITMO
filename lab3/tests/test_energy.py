"""Проверки расчетов, изоляции сессий и сборки отчета без живой модели."""

import tempfile
import unittest
from pathlib import Path

from langchain_core.messages import AIMessage

from energy.agents import run_request
from energy.config import DATA_CSV, LAB_ROOT
from energy.data_tools import AnalystBoard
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
