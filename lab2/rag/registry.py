"""Сценарии, которые запускаются из интерфейса и из командной строки."""

import json

from rag.config import RESULTS_ROOT
from rag.pipeline import ask_pipeline, mode_pipeline
from rag.runs import _compare_payload, _split_payload, run_agent, run_basic, run_compare, run_split


def show_split() -> dict:
    return run_split()


def show_basic() -> dict:
    return show_basic_from(run_basic())


def show_agent() -> dict:
    return show_agent_from(run_agent())


def show_compare() -> dict:
    basic_path = RESULTS_ROOT / "basic.json"
    agent_path = RESULTS_ROOT / "agent.json"
    if not basic_path.is_file() or not agent_path.is_file():
        return run_compare()
    basic = json.loads(basic_path.read_text(encoding="utf-8"))
    agent = json.loads(agent_path.read_text(encoding="utf-8"))
    run_compare()
    return _compare_payload(basic, agent)


def saved_view(flow_id: str) -> dict | None:
    if flow_id == "split":
        from rag.index import load_choice

        try:
            return _split_payload(load_choice())
        except RuntimeError:
            return None
    path = RESULTS_ROOT / f"{flow_id}.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if flow_id == "basic":
        return show_basic_from(payload)
    if flow_id == "agent":
        return show_agent_from(payload)
    if flow_id == "compare":
        basic = RESULTS_ROOT / "basic.json"
        agent = RESULTS_ROOT / "agent.json"
        if not basic.is_file() or not agent.is_file():
            return None
        return _compare_payload(
            json.loads(basic.read_text(encoding="utf-8")),
            json.loads(agent.read_text(encoding="utf-8")),
        )
    return None


def show_basic_from(payload: dict) -> dict:
    return {
        "rows": [
            {
                "id": record["id"],
                "status": record.get("status"),
                "verdict": record.get("verdict"),
                "seconds": record.get("elapsed_seconds"),
            }
            for record in payload["records"]
        ],
        "pipeline": mode_pipeline("basic", payload["records"]),
        "records": payload["records"],
    }


def show_agent_from(payload: dict) -> dict:
    return {
        "rows": [
            {
                "id": record["id"],
                "status": record.get("status"),
                "verdict": record.get("verdict"),
                "tools": ", ".join(record.get("tool_calls") or []),
                "seconds": record.get("elapsed_seconds"),
            }
            for record in payload["records"]
        ],
        "pipeline": mode_pipeline("agent", payload["records"]),
        "records": payload["records"],
        "demonstrations": payload.get("demonstrations") or [],
    }


def show_ask(question: str, mode: str) -> dict:
    from rag.runs import answer_question

    record = answer_question(question, mode)
    return {
        "answer": record.get("answer", ""),
        "status": record.get("status"),
        "sources": record.get("sources") or [],
        "elapsed_seconds": record.get("elapsed_seconds"),
        "pipeline": ask_pipeline(record),
        "record": record,
    }


FLOWS = (
    {
        "id": "split",
        "title": "Разбиение",
        "summary": "Три пробных вопроса на двух нарезках одного корпуса. Индексы к этому моменту уже построены.",
        "run": show_split,
    },
    {
        "id": "basic",
        "title": "Базовый режим",
        "summary": "Двенадцать вопросов: один векторный поиск, контекст и один вызов модели.",
        "run": show_basic,
    },
    {
        "id": "agent",
        "title": "Агентский режим",
        "summary": "Те же вопросы. Модель выбирает поиск, полнотекст, grep или чтение файла.",
        "run": show_agent,
    },
    {
        "id": "compare",
        "title": "Сравнение",
        "summary": "Сводка двух режимов и отчет с разбором журналов.",
        "run": show_compare,
    },
)

BY_ID = {item["id"]: item for item in FLOWS}
