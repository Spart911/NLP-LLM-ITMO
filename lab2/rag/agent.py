"""Агент сам выбирает способ поиска и останавливается по лимиту вызовов."""

import time

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from rag.config import AGENT_TOOL_LIMIT, AGENT_TURN_LIMIT, FULLTEXT_LIMIT, GREP_LIMIT, K
from rag.grounding import answer_from_chunks, pack_chunks
from rag.index import CorpusIndex, Encoder
from rag.llm import message_text
from rag.tools import grep_corpus, list_dir, read_file, search_docs, search_fulltext

_SYSTEM = """Ты ищешь ответ в локальной документации PostgreSQL 17 об индексах и EXPLAIN.
Сведения вне корпуса не добавляй. Имя файла в списке каталога само по себе ничего не подтверждает.

Инструменты:
- search_docs — близость по смыслу, когда формулировка не повторяет термины документации.
- search_fulltext — несколько предметных слов.
- grep_corpus — точная команда или имя, например EXPLAIN ANALYZE.
- list_dir — посмотреть каталог indexes или query-plans.
- read_file — прочитать выбранный файл или диапазон строк.

После каждого результата реши, хватает ли его, нужно ли уточнить запрос или сменить способ поиска.
В поле reason коротко объясняй, зачем следующий вызов.
Когда источников достаточно или их больше нет, остановись и напиши, что поиск закончен. Не выдумывай итоговый JSON на этом шаге.
"""


class SearchArgs(BaseModel):
    query: str = Field(description="Поисковая фраза")
    reason: str = Field(default="", description="Зачем этот вызов")


class GrepArgs(BaseModel):
    pattern: str = Field(description="Буквальная строка или регулярное выражение")
    directory: str = Field(default="", description="Каталог внутри корпуса, можно оставить пустым")
    reason: str = Field(default="", description="Зачем этот вызов")


class ListArgs(BaseModel):
    path: str = Field(default=".", description="Каталог внутри корпуса: indexes, query-plans или .")
    reason: str = Field(default="", description="Зачем этот вызов")


class ReadArgs(BaseModel):
    path: str = Field(description="Относительный путь файла, например indexes/unique-indexes.md")
    start_line: int | None = Field(default=None, description="Первая строка")
    end_line: int | None = Field(default=None, description="Последняя строка")
    reason: str = Field(default="", description="Зачем этот вызов")


def run_agent_question(question: str, index: CorpusIndex, encoder: Encoder, llm) -> dict:
    started = time.perf_counter()
    journal: list[dict] = []
    gathered: dict[str, object] = {}
    scores: dict[str, float] = {}
    priority: dict[str, int] = {}
    tool_calls: list[str] = []
    llm_calls = 0
    bound = llm.bind_tools(_tool_specs())
    messages = [
        SystemMessage(content=_SYSTEM),
        HumanMessage(content=question),
    ]
    stop = "model_answered"
    for _turn in range(AGENT_TURN_LIMIT):
        response = bound.invoke(messages)
        llm_calls += 1
        messages.append(response)
        calls = response.tool_calls or []
        note = message_text(response)
        journal.append(
            {
                "kind": "model",
                "note": note,
                "tool_calls": [{"name": call["name"], "arguments": call.get("args") or {}} for call in calls],
            }
        )
        if not calls:
            stop = "model_answered"
            break
        for call in calls:
            if len(tool_calls) >= AGENT_TOOL_LIMIT:
                stop = "tool_limit"
                messages.append(
                    ToolMessage(content="Лимит вызовов инструментов исчерпан.", tool_call_id=call["id"])
                )
                continue
            outcome = _execute(call, index, encoder)
            tool_calls.append(call["name"])
            rank = {"search_docs": 1, "search_fulltext": 1, "grep_corpus": 2, "read_file": 3}.get(call["name"], 0)
            for chunk in outcome.get("chunks") or []:
                gathered[chunk.id] = chunk
                scores[chunk.id] = max(scores.get(chunk.id, 0.0), outcome.get("scores", {}).get(chunk.id, 0.0))
                priority[chunk.id] = max(priority.get(chunk.id, 0), rank)
            for chunk_id in outcome.get("chunk_ids") or []:
                if chunk_id in index.by_id:
                    gathered.setdefault(chunk_id, index.by_id[chunk_id])
                    priority[chunk_id] = max(priority.get(chunk_id, 0), rank)
            journal.append(
                {
                    "kind": "tool",
                    "tool": call["name"],
                    "arguments": call.get("args") or {},
                    "ok": outcome["ok"],
                    "chunk_ids": outcome.get("chunk_ids") or [],
                    "locations": outcome.get("locations") or [],
                    "summary": outcome["summary"],
                }
            )
            messages.append(ToolMessage(content=outcome["summary"], tool_call_id=call["id"]))
        if len(tool_calls) >= AGENT_TOOL_LIMIT:
            stop = "tool_limit"
            break
    else:
        stop = "turn_limit"
    selected = pack_chunks(list(gathered.values()), scores, priority)
    grounded = answer_from_chunks(question, selected, llm)
    if grounded["llm_called"]:
        llm_calls += 1
    journal.append({"kind": "stop", "reason": stop})
    grounded.update(
        {
            "question": question,
            "retrieved_ids": list(gathered),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "mode": "agent",
            "journal": journal,
            "tool_calls": tool_calls,
            "llm_calls": llm_calls,
            "stop_reason": stop,
        }
    )
    return grounded


def _execute(call: dict, index: CorpusIndex, encoder: Encoder) -> dict:
    name = call["name"]
    args = call.get("args") or {}
    try:
        if name == "search_docs":
            vector = encoder.encode_query(str(args.get("query") or ""))
            return search_docs(index, str(args.get("query") or ""), vector, K)
        if name == "search_fulltext":
            return search_fulltext(index, str(args.get("query") or ""), FULLTEXT_LIMIT)
        if name == "grep_corpus":
            return grep_corpus(index, str(args.get("pattern") or ""), str(args.get("directory") or "") or None, GREP_LIMIT)
        if name == "list_dir":
            return list_dir(str(args.get("path") or "."))
        if name == "read_file":
            return read_file(
                index,
                str(args.get("path") or ""),
                _line(args.get("start_line")),
                _line(args.get("end_line")),
            )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc), "summary": str(exc), "chunk_ids": [], "locations": []}
    return {"ok": False, "error": "Неизвестный инструмент", "summary": "Неизвестный инструмент", "chunk_ids": [], "locations": []}


def _line(value) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _tool_specs():
    @tool("search_docs", args_schema=SearchArgs)
    def search_docs_tool(query: str, reason: str = "") -> str:
        """Ранжирует фрагменты по близости эмбеддингов."""
        return query

    @tool("search_fulltext", args_schema=SearchArgs)
    def search_fulltext_tool(query: str, reason: str = "") -> str:
        """Ищет фрагменты по словам в полнотекстовом индексе."""
        return query

    @tool("grep_corpus", args_schema=GrepArgs)
    def grep_corpus_tool(pattern: str, directory: str = "", reason: str = "") -> str:
        """Ищет буквальную строку или регулярное выражение в Markdown-файлах."""
        return pattern

    @tool("list_dir", args_schema=ListArgs)
    def list_dir_tool(path: str = ".", reason: str = "") -> str:
        """Показывает файлы и каталоги внутри корпуса."""
        return path

    @tool("read_file", args_schema=ReadArgs)
    def read_file_tool(path: str, start_line: int | None = None, end_line: int | None = None, reason: str = "") -> str:
        """Читает файл корпуса или диапазон его строк."""
        return path

    return [search_docs_tool, search_fulltext_tool, grep_corpus_tool, list_dir_tool, read_file_tool]
