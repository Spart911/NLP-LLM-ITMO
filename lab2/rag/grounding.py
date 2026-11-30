"""Общий шаг ответа: контекст, один вызов модели, проверка ссылок."""

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

from rag.chunks import Chunk
from rag.config import K, MAX_CONTEXT_CHARS
from rag.schema import GroundedAnswer, validate_answer

_SYSTEM = """Ты отвечаешь на вопросы по документации PostgreSQL 17 об индексах и EXPLAIN.
Используй только фрагменты из сообщения. Не добавляй измерения, размеры данных и настройки, которых в фрагментах нет.
Если фрагменты подтверждают только часть ответа, так и напиши. Если ответа в них нет, не подменяй его общим знанием.

В тексте ответа не пересказывай идентификаторы. Идентификаторы перечисли только в source_ids.
Каждое утверждение полного или частичного ответа должно опираться на эти фрагменты.

{format_instructions}"""


def build_answer_chain(llm):
    parser = PydanticOutputParser(pydantic_object=GroundedAnswer)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", _SYSTEM),
            ("human", "Вопрос: {question}\n\nФрагменты:\n{context}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())
    return prompt | llm | parser


def pack_chunks(
    chunks: list[Chunk],
    scores: dict[str, float] | None = None,
    priority: dict[str, int] | None = None,
) -> list[Chunk]:
    ordered = sorted(
        chunks,
        key=lambda chunk: (
            -(priority or {}).get(chunk.id, 0),
            -(scores or {}).get(chunk.id, 0.0),
        ),
    )
    selected: list[Chunk] = []
    total = 0
    for chunk in ordered:
        if len(selected) >= K:
            break
        size = len(chunk.text)
        if total + size > MAX_CONTEXT_CHARS and selected:
            continue
        selected.append(chunk)
        total += size
    return selected


def format_context(chunks: list[Chunk]) -> str:
    blocks: list[str] = []
    for chunk in chunks:
        blocks.append(
            f"[{chunk.id}] {chunk.title}\n"
            f"{chunk.path}:{chunk.start_line}-{chunk.end_line}\n"
            f"{chunk.url}\n"
            f"{chunk.text}"
        )
    return "\n\n".join(blocks)


def cite(chunks: list[Chunk], source_ids: list[str]) -> list[dict]:
    by_id = {chunk.id: chunk for chunk in chunks}
    sources: list[dict] = []
    for source_id in source_ids:
        chunk = by_id.get(source_id)
        if chunk is None:
            continue
        sources.append(
            {
                "id": chunk.id,
                "title": chunk.title,
                "path": chunk.path,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "url": chunk.url,
            }
        )
    return sources


def answer_from_chunks(question: str, chunks: list[Chunk], llm) -> dict:
    if not chunks:
        return {
            "answer": "Поиск не вернул фрагментов документации.",
            "source_ids": [],
            "sources": [],
            "status": "empty_retrieval",
            "validation": "пустая выдача",
            "llm_called": False,
            "context_ids": [],
        }
    chain = build_answer_chain(llm)
    allowed = {chunk.id for chunk in chunks}
    try:
        parsed = chain.invoke({"question": question, "context": format_context(chunks)})
    except OutputParserException as exc:
        return {
            "answer": "Ответ модели не удалось разобрать.",
            "source_ids": [],
            "sources": [],
            "status": "validation_error",
            "validation": str(exc),
            "llm_called": True,
            "context_ids": sorted(allowed),
        }
    problem = validate_answer(parsed, allowed)
    if problem is not None:
        return {
            "answer": "Ответ модели не прошел проверку ссылок.",
            "source_ids": list(parsed.source_ids),
            "sources": [],
            "status": "validation_error",
            "validation": problem,
            "llm_called": True,
            "context_ids": sorted(allowed),
        }
    return {
        "answer": parsed.answer.strip(),
        "source_ids": list(parsed.source_ids),
        "sources": cite(chunks, list(parsed.source_ids)),
        "status": parsed.status,
        "validation": "ok",
        "llm_called": True,
        "context_ids": [chunk.id for chunk in chunks],
    }
