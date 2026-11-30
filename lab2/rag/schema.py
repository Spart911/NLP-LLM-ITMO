"""Схема ответа, который можно проверить по переданным фрагментам."""

from typing import Literal

from pydantic import BaseModel, Field


class GroundedAnswer(BaseModel):
    answer: str = Field(description="Ответ на русском. Если сведений не хватает, коротко объясни, чего нет в корпусе.")
    source_ids: list[str] = Field(
        description="Идентификаторы фрагментов из переданного контекста. Пустой список, если ответа в корпусе нет."
    )
    status: Literal["answered", "partial", "insufficient_context"] = Field(
        description="answered — фрагменты подтверждают ответ целиком; partial — только часть; insufficient_context — ответа в корпусе нет."
    )


def validate_answer(parsed: GroundedAnswer, allowed: set[str]) -> str | None:
    unknown = [item for item in parsed.source_ids if item not in allowed]
    if unknown:
        return "В ответе есть идентификаторы, которых не было в контексте: " + ", ".join(unknown)
    if parsed.status in {"answered", "partial"} and not parsed.source_ids:
        return "Для полного или частичного ответа нужна хотя бы одна ссылка"
    if parsed.status in {"answered", "partial"} and not parsed.answer.strip():
        return "Пустой текст ответа"
    if parsed.status == "insufficient_context" and not parsed.answer.strip():
        return "Нужно коротко объяснить, каких сведений не хватает"
    return None
