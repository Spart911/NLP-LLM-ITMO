"""Схемы поручения и результатов субагентов."""

from typing import Literal

from pydantic import BaseModel, Field


class ChartNote(BaseModel):
    path: str = ""
    explanation: str = ""


class AnalystNotes(BaseModel):
    summary: str = ""
    limits: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    chart_notes: list[ChartNote] = Field(default_factory=list)


class Fact(BaseModel):
    fact: str
    relation: str = ""
    url: str
    source: str = ""
    published: str = ""
    hypothesis: bool = False


class WebNotes(BaseModel):
    facts: list[Fact] = Field(default_factory=list)
    unconfirmed: list[str] = Field(default_factory=list)


class DelegationArgs(BaseModel):
    agent: Literal["data_analyst", "web_researcher"] = Field(description="Исполнитель поручения")
    task: str = Field(description="Что сделать, своими словами")
    expected: str = Field(description="Какой результат нужен координатору")
    context: str = Field(default="", description="Только те сведения из прошлых результатов, которые нужны исполнителю")


class FinishArgs(BaseModel):
    title: str = Field(default="", description="Заголовок отчета")
    summary: str = Field(default="", description="Краткое резюме")
    analysis: str = Field(default="", description="Что показали расчеты, без новых чисел")
    external: str = Field(default="", description="Что нашлось во внешних источниках и чего подтвердить не удалось")
    discussion: str = Field(default="", description="Как внешние сведения связаны с расчетами. Причинность помечай как гипотезу")
    conclusions: str = Field(default="", description="Выводы")
    limitations: str = Field(default="", description="Ограничения данных и поиска")
    further: str = Field(default="", description="Что можно исследовать дальше")
