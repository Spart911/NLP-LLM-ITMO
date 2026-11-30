"""Клиент чат-модели. Ключ и адрес провайдера берутся из окружения."""

from typing import Any

from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from rag.config import get_settings


def reasoning_body(*, thinking: bool) -> dict[str, Any]:
    if thinking:
        return {"enabled": True, "effort": "low", "exclude": False}
    return {"enabled": False, "effort": "none"}


class DocsChatModel(ChatOpenAI):
    """Сохраняет рассуждение отдельно от текста ответа.

    Разбор JSON читает только content. Текст рассуждения остается в
    additional_kwargs и в ответ ассистента не подмешивается.
    """

    def _create_chat_result(
        self,
        response: dict | Any,
        generation_info: dict | None = None,
    ):
        result = super()._create_chat_result(response, generation_info)
        payload = response if isinstance(response, dict) else response.model_dump()
        try:
            raw_message = payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            return result
        reasoning = _reasoning_text(raw_message)
        if reasoning and result.generations:
            message = result.generations[0].message
            message.additional_kwargs = {
                **message.additional_kwargs,
                "reasoning": reasoning,
            }
        return result


def build_chat_model(*, max_tokens: int = 900) -> DocsChatModel:
    settings = get_settings()
    return DocsChatModel(
        model=settings.model,
        api_key=settings.api_key,
        base_url=settings.base_url,
        temperature=0,
        max_tokens=max_tokens,
        timeout=90,
        max_retries=1,
        extra_body={"reasoning": reasoning_body(thinking=False)},
    )


def message_text(message: AIMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content.strip()
    chunks: list[str] = []
    for block in content:
        if isinstance(block, str):
            chunks.append(block)
        elif isinstance(block, dict):
            text = block.get("text") or block.get("content")
            if isinstance(text, str):
                chunks.append(text)
    return "".join(chunks).strip()


def _reasoning_text(raw_message: dict) -> str | None:
    value = raw_message.get("reasoning")
    if value is None:
        value = raw_message.get("reasoning_content")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None
