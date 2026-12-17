"""Цикл инструментов одной сессии. История этой сессии не уходит наружу."""

import json

from langchain_core.messages import HumanMessage, ToolMessage

from energy.journal import Journal
from energy.llm import message_text


def run_tool_loop(
    llm,
    tools: list,
    execute,
    messages: list,
    *,
    limit: int,
    journal: Journal,
    session_id: str,
    parent_id: str | None,
    role: str,
    should_stop=None,
    ready=None,
) -> str:
    journal.add(
        kind="session",
        status="started",
        session_id=session_id,
        parent_id=parent_id,
        role=role,
    )
    bound = llm.bind_tools(tools) if tools else llm
    calls = 0
    for _turn in range(limit):
        response = bound.invoke(messages)
        messages.append(response)
        pending = _calls(response)
        if not pending:
            journal.add(
                kind="stop",
                status="ok",
                session_id=session_id,
                parent_id=parent_id,
                role=role,
                reason="model_answered",
            )
            return message_text(response)
        for call in pending:
            if calls >= limit:
                messages.append(ToolMessage(content="Лимит шагов исчерпан.", tool_call_id=call["id"]))
                continue
            calls += 1
            arguments = _arguments(call.get("args"))
            try:
                outcome = execute(call["name"], arguments)
                status = "error" if isinstance(outcome, dict) and outcome.get("ok") is False else "ok"
                summary = _summary(outcome)
            except Exception as exc:  # noqa: BLE001
                status = "error"
                summary = str(exc)
                outcome = {"ok": False, "error": summary}
            journal.add(
                kind="tool",
                status=status,
                session_id=session_id,
                parent_id=parent_id,
                role=role,
                tool=call["name"],
                arguments=arguments,
                summary=summary,
            )
            messages.append(ToolMessage(content=_payload(outcome), tool_call_id=call["id"]))
            if should_stop is not None and should_stop():
                journal.add(
                    kind="stop",
                    status="ok",
                    session_id=session_id,
                    parent_id=parent_id,
                    role=role,
                    reason="finished",
                )
                return message_text(response)
        if ready is not None and ready():
            return _answer(
                llm,
                messages,
                journal,
                session_id=session_id,
                parent_id=parent_id,
                role=role,
                reason="model_answered",
                prompt="Инструментов достаточно. Верни JSON результата.",
            )
        if calls >= limit:
            break
    return _answer(
        llm,
        messages,
        journal,
        session_id=session_id,
        parent_id=parent_id,
        role=role,
        reason="step_limit",
        prompt="Лимит инструментов исчерпан. Верни JSON результата.",
    )


def _answer(llm, messages, journal, *, session_id, parent_id, role, reason, prompt) -> str:
    closing = llm.invoke(messages + [HumanMessage(content=prompt)])
    messages.append(closing)
    journal.add(
        kind="stop",
        status="ok",
        session_id=session_id,
        parent_id=parent_id,
        role=role,
        reason=reason,
    )
    return message_text(closing)


def _calls(message) -> list[dict]:
    calls = getattr(message, "tool_calls", None) or []
    ready = []
    for index, call in enumerate(calls):
        ready.append(
            {
                "name": call.get("name") or "",
                "args": call.get("args") or {},
                "id": call.get("id") or f"call-{index}",
            }
        )
    return ready


def _arguments(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw}
        return parsed if isinstance(parsed, dict) else {"raw": raw}
    return {}


def _summary(outcome) -> str:
    if isinstance(outcome, str):
        return outcome[:500]
    if isinstance(outcome, dict):
        if outcome.get("error"):
            return str(outcome["error"])[:500]
        return json.dumps(outcome, ensure_ascii=False)[:500]
    return str(outcome)[:500]


def _payload(outcome) -> str:
    if isinstance(outcome, str):
        return outcome
    return json.dumps(outcome, ensure_ascii=False)
