"""Граф шагов для интерфейса."""


def split_pipeline(choice: dict) -> dict:
    scores = choice["scores"]
    return _graph(
        [
            ("docs", "Документы", "13 страниц PostgreSQL 17", _probe_trace(choice), 0, 0, "ok"),
            ("fixed", "Окно", f"{scores['fixed']} из {len(choice['probes'])}", "Фиксированный размер с перекрытием.", 1, 0, "ok"),
            ("structure", "Разделы", f"{scores['structure']} из {len(choice['probes'])}", "Нарезка по заголовкам.", 1, 1, "ok"),
            ("choice", "Выбор", choice["chosen"], choice["reason"], 2, 0, "ok"),
            ("fulltext", "BM25", "по выбранным фрагментам", "Полнотекстовый индекс строится после выбора разбиения.", 3, 0, "ok"),
        ],
        [("docs", "fixed"), ("docs", "structure"), ("fixed", "choice"), ("structure", "choice"), ("choice", "fulltext")],
    )


def mode_pipeline(mode: str, records: list[dict]) -> dict:
    failed = sum(1 for record in records if record.get("status") in {"error", "validation_error"})
    status = "error" if failed else "ok"
    if mode == "basic":
        nodes = [
            ("question", "Вопрос", "исходная формулировка", "Один и тот же текст уходит в поиск и в модель.", 0, 0, "ok"),
            ("search", "Векторный поиск", f"k по {len(records)} вопросам", "Один поиск на вопрос.", 1, 0, "ok"),
            ("context", "Контекст", "бюджет символов", "В промпт попадают только отобранные фрагменты и их идентификаторы.", 2, 0, "ok"),
            ("model", "Модель", "один вызов", "Пустая выдача модель не вызывает.", 3, 0, "ok"),
            ("check", "Проверка", f"ошибок {failed}", "Ссылки сверяются с идентификаторами контекста.", 4, 0, status),
        ]
        edges = [("question", "search"), ("search", "context"), ("context", "model"), ("model", "check")]
    else:
        nodes = [
            ("question", "Вопрос", "исходная формулировка", "Модель сама выбирает первый инструмент.", 0, 0, "ok"),
            ("tools", "Инструменты", "до 8 вызовов", "Векторный поиск, полнотекст, grep, каталог и чтение файла.", 1, 0, "ok"),
            ("state", "Состояние", "без дубликатов", "Фрагменты объединяются по идентификатору.", 2, 0, "ok"),
            ("model", "Ответ", "тот же бюджет", "В финальный контекст входит ограниченный набор фрагментов.", 3, 0, "ok"),
            ("check", "Проверка", f"ошибок {failed}", "Схема и ссылки те же, что в базовом режиме.", 4, 0, status),
        ]
        edges = [("question", "tools"), ("tools", "state"), ("state", "model"), ("model", "check")]
    return _graph(nodes, edges)


def compare_pipeline(basic: dict, agent: dict) -> dict:
    return _graph(
        [
            ("basic", "Базовый", f"полных {basic['full']}", f"Медиана {basic['median_seconds']} с.", 0, 0, "ok"),
            ("agent", "Агентский", f"полных {agent['full']}", f"Медиана {agent['median_seconds']} с.", 0, 1, "ok"),
            ("table", "Сравнение", "один набор вопросов", "Одинаковые модель, k и бюджет контекста.", 1, 0, "ok"),
        ],
        [("basic", "table"), ("agent", "table")],
    )


def ask_pipeline(record: dict) -> dict:
    if record.get("mode") == "agent":
        return _agent_ask(record)
    status = "error" if record.get("status") in {"error", "validation_error", "empty_retrieval"} else "ok"
    return _graph(
        [
            ("question", "Вопрос", "формулировка", record.get("question", ""), 0, 0, "ok"),
            ("search", "Поиск", f"{len(record.get('retrieved_ids') or [])} фрагментов", "\n".join(record.get("retrieved_ids") or []), 1, 0, "ok"),
            ("context", "Контекст", f"{len(record.get('context_ids') or [])} в промпте", "\n".join(record.get("context_ids") or []), 2, 0, "ok"),
            ("model", "Модель", record.get("status", ""), record.get("answer", ""), 3, 0, status),
            ("check", "Ссылки", record.get("validation", ""), _source_trace(record), 4, 0, status),
        ],
        [("question", "search"), ("search", "context"), ("context", "model"), ("model", "check")],
    )


def _agent_ask(record: dict) -> dict:
    nodes = [("question", "Вопрос", "формулировка", record.get("question", ""), 0, 0, "ok")]
    edges = []
    previous = "question"
    column = 1
    for index, event in enumerate(record.get("journal") or []):
        if event.get("kind") == "stop":
            node_id = "stop"
            title = "Стоп"
            summary = event.get("reason", "")
            trace = summary
        elif event.get("kind") == "tool":
            node_id = f"tool-{index}"
            title = event.get("tool", "инструмент")
            summary = ", ".join(event.get("chunk_ids") or []) or event.get("summary", "")[:80]
            trace = event.get("summary", "")
        else:
            continue
        nodes.append((node_id, title, summary[:80], trace, column, 0, "ok" if event.get("ok", True) else "error"))
        edges.append((previous, node_id))
        previous = node_id
        column += 1
    status = "error" if record.get("status") in {"error", "validation_error"} else "ok"
    nodes.append(("answer", "Ответ", record.get("status", ""), record.get("answer", ""), column, 0, status))
    edges.append((previous, "answer"))
    return _graph(nodes, edges)


def _graph(nodes: list[tuple], edges: list[tuple[str, str]]) -> dict:
    return {
        "nodes": [
            {
                "id": node_id,
                "title": title,
                "summary": summary,
                "trace": trace,
                "column": column,
                "row": row,
                "status": status,
            }
            for node_id, title, summary, trace, column, row, status in nodes
        ],
        "edges": [[source, target] for source, target in edges],
    }


def _probe_trace(choice: dict) -> str:
    lines = [choice["reason"], ""]
    for probe in choice["probes"]:
        lines.append(probe["question"])
        lines.append("окно: " + ", ".join(probe["fixed"]["paths"]))
        lines.append("разделы: " + ", ".join(probe["structure"]["paths"]))
        lines.append("")
    return "\n".join(lines).strip()


def _source_trace(record: dict) -> str:
    lines = []
    for source in record.get("sources") or []:
        lines.append(f"{source['id']} {source['path']}:{source['start_line']}-{source['end_line']}")
        lines.append(source["url"])
    return "\n".join(lines) or record.get("validation", "")
