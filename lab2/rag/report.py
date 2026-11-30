"""Отчет по корпусу, прогонам и сравнению режимов."""

import statistics

from rag.config import (
    AGENT_TOOL_LIMIT,
    ENCODER_NAME,
    FULLTEXT_LIMIT,
    GREP_LIMIT,
    K,
    MAX_CONTEXT_CHARS,
    READ_LIMIT,
    REPORT_PATH,
    STRUCTURE_CHARS,
)

_TYPE = {
    "direct": "прямой",
    "paraphrase": "перефразированный",
    "multi": "несколько источников",
    "unanswerable": "нет ответа в корпусе",
}

_VERDICT = {
    "full": "полный",
    "partial": "частичный",
    "wrong": "неверный",
    "incomplete": "не хватило данных",
    "abstain": "верно отказался",
    "failed": "ошибка проверки",
}


def write_report(choice: dict, basic: dict, agent: dict, model: str) -> str:
    basic_rows = basic["records"]
    agent_rows = agent["records"]
    text = _document(choice, basic_rows, agent_rows, agent.get("demonstrations") or [], model)
    REPORT_PATH.write_text(text, encoding="utf-8")
    return text


def _document(choice: dict, basic: list[dict], agent: list[dict], demos: list[dict], model: str) -> str:
    basic_counts = _counts(basic)
    agent_counts = _counts(agent)
    multi = _busiest(agent + demos)
    short = _quietest(agent)
    return f"""# Ассистент по документации PostgreSQL 17

## Цель

Ассистент отвечает на русскоязычные вопросы по индексам PostgreSQL 17 и по `EXPLAIN`, а ссылки на страницы подставляет программа. Сравниваются два режима. Базовый один раз ищет фрагменты по исходному вопросу. Агентский сам выбирает способ поиска и может сменить его, пока не наберет источники или не упрется в лимит.

## Архитектура

Корпус — 13 страниц официальной документации PostgreSQL 17: разделы 11.1–11.12 главы Indexes и страница 14.1 Using EXPLAIN. Исходный HTML лежит в `sources/html`, дерево для ассистента — в `docs/indexes` и `docs/query-plans`. Список адресов и дата загрузки записаны в `sources/manifest.json`.

Индексы строятся отдельно от ответов: `python -m rag index`. Два векторных индекса, по одному на каждое разбиение. Энкодер `{ENCODER_NAME}`, пакет `sentence-transformers`. Запрос и фрагмент получают префиксы `query:` и `passage:`. Полнотекстовый индекс BM25 строится только по выбранному разбиению и сохраняется в `indexes/fulltext.json`.

Генерация идет моделью `{model}`. Ключ и адрес провайдера читаются из окружения. В запрос передается отключение рассуждения, а разбор ответа смотрит только на текст.

Общие настройки обоих режимов: k = {K}, бюджет контекста итогового ответа {MAX_CONTEXT_CHARS} символов. Полнотекстовый поиск и grep возвращают не больше {FULLTEXT_LIMIT} и {GREP_LIMIT} совпадений. Чтение файла ограничено {READ_LIMIT} строками. Агенту доступно не больше {AGENT_TOOL_LIMIT} вызовов инструментов. Файловые операции не выходят из `docs`.

Итоговый ответ описывается схемой с текстом, списком идентификаторов фрагментов и статусом `answered`, `partial` или `insufficient_context`. Для полного и частичного ответа нужна хотя бы одна ссылка. Идентификатор принимается только если этот фрагмент был в контексте модели. Адрес страницы берется из метаданных фрагмента, а не из текста модели.

## Разбиение

Одни и те же Markdown-файлы разрезаны двумя способами. Фиксированное окно берет около 900 символов с перекрытием около 150. Разбиение по структуре режет по заголовкам и дробит раздел, если он длиннее {STRUCTURE_CHARS} символов. У каждого фрагмента есть стабильный идентификатор, тип источника, путь, диапазон строк и URL раздела.

На трех пробных вопросах при k = {K} фиксированное окно нашло ожидаемую страницу {_raz(choice['scores']['fixed'])}, разбиение по разделам — {_raz(choice['scores']['structure'])}.

{_probe_table(choice)}

{choice['reason']}

## Контрольный набор

Двенадцать вопросов составлены до прогона. Для вопросов без ответа в корпусе записано, каких сведений нет.

{_question_table()}

## Базовый режим

Цепочка одна: вопрос, векторный поиск top-{K}, упаковка контекста в бюджет, один вызов модели, проверка ссылок. Пустая выдача модель не вызывает.

{_result_table(basic)}

Итог: полных {basic_counts['full']}, частичных {basic_counts['partial']}, неверных {basic_counts['wrong']}, ответов без нужных страниц при наличии вопроса в корпусе {basic_counts['incomplete']}, верных отказов {basic_counts['abstain']}, ошибок проверки {basic_counts['failed']}. Ссылки покрывают подготовленные факты в {basic_counts['supported']} ответах. Медианное время {basic_counts['median_seconds']} с. Вызовов модели {basic_counts['llm_calls']}.

## Агентский режим

Агент получает пять инструментов: `search_docs`, `search_fulltext`, `grep_corpus`, `list_dir`, `read_file`. `search_docs` использует тот же индекс и тот же k, что и базовый режим. После каждого вызова модель решает, продолжать ли поиск. Найденные фрагменты складываются в состояние программы и объединяются по идентификатору. В итоговый ответ попадает не больше того же бюджета, что у базового режима: сначала фрагменты, которые агент открыл через grep или чтение файла, затем результаты поиска по убыванию оценки.

{_result_table(agent)}

Итог: полных {agent_counts['full']}, частичных {agent_counts['partial']}, неверных {agent_counts['wrong']}, нехватки данных на вопросах из корпуса {agent_counts['incomplete']}, верных отказов {agent_counts['abstain']}, ошибок проверки {agent_counts['failed']}. Ссылки покрывают подготовленные факты в {agent_counts['supported']} ответах. Медианное время {agent_counts['median_seconds']} с. Вызовов модели {agent_counts['llm_calls']}. Вызовы инструментов: {_tool_line(agent_counts['tools'])}.

{_demo_note(demos)}

## Сравнение

| | Базовый | Агентский |
| --- | ---: | ---: |
| Полные ответы | {basic_counts['full']} | {agent_counts['full']} |
| Частичные ответы | {basic_counts['partial']} | {agent_counts['partial']} |
| Неверные ответы | {basic_counts['wrong']} | {agent_counts['wrong']} |
| Верный отказ при нехватке данных | {basic_counts['abstain']} | {agent_counts['abstain']} |
| Ссылки покрывают подготовленные факты | {basic_counts['supported']} | {agent_counts['supported']} |
| Медианное время, с | {basic_counts['median_seconds']} | {agent_counts['median_seconds']} |
| Вызовы модели | {basic_counts['llm_calls']} | {agent_counts['llm_calls']} |

Оценка «полный» означает статус `answered`, успешную проверку ссылок и присутствие всех ожидаемых страниц среди источников. «Частичный» означает, что часть ожидаемых страниц найдена либо модель сама пометила ответ как частичный. «Неверный» — ответ со статусом полного или частичного без ожидаемых страниц, либо уверенный ответ на вопрос, которого в корпусе нет. «Ссылки покрывают подготовленные факты» совпадает с полным ответом или с верным отказом. Это сверка с заранее отмеченными страницами, а не замена чтения фрагмента.

{_pair_table(basic, agent)}

## Разбор журналов

### Переход между способами поиска

{_case(multi)}

{_navigation_note(agent + demos, multi)}

### Один способ или остановка без полного ответа

{_case(short)}

## Выводы

Базовый режим делает один поиск и один вызов модели, поэтому его время короче и маршрут одинаковый для всех вопросов. Он зависит от того, попал ли нужный раздел в top-{K} исходной формулировки. Агент может уточнить запрос, сменить поиск на точное совпадение или открыть файл по имени. За это он платит дополнительными вызовами и более длинным ответом. Общий бюджет контекста не дает агенту пересказать в итоговый ответ все, что он видел по дороге: лишние фрагменты остаются в журнале, но не в промпте финального ответа.

{_observations(basic, agent)}

Проверка идентификатора ловит ссылку, которой не было в контексте. Она не доказывает, что фраза в ответе следует из текста фрагмента. Для этого нужен отдельный просмотр источника.

## Ответы на контрольные вопросы

1. Крупный фрагмент смешивает несколько тем, и нужный абзац может не попасть в top-k. Мелкий фрагмент чаще совпадает с формулировкой, но отрывает факт от условия, без которого ответ не собрать.
2. Если в журнале нужного идентификатора нет среди результатов поиска, это ошибка поиска. Если идентификатор был в выдаче, но не вошел в контекст из-за бюджета, сведения потерялись при сборке.
3. Полнотекстовый поиск ранжирует целые фрагменты по словам индекса и возвращает их идентификаторы. Grep ищет буквальную строку в файлах и возвращает путь и номер строки. Для запроса из нескольких терминов подходит BM25, для точного `EXPLAIN ANALYZE` — grep.
4. Папку стоит открыть, когда имя файла уже следует из темы, например раздел про уникальные индексы. С векторного поиска лучше начинать, когда вопрос перефразирован и не повторяет заголовок.
5. Проверка идентификатора смотрит, передавался ли фрагмент модели. Проверка факта смотрит, содержит ли текст этого фрагмента утверждение из ответа.
6. Малый лимит шагов уменьшает число вызовов и задержку. Агент может остановиться до того, как сменит неудачный способ поиска, и вернет частичный ответ или отказ.
"""


def _counts(records: list[dict]) -> dict:
    verdicts = [record.get("verdict") for record in records]
    times = [record["elapsed_seconds"] for record in records if record.get("elapsed_seconds")]
    tools: dict[str, int] = {}
    llm_calls = 0
    for record in records:
        llm_calls += record.get("llm_calls") or (1 if record.get("llm_called") else 0)
        for name in record.get("tool_calls") or []:
            tools[name] = tools.get(name, 0) + 1
    supported = sum(1 for record in records if record.get("validation") == "ok" and record.get("verdict") in {"full", "abstain"})
    return {
        "full": verdicts.count("full"),
        "partial": verdicts.count("partial"),
        "wrong": verdicts.count("wrong"),
        "incomplete": verdicts.count("incomplete"),
        "abstain": verdicts.count("abstain"),
        "failed": verdicts.count("failed"),
        "supported": supported,
        "median_seconds": round(statistics.median(times), 3) if times else 0,
        "llm_calls": llm_calls,
        "tools": tools,
    }


def _probe_table(choice: dict) -> str:
    lines = ["| Пробный вопрос | Фиксированное окно | По разделам |", "| --- | --- | --- |"]
    for probe in choice["probes"]:
        lines.append(
            f"| {probe['question']} | {'да' if probe['fixed']['hit'] else 'нет'} | {'да' if probe['structure']['hit'] else 'нет'} |"
        )
    return "\n".join(lines)


def _question_table() -> str:
    from rag.runs import load_bank

    lines = ["| ID | Тип | Вопрос | Ожидание |", "| --- | --- | --- | --- |"]
    for question in load_bank()["questions"]:
        if question["answerable"]:
            expected = "; ".join(question["expected_facts"])
        else:
            expected = question["missing"]
        lines.append(
            f"| {question['id']} | {_TYPE[question['type']]} | {question['question']} | {expected} |"
        )
    return "\n".join(lines)


def _result_table(records: list[dict]) -> str:
    lines = [
        "| ID | Статус | Оценка | Секунды | Фрагменты в контексте | Ссылки |",
        "| --- | --- | --- | ---: | --- | --- |",
    ]
    for record in records:
        sources = ", ".join(source["id"] for source in record.get("sources") or []) or "—"
        context = ", ".join(record.get("context_ids") or []) or "—"
        lines.append(
            "| {id} | {status} | {verdict} | {elapsed} | {context} | {sources} |".format(
                id=record.get("id", ""),
                status=record.get("status", ""),
                verdict=_VERDICT.get(record.get("verdict"), record.get("verdict", "")),
                elapsed=record.get("elapsed_seconds", ""),
                context=context,
                sources=sources,
            )
        )
    return "\n".join(lines)


def _pair_table(basic: list[dict], agent: list[dict]) -> str:
    by_id = {record["id"]: record for record in agent}
    lines = ["| Вопрос | Базовый | Агентский |", "| --- | --- | --- |"]
    for record in basic:
        other = by_id.get(record["id"], {})
        lines.append(
            f"| {record['id']} | {_VERDICT.get(record.get('verdict'), '')} | {_VERDICT.get(other.get('verdict'), '')} |"
        )
    return "\n".join(lines)


def _tool_line(tools: dict[str, int]) -> str:
    if not tools:
        return "нет"
    return ", ".join(f"`{name}` — {count}" for name, count in sorted(tools.items()))


def _demo_note(demos: list[dict]) -> str:
    if not demos:
        return "На контрольном наборе встретились все четыре способа поиска, отдельные демонстрации не понадобились."
    names = ", ".join(f"`{demo['id']}`" for demo in demos)
    return f"Для способов, которых не было на контрольном наборе, добавлены демонстрации: {names}."


def _navigation_note(records: list[dict], primary: dict | None) -> str:
    route = _list_then_read(records)
    if route is None or route is primary:
        return ""
    return "Маршрут `list_dir` → `read_file` на контрольном наборе:\n\n" + _case(route)


def _list_then_read(records: list[dict]) -> dict | None:
    found = None
    best: tuple[int, int] | None = None
    for record in records:
        tools = record.get("tool_calls") or []
        if "read_file" not in tools:
            continue
        read_at = tools.index("read_file")
        earlier = [index for index, name in enumerate(tools[:read_at]) if name == "list_dir"]
        if not earlier:
            continue
        list_at = earlier[-1]
        key = (0 if tools[read_at - 1] == "list_dir" else 1, read_at - list_at)
        if best is None or key < best:
            found = record
            best = key
    return found


def _observations(basic: list[dict], agent: list[dict]) -> str:
    by_basic = {record["id"]: record for record in basic}
    by_agent = {record["id"]: record for record in agent}
    lines: list[str] = []
    expression = by_basic.get("q05")
    expression_agent = by_agent.get("q05")
    if expression and expression_agent and expression.get("verdict") == "wrong" and expression_agent.get("verdict") == "full":
        lines.append(
            "На вопросе про индекс по выражению базовый поиск вернул другие разделы, и ссылки ведут на них. "
            "Агент открыл `indexes/indexes-on-expressions.md` и ответил по этому файлу."
        )
    usage = by_agent.get("q02")
    if usage and usage.get("verdict") == "partial":
        lines.append(
            "Имени счетчика сканирований в главе про индексы нет: страница 11.12 отсылает к общей статистике и к `EXPLAIN` для одного запроса. "
            "Агент открыл эту страницу и так и написал. Базовый поиск ее не вернул."
        )
    return "\n\n".join(lines) + ("\n\n" if lines else "")


def _raz(count: int) -> str:
    value = abs(count)
    if value % 10 == 1 and value % 100 != 11:
        word = "раз"
    elif value % 10 in {2, 3, 4} and value % 100 not in {12, 13, 14}:
        word = "раза"
    else:
        word = "раз"
    return f"{count} {word}"


def _busiest(records: list[dict]) -> dict | None:
    if not records:
        return None
    return max(records, key=lambda record: (len(set(record.get("tool_calls") or [])), len(record.get("tool_calls") or [])))


def _quietest(records: list[dict]) -> dict | None:
    abstained = [record for record in records if record.get("verdict") == "abstain"]
    pool = abstained or records
    if not pool:
        return None
    return min(pool, key=lambda record: len(record.get("tool_calls") or []))


def _case(record: dict | None) -> str:
    if record is None:
        return "Журнал пуст."
    tools = ", ".join(f"`{name}`" for name in record.get("tool_calls") or []) or "инструменты не вызывались"
    answer = (record.get("answer") or "").strip()
    return (
        f"Вопрос `{record.get('id', '')}`: {record.get('question', '')}\n\n"
        f"Статус `{record.get('status', '')}`, оценка «{_VERDICT.get(record.get('verdict'), 'демонстрация')}». "
        f"Остановка: `{record.get('stop_reason', '—')}`. Вызовы: {tools}.\n\n"
        f"Ответ: {answer}\n\n"
        f"```\n{_journal(record)}\n```"
    )


def _journal(record: dict) -> str:
    events = record.get("journal") or []
    if not events:
        retrieved = ", ".join(record.get("retrieved_ids") or []) or "пусто"
        context = ", ".join(record.get("context_ids") or []) or "пусто"
        return f"Базовый режим без журнала инструментов.\nВыдача: {retrieved}\nКонтекст: {context}"
    lines: list[str] = []
    for event in events:
        if event.get("kind") == "model":
            calls = ", ".join(call["name"] for call in event.get("tool_calls") or []) or "без вызова"
            note = (event.get("note") or "").replace("\n", " ")[:240]
            lines.append(f"модель -> {calls}" + (f" | {note}" if note else ""))
        elif event.get("kind") == "tool":
            args = event.get("arguments") or {}
            reason = args.get("reason") or ""
            summary = " ".join((event.get("summary") or "").split())[:280]
            lines.append(
                f"{event.get('tool')} { _brief_args(args) } -> {summary}"
                + (f" | причина: {reason}" if reason else "")
            )
        elif event.get("kind") == "stop":
            lines.append(f"остановка: {event.get('reason')}")
    return "\n".join(lines)


def _brief_args(args: dict) -> str:
    parts = []
    for key in ("query", "pattern", "path", "directory"):
        value = args.get(key)
        if value:
            parts.append(f"{key}={value!r}")
    return " ".join(parts)
