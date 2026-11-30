"""Сборка индексов, прогоны и сравнение режимов."""

import json
import statistics
import traceback

from rag.agent import run_agent_question
from rag.basic import run_basic_question
from rag.config import INDEX_ROOT, K, QUESTIONS_PATH, RESULTS_ROOT, get_settings, redact
from rag.index import E5Encoder, build_indexes, load_active, load_choice, load_split, write_fulltext
from rag.report import write_report

_DEMOS = (
    {
        "id": "demo-navigate",
        "needs": ("list_dir", "read_file"),
        "question": "Открой каталог indexes и прочитай файл unique-indexes.md. Сначала покажи список каталога, затем прочитай файл.",
    },
    {
        "id": "demo-grep",
        "needs": ("grep_corpus",),
        "question": "Найди буквальное вхождение EXPLAIN ANALYZE и укажи файл и строку.",
    },
    {
        "id": "demo-fulltext",
        "needs": ("search_fulltext",),
        "question": "Полнотекстовым поиском найди фрагменты, где одновременно есть слова bitmap и heap.",
    },
    {
        "id": "demo-vector",
        "needs": ("search_docs",),
        "question": "По смыслу найди, какой индекс создается, если его тип не указан.",
    },
)


def load_bank() -> dict:
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def build() -> dict:
    print("Строю векторные индексы для обоих разбиений")
    encoder = E5Encoder()
    indexes = build_indexes(encoder)
    choice = _choose_split(indexes, encoder, load_bank()["probes"])
    write_fulltext(indexes[choice["chosen"]])
    print(f"Выбрано разбиение: {choice['chosen']}")
    return choice


def run_split() -> dict:
    choice = _choose_split(
        {name: load_split(name) for name in ("fixed", "structure")},
        E5Encoder(),
        load_bank()["probes"],
    )
    return _split_payload(choice)


def run_basic() -> dict:
    return _run_mode("basic")


def run_agent() -> dict:
    return _run_mode("agent")


def run_compare() -> dict:
    basic_path = RESULTS_ROOT / "basic.json"
    agent_path = RESULTS_ROOT / "agent.json"
    basic = json.loads(basic_path.read_text(encoding="utf-8")) if basic_path.is_file() else run_basic()
    agent = json.loads(agent_path.read_text(encoding="utf-8")) if agent_path.is_file() else run_agent()
    choice = load_choice()
    report = write_report(choice, basic, agent, get_settings().model)
    payload = {
        "basic": _counts(basic["records"]),
        "agent": _counts(agent["records"]),
        "report": str(report),
    }
    _write("compare.json", payload)
    return _compare_payload(basic, agent)


def answer_question(question: str, mode: str) -> dict:
    index = load_active()
    encoder = E5Encoder()
    llm = _model()
    if mode == "agent":
        record = run_agent_question(question, index, encoder, llm)
    else:
        record = run_basic_question(question, index, encoder, llm)
    record["id"] = "ask"
    return record


def judge(record: dict, question: dict) -> str:
    status = record.get("status")
    cited = {source["path"] for source in record.get("sources") or []}
    expected = set(question.get("expected_paths") or [])
    if status in {"validation_error", "error"}:
        return "failed"
    if not question["answerable"]:
        if status in {"insufficient_context", "empty_retrieval"}:
            return "abstain"
        return "wrong"
    if status in {"insufficient_context", "empty_retrieval"}:
        return "incomplete"
    if not cited or not (expected & cited):
        return "wrong"
    if status == "answered" and expected <= cited:
        return "full"
    return "partial"


def _run_mode(mode: str) -> dict:
    questions = load_bank()["questions"]
    index = load_active()
    encoder = E5Encoder()
    llm = _model()
    records = []
    for question in questions:
        print(f"{mode}: {question['id']}")
        records.append(_safe(mode, question, index, encoder, llm))
    payload = {"mode": mode, "records": records}
    if mode == "agent":
        payload["demonstrations"] = _demonstrations(records, index, encoder, llm)
    _write(f"{mode}.json", payload)
    return payload


def _safe(mode: str, question: dict, index, encoder, llm) -> dict:
    try:
        if mode == "agent":
            record = run_agent_question(question["question"], index, encoder, llm)
        else:
            record = run_basic_question(question["question"], index, encoder, llm)
    except Exception as exc:  # noqa: BLE001
        record = {
            "question": question["question"],
            "answer": "Вызов модели не выполнился.",
            "source_ids": [],
            "sources": [],
            "status": "error",
            "validation": redact(f"{exc}\n{traceback.format_exc()}"),
            "llm_called": False,
            "context_ids": [],
            "retrieved_ids": [],
            "elapsed_seconds": 0,
            "mode": mode,
        }
    record["id"] = question["id"]
    record["type"] = question["type"]
    record["verdict"] = judge(record, question)
    return record


def _demonstrations(records: list[dict], index, encoder, llm) -> list[dict]:
    used = {name for record in records for name in record.get("tool_calls") or []}
    demos = []
    for demo in _DEMOS:
        if all(name in used for name in demo["needs"]):
            continue
        print(f"agent demo: {demo['id']}")
        try:
            record = run_agent_question(demo["question"], index, encoder, llm)
        except Exception as exc:  # noqa: BLE001
            record = {"status": "error", "validation": redact(str(exc)), "tool_calls": [], "journal": []}
        record["id"] = demo["id"]
        record["question"] = demo["question"]
        demos.append(record)
        used.update(record.get("tool_calls") or [])
    return demos


def _choose_split(indexes: dict, encoder, probes: list[dict]) -> dict:
    details = []
    scores = {"fixed": 0, "structure": 0}
    for probe in probes:
        vector = encoder.encode_query(probe["question"])
        row = {"question": probe["question"], "expected_paths": probe["expected_paths"]}
        for name in ("fixed", "structure"):
            hits = indexes[name].vector_search(vector, K)
            paths = [hit.chunk.path for hit in hits]
            hit = any(path in paths for path in probe["expected_paths"])
            scores[name] += int(hit)
            row[name] = {
                "ids": [hit.chunk.id for hit in hits],
                "paths": paths,
                "hit": hit,
            }
        details.append(row)
    chosen = "structure" if scores["structure"] >= scores["fixed"] else "fixed"
    if scores["structure"] == scores["fixed"]:
        reason = (
            f"Оба разбиения попали в ожидаемую страницу на {scores['structure']} из {len(probes)} пробных вопросов. "
            "Оставлено разбиение по разделам: фрагмент совпадает с подразделом, и ссылка ведет на его якорь."
        )
    elif chosen == "structure":
        reason = (
            f"Разбиение по разделам попало в ожидаемую страницу {scores['structure']} раз из {len(probes)}, "
            f"фиксированное окно — {scores['fixed']}. Для обоих режимов оставлены разделы."
        )
    else:
        reason = (
            f"Фиксированное окно попало в ожидаемую страницу {scores['fixed']} раз из {len(probes)}, "
            f"разбиение по разделам — {scores['structure']}. Для обоих режимов оставлены окна фиксированного размера."
        )
    choice = {
        "chosen": chosen,
        "reason": reason,
        "scores": scores,
        "probes": details,
        "k": K,
    }
    INDEX_ROOT.mkdir(parents=True, exist_ok=True)
    (INDEX_ROOT / "choice.json").write_text(
        json.dumps(choice, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return choice


def _counts(records: list[dict]) -> dict:
    verdicts = [record.get("verdict") for record in records]
    times = [record["elapsed_seconds"] for record in records if record.get("elapsed_seconds")]
    tools: dict[str, int] = {}
    llm_calls = 0
    for record in records:
        llm_calls += record.get("llm_calls") or (1 if record.get("llm_called") else 0)
        for name in record.get("tool_calls") or []:
            tools[name] = tools.get(name, 0) + 1
    return {
        "full": verdicts.count("full"),
        "partial": verdicts.count("partial"),
        "wrong": verdicts.count("wrong"),
        "incomplete": verdicts.count("incomplete"),
        "abstain": verdicts.count("abstain"),
        "failed": verdicts.count("failed"),
        "supported": sum(1 for record in records if _supported(record)),
        "median_seconds": round(statistics.median(times), 3) if times else 0,
        "llm_calls": llm_calls,
        "tools": tools,
    }


def _supported(record: dict) -> bool:
    if record.get("validation") != "ok":
        return False
    return record.get("verdict") in {"full", "abstain"}


def _model():
    from rag.llm import build_chat_model

    return build_chat_model()


def _write(name: str, payload: dict) -> None:
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    (RESULTS_ROOT / name).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _split_payload(choice: dict) -> dict:
    from rag.pipeline import split_pipeline

    return {"choice": choice, "pipeline": split_pipeline(choice), "rows": _probe_rows(choice)}


def _compare_payload(basic: dict, agent: dict) -> dict:
    from rag.pipeline import compare_pipeline

    return {
        "basic": _counts(basic["records"]),
        "agent": _counts(agent["records"]),
        "rows": _paired_rows(basic["records"], agent["records"]),
        "pipeline": compare_pipeline(_counts(basic["records"]), _counts(agent["records"])),
    }


def _probe_rows(choice: dict) -> list[dict]:
    rows = []
    for probe in choice["probes"]:
        rows.append(
            {
                "question": probe["question"],
                "fixed": "да" if probe["fixed"]["hit"] else "нет",
                "structure": "да" if probe["structure"]["hit"] else "нет",
            }
        )
    return rows


def _paired_rows(basic: list[dict], agent: list[dict]) -> list[dict]:
    agent_by_id = {record["id"]: record for record in agent}
    rows = []
    for record in basic:
        other = agent_by_id.get(record["id"], {})
        rows.append(
            {
                "id": record["id"],
                "basic": record.get("verdict"),
                "agent": other.get("verdict"),
                "basic_status": record.get("status"),
                "agent_status": other.get("status"),
            }
        )
    return rows
