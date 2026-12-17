"""Запуск подготовки данных, прогонов и страницы координатора."""

import json
import sys
import traceback
from datetime import date

from energy.config import QUERIES_PATH, redact


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "ui"
    try:
        _dispatch(command)
    except SystemExit:
        raise
    except Exception:
        print(redact(traceback.format_exc()), file=sys.stderr)
        raise SystemExit(1) from None


def _dispatch(command: str) -> None:
    if command == "prepare":
        from energy.prepare import prepare

        manifest = prepare(date.today().isoformat())
        print(f"Строк: {manifest['rows']}, загружено {manifest['fetched']}")
    elif command == "all":
        for item in _queries():
            _run(item)
    elif command == "ui":
        from energy.ui import serve

        serve()
    else:
        matched = [item for item in _queries() if item["id"] == command]
        if not matched:
            print("Команды: prepare, full, compare, outage, all, ui")
            raise SystemExit(2)
        _run(matched[0])


def _run(item: dict) -> None:
    from energy.agents import run_request

    print(item["id"])
    result = run_request(item["query"], web_unavailable=bool(item.get("web_unavailable")), run_id=item["id"])
    print(result["report"])


def _queries() -> list[dict]:
    return json.loads(QUERIES_PATH.read_text(encoding="utf-8"))["queries"]


if __name__ == "__main__":
    main()
