"""Запуск ассистента по документации PostgreSQL 17."""

import sys
import traceback

from rag.config import redact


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
    if command == "ingest":
        from rag.ingest import ingest

        manifest = ingest()
        print(f"Загружено {manifest['fetched']}, страниц: {len(manifest['pages'])}")
    elif command == "index":
        from rag.runs import build

        build()
    elif command == "split":
        from rag.registry import show_split

        choice = show_split()["choice"]
        print(choice["chosen"])
        print(choice["reason"])
    elif command == "basic":
        from rag.registry import show_basic

        show_basic()
    elif command == "agent":
        from rag.registry import show_agent

        show_agent()
    elif command == "compare":
        from rag.registry import show_compare

        show_compare()
        print("Отчет записан в lab2/report.md")
    elif command == "ui":
        from rag.ui import serve

        serve()
    else:
        print("Команды: ingest, index, split, basic, agent, compare, ui")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
