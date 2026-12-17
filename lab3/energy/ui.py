"""Страница координатора. Пользователь задает запрос и не выбирает исполнителя."""

import json
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from energy.config import LAB_ROOT, QUERIES_PATH, REPORT_PATH, RESULTS_ROOT, redact
from energy.dataset import resolve_data

HOST = "127.0.0.1"
PORT = 8767
PAGE = Path(__file__).resolve().parent / "static" / "index.html"

_runs: dict[str, dict] = {}
_lock = threading.Lock()
_busy = False


def serve(host: str = HOST, port: int = PORT) -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Интерфейс: http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._bytes(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/api/menu":
            self._json(200, _menu())
            return
        if path == "/api/report":
            if not REPORT_PATH.is_file():
                self._json(404, {"error": "Отчет появится после прогонов"})
                return
            self._json(200, {"markdown": redact(REPORT_PATH.read_text(encoding="utf-8"))})
            return
        if path.startswith("/api/saved/"):
            name = path.removeprefix("/api/saved/")
            payload = saved_payload(name)
            if payload is None:
                self._json(404, {"error": "Сохраненного отчета нет"})
                return
            self._json(200, payload)
            return
        if path.startswith("/api/runs/"):
            run_id = path.removeprefix("/api/runs/")
            with _lock:
                stored = _runs.get(run_id)
                run = dict(stored) if stored is not None else None
            if run is None:
                self._json(404, {"error": "Прогон не найден"})
                return
            self._json(200, run)
            return
        self._json(404, {"error": "Не найдено"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] != "/api/ask":
            self._json(404, {"error": "Не найдено"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._json(400, {"error": "Нужен JSON"})
            return
        query = str(payload.get("query") or "").strip()
        if not query:
            self._json(400, {"error": "Нужен запрос"})
            return
        if len(query) > 2000:
            self._json(400, {"error": "Слишком длинный запрос"})
            return
        try:
            csv_path = store_csv(str(payload.get("csv") or ""))
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
            return
        self._start(query, csv_path)

    def _start(self, query: str, csv_path: Path | None) -> None:
        global _busy
        with _lock:
            if _busy:
                self._json(409, {"error": "Уже идет другой прогон"})
                return
            _busy = True
            run_id = uuid.uuid4().hex[:12]
            _runs[run_id] = {"id": run_id, "status": "running", "error": ""}
        threading.Thread(target=_execute, args=(run_id, query, csv_path), daemon=True).start()
        self._json(202, {"id": run_id})

    def log_message(self, format: str, *args) -> None:
        return

    def _json(self, status: int, payload: object) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self._bytes(status, body, "application/json; charset=utf-8")

    def _bytes(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def store_csv(text: str) -> Path | None:
    cleaned = text.strip()
    if not cleaned:
        return None
    if len(cleaned.encode("utf-8")) > 2_000_000:
        raise ValueError("CSV больше 2 МБ")
    header = cleaned.splitlines()[0].lower()
    if "year" not in {part.strip() for part in header.split(",")}:
        raise ValueError("В первой строке нужен столбец year")
    folder = LAB_ROOT / "data" / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex[:12]}.csv"
    path.write_text(cleaned + "\n", encoding="utf-8")
    return resolve_data(path)


def _execute(run_id: str, query: str, csv_path: Path | None = None) -> None:
    global _busy
    status = "done"
    html = ""
    error = ""
    try:
        from energy.agents import run_request

        result = run_request(query, run_id=f"ui-{run_id}", csv_path=csv_path)
        html = result["html"]
        journal = result.get("journal") or []
        query = result.get("query") or query
        web_unavailable = bool(result.get("web_unavailable"))
    except Exception:
        status = "error"
        error = redact(traceback.format_exc())
        journal = []
        web_unavailable = False
    with _lock:
        _runs[run_id]["status"] = status
        _runs[run_id]["html"] = html
        _runs[run_id]["query"] = query
        _runs[run_id]["events"] = journal
        _runs[run_id]["web_unavailable"] = web_unavailable
        _runs[run_id]["error"] = error
        _busy = False


def _menu() -> list[dict]:
    titles = _titles()
    items = [{"id": "ask", "title": "Запрос", "kind": "ask"}]
    if RESULTS_ROOT.is_dir():
        for directory in sorted(RESULTS_ROOT.iterdir()):
            if saved_payload(directory.name) is not None:
                items.append({"id": directory.name, "title": titles.get(directory.name, directory.name), "kind": "saved"})
    if REPORT_PATH.is_file():
        items.append({"id": "report", "title": "Отчет", "kind": "document"})
    return items


def _titles() -> dict[str, str]:
    if not QUERIES_PATH.is_file():
        return {}
    payload = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    return {item["id"]: item.get("title") or item["id"] for item in payload.get("queries", [])}


def saved_payload(name: str) -> dict | None:
    html_path = _saved_html(name)
    if html_path is None:
        return None
    payload = {"html": html_path.read_text(encoding="utf-8"), "query": "", "events": [], "web_unavailable": False}
    journal_path = html_path.parent / "journal.json"
    if journal_path.is_file():
        stored = json.loads(journal_path.read_text(encoding="utf-8"))
        payload["query"] = stored.get("query") or ""
        payload["events"] = stored.get("events") or []
        payload["web_unavailable"] = bool(stored.get("web_unavailable"))
    return payload


def _saved_html(name: str) -> Path | None:
    if not name or "/" in name or name.startswith("."):
        return None
    path = (RESULTS_ROOT / name / "report.html").resolve()
    root = RESULTS_ROOT.resolve()
    if path != root and root not in path.parents:
        return None
    return path if path.is_file() else None
