"""Локальный интерфейс: вопрос, прогоны и отчет."""

import contextlib
import io
import json
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rag.config import REPORT_PATH, redact
from rag.registry import BY_ID, FLOWS, saved_view, show_ask

HOST = "127.0.0.1"
PORT = 8766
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
        if path == "/api/flows":
            public = [
                {
                    "id": "ask",
                    "title": "Вопрос",
                    "summary": "Один вопрос в базовом или агентском режиме. На графе видно поиск и проверку ссылок.",
                    "kind": "ask",
                }
            ]
            public.extend(
                {"id": item["id"], "title": item["title"], "summary": item["summary"], "kind": "run"}
                for item in FLOWS
            )
            public.append(
                {
                    "id": "report",
                    "title": "Отчет",
                    "summary": "Корпус, сравнение режимов, два разбора журнала и ответы на контрольные вопросы.",
                    "kind": "document",
                }
            )
            self._json(200, public)
            return
        if path == "/api/report":
            if not REPORT_PATH.is_file():
                self._json(404, {"error": "Отчет появится после сравнения режимов"})
                return
            self._json(200, {"markdown": redact(REPORT_PATH.read_text(encoding="utf-8"))})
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
        if path.startswith("/api/results/"):
            flow_id = path.removeprefix("/api/results/")
            saved = saved_view(flow_id)
            if saved is None:
                self._json(404, {"error": "Сохраненного прогона нет"})
                return
            self._json(200, {"flow": flow_id, "status": "saved", "output": "", "report": saved, "pipeline": saved.get("pipeline")})
            return
        self._json(404, {"error": "Не найдено"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._json(400, {"error": "Нужен JSON"})
            return
        if path == "/api/ask":
            query = str(payload.get("query") or "").strip()
            mode = str(payload.get("mode") or "basic")
            if not query:
                self._json(400, {"error": "Нужен вопрос"})
                return
            if len(query) > 1000:
                self._json(400, {"error": "Слишком длинный вопрос"})
                return
            if mode not in {"basic", "agent"}:
                self._json(400, {"error": "Неизвестный режим"})
                return
            self._start("ask", lambda: show_ask(query, mode))
            return
        if path != "/api/runs":
            self._json(404, {"error": "Не найдено"})
            return
        flow_id = payload.get("flow")
        if flow_id not in BY_ID:
            self._json(400, {"error": "Неизвестный сценарий"})
            return
        self._start(flow_id, BY_ID[flow_id]["run"])

    def _start(self, flow_id: str, worker) -> None:
        global _busy
        with _lock:
            if _busy:
                self._json(409, {"error": "Уже идет другой прогон"})
                return
            _busy = True
            run_id = uuid.uuid4().hex[:12]
            _runs[run_id] = {"id": run_id, "flow": flow_id, "status": "running", "output": "", "pipeline": None, "report": None}
        threading.Thread(target=_execute, args=(run_id, flow_id, worker), daemon=True).start()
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


class _LiveLog(io.TextIOBase):
    def __init__(self, run_id: str) -> None:
        self._run_id = run_id

    def write(self, text: str) -> int:
        if text:
            with _lock:
                _runs[self._run_id]["output"] = redact(_runs[self._run_id]["output"] + text)
        return len(text)

    def flush(self) -> None:
        return


def _execute(run_id: str, flow_id: str, worker) -> None:
    global _busy
    log = _LiveLog(run_id)
    status = "done"
    result = None
    try:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            result = worker()
    except Exception:
        status = "error"
        log.write(redact(traceback.format_exc()))
    report = None
    pipeline = None
    if status == "done" and isinstance(result, dict):
        clean = json.loads(redact(json.dumps(result, ensure_ascii=False)))
        pipeline = clean.get("pipeline")
        report = clean
    with _lock:
        _runs[run_id]["status"] = status
        _runs[run_id]["report"] = report
        _runs[run_id]["pipeline"] = pipeline
        _busy = False
