"""채팅 화면이 API와 주고받는 형식. 모델 없이 실행됩니다.

화면 테스트만 Streamlit AppTest를 쓰고, 없으면 건너뜁니다.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pytest

import app
from app import SUGGESTIONS, ask, history_payload, iter_sse

APP_FILE = str(Path(__file__).resolve().parents[1] / "app.py")
PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000a49444154789c63000100000500010d0a2db40000000049454e44ae426082"
)


class Handler(BaseHTTPRequestHandler):
    received = []
    status = 200

    def log_message(self, format, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        Handler.received.append(json.loads(self.rfile.read(length) or b"{}"))
        if Handler.status == 503:
            body = '{"detail":"다른 질문을 처리하고 있습니다."}'.encode()
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = (
            'data: {"type":"sources","sources":[{"source":"a.pdf","page":2,"excerpt":"InnoDB"}]}\n\n'
            'data: {"type":"delta","text":"REPEATABLE "}\n\n'
            'data: {"type":"delta","text":"READ입니다."}\n\n'
            'data: {"type":"done","answer":"REPEATABLE READ입니다."}\n\n'
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def client(monkeypatch):
    Handler.received = []
    Handler.status = 200
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(app, "API_BASE", f"http://127.0.0.1:{server.server_address[1]}")
    yield server
    server.shutdown()


def test_history_payload_keeps_the_latest_turns():
    messages = [{"role": "user", "content": f"  {i}  "} for i in range(20)]
    messages.append({"role": "system", "content": "무시"})
    assert history_payload(messages) == [
        {"role": "user", "content": str(i)} for i in range(12, 20)
    ]


def test_iter_sse_joins_split_chunks():
    class Response:
        def iter_content(self, chunk_size=None, decode_unicode=False):
            yield 'data: {"type":"delta","text":"안"}\n'
            yield "\n"
            yield 'data: {"type":"done","answer":"안녕"}\n\n'

    assert list(iter_sse(Response())) == [
        {"type": "delta", "text": "안"},
        {"type": "done", "answer": "안녕"},
    ]


def test_ask_streams_text_sources_and_history(client):
    history = [{"role": "user", "content": "격리 수준이 뭐야?"}]
    updates = list(ask("그럼 기본값은?", history))
    assert [item[0] for item in updates] == [
        "REPEATABLE ",
        "REPEATABLE READ입니다.",
        "REPEATABLE READ입니다.",
    ]
    assert updates[-1][1] == [{"source": "a.pdf", "page": 2, "excerpt": "InnoDB"}]
    assert updates[-1][2] is None
    assert Handler.received == [{
        "query": "그럼 기본값은?",
        "history": history,
    }]


def test_ask_reports_a_busy_server(client):
    Handler.status = 503
    text, sources, error = list(ask("질문", []))[-1]
    assert text == "" and sources == []
    assert "다른 질문" in error


def test_ask_reports_a_missing_server(monkeypatch):
    monkeypatch.setattr(app, "API_BASE", "http://127.0.0.1:9")
    text, sources, error = list(ask("질문", []))[-1]
    assert text == "" and sources == []
    assert "연결" in error


class UiHandler(BaseHTTPRequestHandler):
    received = []
    fail = False

    def log_message(self, format, *args):
        return

    def _send(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/health":
            body = '{"chunks":12,"llm_model":"test-model"}'.encode()
            self._send(body, "application/json")
        elif path == "/documents":
            body = '{"documents":[{"source":"a.pdf","pages":9}]}'.encode()
            self._send(body, "application/json")
        elif path == "/page":
            self._send(PNG, "image/png")
        else:
            self._send(b"missing", "text/plain", 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        UiHandler.received.append(json.loads(self.rfile.read(length) or b"{}"))
        if UiHandler.fail:
            body = 'data: {"type":"error","detail":"답변 생성에 실패했습니다."}\n\n'
        else:
            body = (
                'data: {"type":"sources","sources":[{"source":"a.pdf","page":2,'
                '"excerpt":"REPEATABLE READ"}]}\n\n'
                'data: {"type":"delta","text":"REPEATABLE READ"}\n\n'
                'data: {"type":"done","answer":"REPEATABLE READ입니다."}\n\n'
            )
        self._send(body.encode(), "text/event-stream; charset=utf-8")


@pytest.fixture
def ui_api(monkeypatch):
    pytest.importorskip("streamlit.testing.v1")
    UiHandler.received = []
    UiHandler.fail = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), UiHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setenv("API_URL", base + "/ask")
    yield server
    server.shutdown()


def _ui(timeout=20):
    from streamlit.testing.v1 import AppTest

    app_test = AppTest.from_file(APP_FILE, default_timeout=timeout).run()
    assert not app_test.exception, app_test.exception
    return app_test


def test_ui_answers_and_previews_the_pdf_page(ui_api):
    app_test = _ui()
    assert app_test.title[0].value == "MySQL 8.0 문서 챗봇"
    assert app_test.chat_input[0].placeholder == "MySQL 8.0에 대해 물어보세요"
    assert any("12" in caption.value for caption in app_test.caption)
    assert any("a.pdf" in caption.value for caption in app_test.caption)
    assert [pill.value for pill in app_test.pills] == [None]

    app_test.chat_input[0].set_value("격리 수준은?").run()
    assert not app_test.exception, app_test.exception
    text = "\n".join(node.value for node in app_test.markdown)
    assert "격리 수준은?" in text
    assert "REPEATABLE READ입니다." in text
    assert any(node.value == "REPEATABLE READ" for node in app_test.text)
    assert app_test.status[0].label == "문서에서 찾음"
    assert app_test.status[0].state == "complete"
    assert UiHandler.received[-1] == {"query": "격리 수준은?", "history": []}
    assert len(app_test.session_state["messages"]) == 2

    page = next(button for button in app_test.button if button.label == "페이지 보기")
    page.click().run()
    assert not app_test.exception, app_test.exception
    assert app_test.image[0].proto.imgs[0].alt == "a.pdf 2쪽 원문"


def test_ui_suggestion_sends_the_full_question_and_follow_up_keeps_history(ui_api):
    app_test = _ui()
    app_test.pills[0].set_value("ERROR 1213").run()
    assert not app_test.exception, app_test.exception
    assert UiHandler.received[-1]["query"] == SUGGESTIONS["ERROR 1213"]
    assert UiHandler.received[-1]["history"] == []

    app_test.chat_input[0].set_value("그럼 잠금은?").run()
    assert not app_test.exception, app_test.exception
    history = UiHandler.received[-1]["history"]
    assert UiHandler.received[-1]["query"] == "그럼 잠금은?"
    assert [turn["content"] for turn in history] == [
        SUGGESTIONS["ERROR 1213"],
        "REPEATABLE READ입니다.",
    ]
    assert all(turn["content"] != "그럼 잠금은?" for turn in history)


def test_ui_failed_answer_is_not_saved_and_clear_restores_suggestions(ui_api):
    UiHandler.fail = True
    app_test = _ui()
    app_test.chat_input[0].set_value("실패하는 질문").run()
    assert any("실패" in error.value for error in app_test.error)
    assert [message["role"] for message in app_test.session_state["messages"]] == ["user"]

    UiHandler.fail = False
    app_test.chat_input[0].set_value("다시").run()
    assert not app_test.exception, app_test.exception
    assert len(app_test.session_state["messages"]) == 3

    app_test.sidebar.button[0].click().run()
    assert not app_test.exception, app_test.exception
    assert app_test.session_state["messages"] == []
    assert app_test.pills
    assert not app_test.chat_message


def test_ui_offline_api_shows_an_error(monkeypatch):
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("API_URL", "http://127.0.0.1:9/ask")
    app_test = AppTest.from_file(APP_FILE, default_timeout=20).run()
    assert not app_test.exception, app_test.exception
    assert any("연결" in error.value for error in app_test.error)

    app_test.chat_input[0].set_value("질문").run()
    assert any("연결" in error.value for error in app_test.error)
    assert [message["role"] for message in app_test.session_state["messages"]] == ["user"]
