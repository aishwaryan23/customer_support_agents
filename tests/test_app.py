"""Tests for the workflow and the app. They need no API key and no internet."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from langchain_core.language_models import FakeListChatModel
from streamlit.testing.v1 import AppTest

from agent import CATEGORIES, SENTIMENTS, pick_label, run_support_agent
from models import groq_model

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.mark.parametrize("text, labels, expected", [
    ("Negative.", SENTIMENTS, "Negative"),
    ("**billing**", CATEGORIES, "Billing"),
    ('The query can be categorized as: Technical.', CATEGORIES, "Technical"),
    ("I am not sure", CATEGORIES, "General"),
])
def test_label_is_found_in_wordy_replies(text, labels, expected):
    assert pick_label(text, labels, "General") == expected


@pytest.mark.parametrize("category, sentiment, path", [
    ("Technical", "Neutral", "handle_technical"),
    ("Billing", "Positive", "handle_billing"),
    ("General", "Neutral", "handle_general"),
    ("Technical", "Negative.", "escalate"),
])
def test_each_route(category, sentiment, path):
    llm = FakeListChatModel(responses=[category, sentiment, "An answer"])
    result = run_support_agent("Message with {braces}", llm)
    assert result["path"] == path
    assert (result["response"] == "An answer") == (path != "escalate")


@pytest.fixture
def groq_server(monkeypatch):
    """A local stand-in for the Groq API that records requests."""
    state = {"requests": [], "status": 200}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append(body)
            answer = ["Billing", "Neutral", "Here is your answer"][(len(state["requests"]) - 1) % 3]
            reply = {"id": "1", "object": "chat.completion", "created": 0, "model": body["model"],
                     "choices": [{"index": 0, "finish_reason": "stop",
                                  "message": {"role": "assistant", "content": answer}}],
                     "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
            if state["status"] != 200:
                reply = {"error": {"message": "Invalid API Key"}}
            data = json.dumps(reply).encode()
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("GROQ_API_BASE", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield state
    server.shutdown()


def test_groq_requests(groq_server):
    result = run_support_agent("Where is my invoice?", groq_model("key", "openai/gpt-oss-120b"))
    assert result["path"] == "handle_billing"
    assert result["response"] == "Here is your answer"
    assert len(groq_server["requests"]) == 3
    assert groq_server["requests"][0]["model"] == "openai/gpt-oss-120b"


def start_app(monkeypatch, key=""):
    monkeypatch.setenv("GROQ_API_KEY", key)
    return AppTest.from_file(APP, default_timeout=30).run()


def send(app, text):
    app.text_area(key="query").set_value(text)
    next(b for b in app.button if b.label == "Process message").click()
    return app.run()


def test_wrong_key_shows_clear_message(groq_server, monkeypatch):
    groq_server["status"] = 401
    app = send(start_app(monkeypatch, "wrong"), "Hello")
    assert not app.exception
    assert "did not accept" in app.error[0].value


def test_escalation_until_human_reply(monkeypatch):
    app = send(start_app(monkeypatch), "I was charged twice, this is unacceptable!")
    assert not app.exception
    assert [m.value for m in app.metric] == ["Billing", "Negative", "Human agent"]
    app.text_area(key="reply_1").set_value("We refunded you.")
    next(b for b in app.button if b.label == "Save reply and close").click()
    app.run()
    assert not app.exception
    assert app.session_state["tickets"][0]["human_reply"] == "We refunded you."
    assert any("**0** waiting" in m.value for m in app.markdown)


def test_empty_message(monkeypatch):
    app = send(start_app(monkeypatch), "  ")
    assert app.warning[-1].value == "Please enter a message first."
