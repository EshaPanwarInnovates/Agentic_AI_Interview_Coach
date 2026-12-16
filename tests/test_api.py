"""API tests: the routes respond correctly without calling Gemini."""
from fastapi.testclient import TestClient

from backend.main import app, normalize_text

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_prepare_rejects_non_pdf_files():
    files = {
        "resume": ("resume.txt", b"hello", "text/plain"),
        "jd": ("jd.txt", b"hello", "text/plain"),
    }
    r = client.post("/prepare", files=files)
    assert r.status_code == 400
    assert "PDF" in r.json()["detail"]


def test_start_interview_unknown_session():
    r = client.post("/interview/start", params={"session_id": "does-not-exist"})
    assert r.status_code == 404


def test_turn_unknown_session():
    r = client.post("/interview/turn", json={"session_id": "does-not-exist", "answer": "hi"})
    assert r.status_code == 404


def test_reset_unknown_session_is_safe():
    r = client.post("/reset/does-not-exist")
    assert r.status_code == 200


def test_normalize_text_handles_llm_formats():
    assert normalize_text(None) == ""
    assert normalize_text("  hi  ") == "hi"
    assert normalize_text([{"text": "Tell me"}, {"text": "about yourself"}]) == "Tell me about yourself"
    assert normalize_text({"content": "next question"}) == "next question"
