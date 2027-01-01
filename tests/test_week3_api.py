"""Automated pytest checks for Week 3 FastAPI inference API."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app


def test_health_reports_models() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["max_input_chars"] == 120
        assert "lstm_loaded" in body["models"]
        assert "t5_loaded" in body["models"]
        assert body["models"]["lstm_loaded"] is True


def test_predict_word_valid_and_blank() -> None:
    with TestClient(app) as client:
        ok = client.post("/predict-word", json={"text": "i would", "top_k": 3})
        assert ok.status_code == 200
        data = ok.json()
        assert len(data["suggestions"]) == 3
        assert data["model_used"] == "pytorch_lstm_128"
        assert data["is_fallback"] is False
        assert data["latency_ms"] >= 0

        blank = client.post("/predict-word", json={"text": "   "})
        assert blank.status_code == 200
        assert len(blank.json()["suggestions"]) == 3
        assert blank.json()["is_fallback"] is True


def test_generate_keywords_prefix_and_blank() -> None:
    with TestClient(app) as client:
        kw = client.post(
            "/generate",
            json={"text": "cold water", "task": "expand_keywords", "top_k": 3},
        )
        assert kw.status_code == 200
        body = kw.json()
        assert len(body["suggestions"]) >= 1
        assert body["model_used"] in {"t5_small_aac", "keyword_retrieval_fallback"}

        pref = client.post(
            "/generate",
            json={"text": "i want to", "task": "complete_prefix", "top_k": 3},
        )
        assert pref.status_code == 200
        assert len(pref.json()["suggestions"]) >= 1

        blank = client.post("/generate", json={"text": ""})
        assert blank.status_code == 200
        assert len(blank.json()["suggestions"]) == 3
        assert blank.json()["is_fallback"] is True


def test_validation_rejects_too_long_and_invalid_task() -> None:
    with TestClient(app) as client:
        too_long = "a" * 121
        r1 = client.post("/predict-word", json={"text": too_long})
        assert r1.status_code == 422

        r2 = client.post("/generate", json={"text": too_long})
        assert r2.status_code == 422

        r3 = client.post("/generate", json={"text": "water", "task": "translate"})
        assert r3.status_code == 422

        r4 = client.post("/predict-word", json={"text": "hello", "top_k": 9})
        assert r4.status_code == 422
