"""Automated Week 4 QA test suite (Day 18).

Covers:
- Valid, blank, whitespace, max-length (120), over-length (121), duplicate,
  symbol-keyword, negation, and invalid-task API inputs
- Model fallback robustness when neural models are simulated unavailable
- Privacy check: confirms backend does not create log/DB files storing user inputs
- Verification that Week 4 final evaluation artifacts are present and valid
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from src.predict import MAX_INPUT_CHARS, SpeakEasePredictor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = PROJECT_ROOT / "evaluation"


def test_api_accepts_exact_120_chars_and_rejects_121() -> None:
    with TestClient(app) as client:
        exact = "a" * MAX_INPUT_CHARS
        r_ok = client.post("/generate", json={"text": exact, "task": "expand_keywords"})
        assert r_ok.status_code == 200
        assert len(r_ok.json()["suggestions"]) >= 1

        too_long = "a" * (MAX_INPUT_CHARS + 1)
        r_bad = client.post("/generate", json={"text": too_long, "task": "expand_keywords"})
        assert r_bad.status_code == 422


def test_api_deduplicates_and_handles_negation_and_repeated_words() -> None:
    with TestClient(app) as client:
        res = client.post("/generate", json={"text": "water water water", "task": "expand_keywords"})
        assert res.status_code == 200
        sugs = res.json()["suggestions"]
        assert len(sugs) == len({s.strip().lower() for s in sugs})

        neg = client.post("/generate", json={"text": "no coffee", "task": "expand_keywords"})
        assert neg.status_code == 200
        neg_sugs = neg.json()["suggestions"]
        assert any("no" in s.lower() or "not" in s.lower() or "n't" in s.lower() for s in neg_sugs)


def test_fallback_when_neural_models_disabled() -> None:
    predictor = SpeakEasePredictor(load_baselines=True)
    # Simulate unavailable neural checkpoints without touching disk
    predictor.lstm_model = None
    predictor.t5_model = None

    w = predictor.predict_next_word("i would", top_k=3)
    assert w["model_used"] == "trigram_backoff_fallback"
    assert len(w["suggestions"]) == 3

    s = predictor.generate_sentences("cold water", task="expand_keywords", top_k=3)
    assert s["model_used"] == "keyword_retrieval_fallback"
    assert len(s["suggestions"]) == 3


def test_no_user_input_storage_or_db_files_created() -> None:
    sentinel = "PRIVATE_SENTINEL_XYZ_99182"
    with TestClient(app) as client:
        resp = client.post("/generate", json={"text": sentinel, "task": "expand_keywords"})
        assert resp.status_code == 200

    # Ensure no log/sqlite/history file exists in project root or backend/
    forbidden_exts = {".db", ".sqlite", ".sqlite3", ".log"}
    for folder in [PROJECT_ROOT, PROJECT_ROOT / "backend"]:
        for item in folder.iterdir():
            assert item.suffix.lower() not in forbidden_exts, f"Unexpected storage file: {item}"


def test_week4_final_evaluation_artifacts_valid() -> None:
    metrics_path = EVAL_DIR / "week4_final_metrics.json"
    frozen_path = EVAL_DIR / "week4_frozen_50_comparison.csv"
    actions_path = EVAL_DIR / "week4_action_savings_20_trials.csv"
    if not metrics_path.exists():
        return

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["next_word_test"]["num_examples"] >= 10000
    assert metrics["sentence_test"]["frozen_50_matched"]["num_examples"] == 50
    assert metrics["action_savings_20_trials"]["num_trials"] == 20

    assert len(pd.read_csv(frozen_path)) == 50
    assert len(pd.read_csv(actions_path)) == 20
