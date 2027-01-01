"""Automated pytest checks for Week 2 deliverables."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.lstm_model import PAD_ID, NextWordLSTM, Vocabulary
from src.predict import MAX_INPUT_CHARS, SpeakEasePredictor, clean_user_input, dedupe_keep_order

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LSTM_DIR = PROJECT_ROOT / "models" / "lstm"
T5_DIR = PROJECT_ROOT / "models" / "t5_small_aac"
EVAL_DIR = PROJECT_ROOT / "evaluation"


def test_lstm_forward_shape_and_left_padding() -> None:
    vocab = Vocabulary.build_from_train(
        ["i want", "i need", "want water", "need help"],
        ["to", "help", "please", "now"],
        min_freq=1,
    )
    ids = vocab.encode_prefix("want", max_len=6)
    assert len(ids) == 6
    assert ids[0] == PAD_ID
    assert ids[-1] != PAD_ID

    model = NextWordLSTM(vocab_size=len(vocab), embedding_dim=32, hidden_dim=32)
    x = torch.tensor([ids, ids], dtype=torch.long)
    logits = model(x)
    assert logits.shape == (2, len(vocab))


def test_input_cleaning_and_dedupe() -> None:
    long_text = "word " * 40
    cleaned = clean_user_input(long_text)
    assert len(cleaned) <= MAX_INPUT_CHARS
    assert dedupe_keep_order(["Hello", "hello", "World", "world", "Yes"], limit=3) == [
        "Hello",
        "World",
        "Yes",
    ]


def test_saved_lstm_artifacts_and_prediction() -> None:
    assert (LSTM_DIR / "best_lstm.pt").exists()
    assert (LSTM_DIR / "vocab.json").exists()
    assert (LSTM_DIR / "config.json").exists()

    predictor = SpeakEasePredictor(load_baselines=False)
    assert predictor.status()["lstm_loaded"] is True
    res = predictor.predict_next_word("i would", top_k=3)
    assert len(res["suggestions"]) == 3
    assert res["model_used"] == "pytorch_lstm_128"


def test_blank_input_handling_never_crashes() -> None:
    predictor = SpeakEasePredictor(load_baselines=False)
    w = predictor.predict_next_word("   ", top_k=3)
    s = predictor.generate_sentences("   ", top_k=3)
    assert len(w["suggestions"]) == 3
    assert len(s["suggestions"]) == 3


def test_week2_eval_reports_exist_when_t5_saved() -> None:
    assert (EVAL_DIR / "day7_lstm_vs_ngram.json").exists()
    if (T5_DIR / "config.json").exists():
        assert (EVAL_DIR / "day9_t5_training_summary.json").exists()
        summary = json.loads((EVAL_DIR / "day9_t5_training_summary.json").read_text(encoding="utf-8"))
        assert len(summary["reviewed_10_predictions"]) >= 5
