"""Automated pytest checks for Week 1 deliverables."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from src.baselines import KeywordRetrievalBaseline, NextWordNgramBaseline, rouge_l_f1
from src.build_splits import extract_keywords

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
EVAL = PROJECT_ROOT / "evaluation"


def test_health_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_zero_leakage_across_sentence_splits() -> None:
    tr = pd.read_csv(PROCESSED / "train_pairs.csv")
    va = pd.read_csv(PROCESSED / "val_pairs.csv")
    te = pd.read_csv(PROCESSED / "test_pairs.csv")

    assert len(tr) + len(va) + len(te) >= 9900

    for a, b in [(tr, va), (tr, te), (va, te)]:
        assert set(a["group_id"]).isdisjoint(set(b["group_id"]))
        assert set(a["norm_target"]).isdisjoint(set(b["norm_target"]))


def test_zero_leakage_next_word_and_cross_task() -> None:
    nw_tr = pd.read_csv(PROCESSED / "next_word_train.csv")
    nw_va = pd.read_csv(PROCESSED / "next_word_val.csv")
    nw_te = pd.read_csv(PROCESSED / "next_word_test.csv")
    va = pd.read_csv(PROCESSED / "val_pairs.csv")
    te = pd.read_csv(PROCESSED / "test_pairs.csv")

    assert set(nw_tr["group_id"]).isdisjoint(set(nw_va["group_id"]))
    assert set(nw_tr["group_id"]).isdisjoint(set(nw_te["group_id"]))
    assert set(nw_va["group_id"]).isdisjoint(set(nw_te["group_id"]))

    vt_aac_groups = set(
        pd.concat([va, te]).query("source == 'aac_conversations'")["group_id"]
    )
    assert set(nw_tr["group_id"]).isdisjoint(vt_aac_groups)


def test_keyword_extraction_retains_negation_and_numbers() -> None:
    kw = extract_keywords("I do not want 2 cups of coffee please.")
    assert "not" in kw.split()
    assert "2" in kw.split()


def test_ngram_baseline_predicts_top3() -> None:
    model = NextWordNgramBaseline().fit(
        ["i want", "i want", "want to", "i need"],
        ["to", "some", "go", "water"],
    )
    preds = model.predict("i want", top_k=3)
    assert len(preds) == 3
    assert preds[0] in {"to", "some"}


def test_retrieval_baseline_and_blank_fallback() -> None:
    retriever = KeywordRetrievalBaseline().fit(
        [
            "Please bring me cold water.",
            "I do not want coffee.",
            "I need help right now.",
        ]
    )
    blank = retriever.predict("   ", top_k=3)
    assert len(blank) == 3
    res = retriever.predict("cold water", top_k=3)
    assert "cold water" in res[0].lower()
    assert rouge_l_f1("cold water please", "cold water please") == 1.0


def test_frozen_test_prompts_exist_and_count_is_50() -> None:
    data = json.loads((EVAL / "frozen_test_prompts.json").read_text(encoding="utf-8"))
    assert len(data) == 50
    test_groups = set(pd.read_csv(PROCESSED / "test_pairs.csv")["group_id"])
    assert all(item["group_id"] in test_groups for item in data)
