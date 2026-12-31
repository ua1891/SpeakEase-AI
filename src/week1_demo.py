"""Week 1 Milestone Demo — Baseline next-word and sentence suggestions.

Demonstrates 6 sample user inputs (without peeking at the frozen test set)
using both Week 1 baselines trained strictly on the training split:
- Trigram-backoff N-gram next-word predictor
- IDF-weighted keyword-overlap retrieval sentence predictor
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import KeywordRetrievalBaseline, NextWordNgramBaseline

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EVAL_DIR = PROJECT_ROOT / "evaluation"

DEMO_WORD_PREFIXES = [
    "i would",
    "thank you",
    "i do not",
    "can we",
    "please help",
]

DEMO_SENTENCE_QUERIES = [
    ("cold water", "expand_keywords"),
    ("no coffee", "expand_keywords"),
    ("need help", "expand_keywords"),
    ("dog park ball", "expand_keywords"),
    ("i want to", "complete_prefix"),
]


def main() -> None:
    nw_train = pd.read_csv(PROCESSED_DIR / "next_word_train.csv")
    train_pairs = pd.read_csv(PROCESSED_DIR / "train_pairs.csv")

    ngram = NextWordNgramBaseline().fit(
        nw_train["prefix"].astype(str).tolist(),
        nw_train["next_word"].astype(str).tolist(),
    )
    retriever = KeywordRetrievalBaseline().fit(train_pairs["target_text"].astype(str).tolist())

    demo_out = {"next_word_demos": [], "sentence_demos": []}

    print("=== WEEK 1 DEMO: NEXT-WORD PREDICTION (TRIGRAM BACKOFF) ===")
    for pref in DEMO_WORD_PREFIXES:
        preds = ngram.predict(pref, top_k=3)
        print(f"  Input: {pref!r:18s} -> Top-3 next words: {preds}")
        demo_out["next_word_demos"].append({"input": pref, "top3": preds})

    print("\n=== WEEK 1 DEMO: SENTENCE SUGGESTIONS (KEYWORD RETRIEVAL) ===")
    for q, task in DEMO_SENTENCE_QUERIES:
        preds = retriever.predict(q, task=task, top_k=3)
        print(f"  [{task}] Input: {q!r}")
        for idx, s in enumerate(preds, start=1):
            print(f"    {idx}. {s}")
        demo_out["sentence_demos"].append({"input": q, "task": task, "top3": preds})

    out_path = EVAL_DIR / "week1_demo_outputs.json"
    out_path.write_text(json.dumps(demo_out, indent=2), encoding="utf-8")
    print(f"\nSaved demo outputs to: {out_path}")


if __name__ == "__main__":
    main()
