"""Day 10 — Unified SpeakEase AI prediction engine with safe baseline fallbacks.

Usage (CLI):
  python src/predict.py --mode word --text "i would like"
  python src/predict.py --mode sentence --task expand_keywords --text "cold water"
  python src/predict.py --demo

Safety & quality rules:
- Enforces 120-character limit and handles blank/whitespace input safely.
- Deduplicates candidates and filters empty/degenerate outputs.
- Falls back transparently to Week 1 baselines if neural checkpoints are absent.
- Does NOT log or store raw user inputs anywhere on disk.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import (
    FIXED_QUICK_PHRASES,
    KeywordRetrievalBaseline,
    NextWordNgramBaseline,
    strip_task_prefix,
)
from src.lstm_model import PAD_ID, UNK_ID, NextWordLSTM, Vocabulary

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LSTM_DIR = PROJECT_ROOT / "models" / "lstm"
T5_DIR = PROJECT_ROOT / "models" / "t5_small_aac"

MAX_INPUT_CHARS = 120


def clean_user_input(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) > MAX_INPUT_CHARS:
        s = s[:MAX_INPUT_CHARS].strip()
    return s


def dedupe_keep_order(items: list[str], limit: int = 3) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = re.sub(r"\s+", " ", str(item)).strip()
        low = s.lower()
        if s and low not in seen:
            out.append(s)
            seen.add(low)
            if len(out) >= limit:
                break
    return out


class SpeakEasePredictor:
    """Loads LSTM + T5-Small checkpoints once, with automatic baseline fallback."""

    def __init__(self, load_baselines: bool = True) -> None:
        self.device = torch.device("cpu")
        self.lstm_model: NextWordLSTM | None = None
        self.lstm_vocab: Vocabulary | None = None
        self.lstm_max_len: int = 6

        self.t5_model = None
        self.t5_tokenizer = None

        self.ngram_baseline: NextWordNgramBaseline | None = None
        self.retrieval_baseline: KeywordRetrievalBaseline | None = None

        self._load_lstm()
        self._load_t5()
        if load_baselines:
            self._load_baselines()

    def _load_lstm(self) -> None:
        ckpt = LSTM_DIR / "best_lstm.pt"
        vocab_path = LSTM_DIR / "vocab.json"
        cfg_path = LSTM_DIR / "config.json"
        if not (ckpt.exists() and vocab_path.exists() and cfg_path.exists()):
            return
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        vocab = Vocabulary.load(vocab_path)
        model = NextWordLSTM(
            vocab_size=len(vocab),
            embedding_dim=int(cfg["embedding_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            num_layers=int(cfg["num_layers"]),
            dropout=float(cfg.get("dropout", 0.2)),
        )
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        model.eval()
        self.lstm_model = model
        self.lstm_vocab = vocab
        self.lstm_max_len = int(cfg.get("max_len", 6))

    def _load_t5(self) -> None:
        cfg_path = T5_DIR / "config.json"
        if not cfg_path.exists():
            return
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self.t5_tokenizer = AutoTokenizer.from_pretrained(str(T5_DIR))
            self.t5_model = AutoModelForSeq2SeqLM.from_pretrained(str(T5_DIR)).to(self.device)
            self.t5_model.eval()
        except Exception:
            self.t5_model = None
            self.t5_tokenizer = None

    def _load_baselines(self) -> None:
        nw_path = PROCESSED_DIR / "next_word_train.csv"
        tr_path = PROCESSED_DIR / "train_pairs.csv"
        if nw_path.exists():
            nw_df = pd.read_csv(nw_path)
            self.ngram_baseline = NextWordNgramBaseline().fit(
                nw_df["prefix"].astype(str).tolist(),
                nw_df["next_word"].astype(str).tolist(),
            )
        if tr_path.exists():
            tr_df = pd.read_csv(tr_path)
            self.retrieval_baseline = KeywordRetrievalBaseline().fit(
                tr_df["target_text"].astype(str).tolist()
            )

    def status(self) -> dict[str, bool]:
        return {
            "lstm_loaded": self.lstm_model is not None,
            "t5_loaded": self.t5_model is not None,
            "ngram_fallback_loaded": self.ngram_baseline is not None,
            "retrieval_fallback_loaded": self.retrieval_baseline is not None,
        }

    @torch.no_grad()
    def predict_next_word(self, text: str, top_k: int = 3) -> dict[str, Any]:
        t0 = time.perf_counter()
        cleaned = clean_user_input(text)
        if not cleaned:
            return {
                "suggestions": ["i", "yes", "please"][:top_k],
                "model_used": "default_empty_fallback",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if self.lstm_model is not None and self.lstm_vocab is not None:
            ids = self.lstm_vocab.encode_prefix(cleaned, max_len=self.lstm_max_len)
            x = torch.tensor([ids], dtype=torch.long)
            logits = self.lstm_model(x)
            logits[:, PAD_ID] = float("-inf")
            logits[:, UNK_ID] = float("-inf")
            top_ids = logits.topk(k=min(top_k * 2, logits.size(-1) - 2), dim=1).indices[0].tolist()
            words = dedupe_keep_order([self.lstm_vocab.decode_id(i) for i in top_ids], limit=top_k)
            return {
                "suggestions": words,
                "model_used": "pytorch_lstm_128",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if self.ngram_baseline is not None:
            words = dedupe_keep_order(self.ngram_baseline.predict(cleaned, top_k=top_k), limit=top_k)
            return {
                "suggestions": words,
                "model_used": "trigram_backoff_fallback",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        return {
            "suggestions": ["please", "help", "water"][:top_k],
            "model_used": "static_fallback",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @torch.no_grad()
    def generate_sentences(
        self,
        text: str,
        task: str = "expand_keywords",
        top_k: int = 3,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        cleaned = clean_user_input(strip_task_prefix(text))
        if not cleaned:
            return {
                "suggestions": FIXED_QUICK_PHRASES[:top_k],
                "model_used": "fixed_quick_phrases_empty_fallback",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if task not in ("expand_keywords", "complete_prefix"):
            task = "expand_keywords"
        prefix_tag = "expand keywords: " if task == "expand_keywords" else "complete sentence: "
        prompt = prefix_tag + cleaned

        if self.t5_model is not None and self.t5_tokenizer is not None:
            enc = self.t5_tokenizer(
                prompt,
                max_length=48,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            seqs = self.t5_model.generate(
                **enc,
                max_new_tokens=36,
                num_beams=4,
                num_return_sequences=min(4, max(top_k, 3)),
                no_repeat_ngram_size=2,
                early_stopping=True,
            )
            decoded = self.t5_tokenizer.batch_decode(seqs, skip_special_tokens=True)
            cands = dedupe_keep_order(decoded, limit=top_k)
            if cands:
                return {
                    "suggestions": cands,
                    "model_used": "t5_small_aac",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        if self.retrieval_baseline is not None:
            cands = dedupe_keep_order(
                self.retrieval_baseline.predict(cleaned, task=task, top_k=top_k),
                limit=top_k,
            )
            return {
                "suggestions": cands,
                "model_used": "keyword_retrieval_fallback",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        return {
            "suggestions": FIXED_QUICK_PHRASES[:top_k],
            "model_used": "fixed_quick_phrases_fallback",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def run_demo(predictor: SpeakEasePredictor) -> None:
    print("=== SPEAKEASE AI — WEEK 2 PREDICTION ENGINE DEMO ===")
    print("Model status:", json.dumps(predictor.status()))

    word_tests = ["i would", "thank you", "i do not", "can we", "please help", ""]
    sent_tests = [
        ("cold water", "expand_keywords"),
        ("no coffee", "expand_keywords"),
        ("need help now", "expand_keywords"),
        ("dog park ball", "expand_keywords"),
        ("i want to", "complete_prefix"),
        ("   ", "expand_keywords"),
    ]

    out = {"status": predictor.status(), "next_word": [], "sentence": []}

    print("\n--- Next-Word Predictions ---")
    for pref in word_tests:
        res = predictor.predict_next_word(pref, top_k=3)
        print(f"  {pref!r:16s} [{res['model_used']}, {res['latency_ms']:.2f} ms] -> {res['suggestions']}")
        out["next_word"].append({"input": pref, **res})

    print("\n--- Sentence Suggestions ---")
    for txt, task in sent_tests:
        res = predictor.generate_sentences(txt, task=task, top_k=3)
        print(f"  [{task}] {txt!r} ({res['model_used']}, {res['latency_ms']:.1f} ms)")
        for i, s in enumerate(res["suggestions"], 1):
            print(f"    {i}. {s}")
        out["sentence"].append({"input": txt, "task": task, **res})

    out_path = PROJECT_ROOT / "evaluation" / "week2_demo_outputs.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Week 2 demo outputs -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="SpeakEase AI Week 2 inference CLI")
    parser.add_argument("--mode", choices=["word", "sentence"], default="sentence")
    parser.add_argument("--task", choices=["expand_keywords", "complete_prefix"], default="expand_keywords")
    parser.add_argument("--text", type=str, default="")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    predictor = SpeakEasePredictor()
    if args.demo or not args.text:
        run_demo(predictor)
    elif args.mode == "word":
        print(json.dumps(predictor.predict_next_word(args.text), indent=2))
    else:
        print(json.dumps(predictor.generate_sentences(args.text, task=args.task), indent=2))


if __name__ == "__main__":
    main()
