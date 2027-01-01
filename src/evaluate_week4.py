"""Week 4 (Days 16–17) — Final held-out test evaluation & 20-trial action savings.

Runs strictly ONCE on frozen configurations (NO tuning on test split):
1. Next-word held-out test (`next_word_test.csv`, 10,348 exact examples):
   - Trigram backoff N-gram baseline
   - PyTorch LSTM-128 (`models/lstm/best_lstm.pt`)
2. Sentence-generation held-out test:
   - Retrieval baseline on ALL 1,500 test pairs AND on the 50 frozen prompts
   - Fine-tuned T5-Small (`models/t5_small_aac/`) on the 50 frozen prompts
     (matched inputs across both methods!)
3. Action-saving evaluation on the 20 scripted communication trials from
   `SpeakEase_AI_4_Week_Training_Plan.xlsx` Sheet 6 ("Evaluation"):
   - Deterministic, reproducible physical action counting (manual vs. AI-assisted
     both WITHOUT editing and WITH exact edit-to-target Levenshtein cost).
   - Clearly labeled as scripted student evaluation (NOT clinical validation).

Outputs saved to `evaluation/`:
- week4_final_metrics.json
- week4_frozen_50_comparison.csv
- week4_action_savings_20_trials.csv
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import (
    NEGATION_WORDS,
    KeywordRetrievalBaseline,
    NextWordNgramBaseline,
    keyword_recall,
    percentile,
    rouge_l_f1,
    tokenize,
)
from src.lstm_model import PAD_ID, UNK_ID
from src.predict import SpeakEasePredictor

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EVAL_DIR = PROJECT_ROOT / "evaluation"

# Exact 20 scripted communication trials from the Excel Evaluation sheet
SCRIPTED_20_TRIALS = [
    (1, "Please bring me a glass of cold water.", "cold water"),
    (2, "I would like to eat an apple.", "want apple"),
    (3, "Please open the window.", "open window"),
    (4, "I do not want any coffee.", "no coffee"),
    (5, "Please call my mother.", "call mother"),
    (6, "I need two pillows.", "need two pillows"),
    (7, "I want to go home.", "want home"),
    (8, "Please help me move to the chair.", "help move chair"),
    (9, "I would like to listen to music.", "listen music"),
    (10, "Could you turn off the light?", "turn off light"),
    (11, "I need a little more time.", "need more time"),
    (12, "I am feeling tired.", "feel tired"),
    (13, "Please close the door.", "close door"),
    (14, "I do not need help right now.", "no help now"),
    (15, "Please bring my phone.", "bring phone"),
    (16, "I would like to talk to my friend.", "talk friend"),
    (17, "Can we go outside?", "go outside"),
    (18, "Please put the book on the table.", "book table"),
    (19, "I would like a warm blanket.", "warm blanket"),
    (20, "Please wait for me.", "wait me"),
]


def levenshtein_chars(a: str, b: str) -> int:
    """Character-level edit distance (insert/delete/substitute) as correction cost proxy."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(
                prev[j] + 1,      # delete
                curr[j - 1] + 1,  # insert
                prev[j - 1] + cost,
            )
        prev = curr
    return prev[-1]


def eval_next_word_test(predictor: SpeakEasePredictor) -> dict:
    nw_test = pd.read_csv(PROCESSED_DIR / "next_word_test.csv")
    prefixes = nw_test["prefix"].astype(str).tolist()
    targets = [w.strip().lower() for w in nw_test["next_word"].astype(str).tolist()]
    n = len(targets)

    # 1. N-gram baseline
    ngram = predictor.ngram_baseline
    assert ngram is not None
    _ = ngram.predict("i would", top_k=3)
    ng_top1 = 0
    ng_top3 = 0
    ng_lats = []
    for p, t in zip(prefixes, targets):
        t0 = time.perf_counter()
        preds = ngram.predict(p, top_k=3)
        ng_lats.append((time.perf_counter() - t0) * 1000.0)
        if preds and preds[0] == t:
            ng_top1 += 1
        if t in preds:
            ng_top3 += 1

    # 2. LSTM accuracy (batched) + single-query CPU latency (300 matched prompts)
    model = predictor.lstm_model
    vocab = predictor.lstm_vocab
    max_len = predictor.lstm_max_len
    assert model is not None and vocab is not None
    model.eval()

    x_all = torch.tensor([vocab.encode_prefix(p, max_len=max_len) for p in prefixes], dtype=torch.long)
    lstm_top1 = 0
    lstm_top3 = 0
    batch_sz = 256
    with torch.no_grad():
        for start in range(0, n, batch_sz):
            xb = x_all[start : start + batch_sz]
            logits = model(xb)
            logits[:, PAD_ID] = float("-inf")
            logits[:, UNK_ID] = float("-inf")
            top3_ids = logits.topk(k=3, dim=1).indices.tolist()
            for i, ids in enumerate(top3_ids):
                words = [vocab.decode_id(idx) for idx in ids]
                tgt = targets[start + i]
                if words[0] == tgt:
                    lstm_top1 += 1
                if tgt in words:
                    lstm_top3 += 1

    # Single-query latency after warm-up (first 300 test prefixes)
    for _ in range(5):
        _ = predictor.predict_next_word("i would", top_k=3)
    lstm_lats = []
    for p in prefixes[:300]:
        t0 = time.perf_counter()
        _ = predictor.predict_next_word(p, top_k=3)
        lstm_lats.append((time.perf_counter() - t0) * 1000.0)

    return {
        "split": "test (untouched held-out)",
        "num_examples": n,
        "trigram_backoff_ngram": {
            "top1_accuracy_pct": round(100.0 * ng_top1 / n, 2),
            "top3_accuracy_pct": round(100.0 * ng_top3 / n, 2),
            "median_latency_ms": round(percentile(ng_lats, 50), 4),
            "p95_latency_ms": round(percentile(ng_lats, 95), 4),
        },
        "pytorch_lstm_128": {
            "top1_accuracy_pct": round(100.0 * lstm_top1 / n, 2),
            "top3_accuracy_pct": round(100.0 * lstm_top3 / n, 2),
            "median_latency_ms": round(percentile(lstm_lats, 50), 3),
            "p95_latency_ms": round(percentile(lstm_lats, 95), 3),
        },
    }


def eval_sentence_test(predictor: SpeakEasePredictor) -> tuple[dict, pd.DataFrame]:
    test_pairs = pd.read_csv(PROCESSED_DIR / "test_pairs.csv")
    frozen = json.loads((EVAL_DIR / "frozen_test_prompts.json").read_text(encoding="utf-8"))

    retriever = predictor.retrieval_baseline
    assert retriever is not None
    assert predictor.t5_model is not None, "T5-Small checkpoint must be loaded for Week 4 final eval"

    # Retrieval on ALL 1,500 test pairs (fast reference benchmark)
    all_rl, all_kr, all_lats = [], [], []
    all_neg_n, all_neg_ok = 0, 0
    for _, r in test_pairs.iterrows():
        t0 = time.perf_counter()
        preds = retriever.predict(str(r["raw_input"]), task=str(r["task"]), top_k=3)
        all_lats.append((time.perf_counter() - t0) * 1000.0)
        all_rl.append(max((rouge_l_f1(p, str(r["target_text"])) for p in preds), default=0.0))
        all_kr.append(max((keyword_recall(str(r["raw_input"]), p) for p in preds), default=0.0))
        if bool(r["input_has_negation"]):
            all_neg_n += 1
            if any(bool(set(tokenize(p)) & NEGATION_WORDS) for p in preds):
                all_neg_ok += 1

    # Matched evaluation on the 50 FROZEN test prompts
    _ = predictor.generate_sentences("cold water", task="expand_keywords", top_k=3)

    ret_rl, ret_kr, ret_lat = [], [], []
    t5_rl, t5_kr, t5_lat = [], [], []
    neg_n, ret_neg_ok, t5_neg_ok = 0, 0, 0
    cat_stats: dict[str, dict[str, list[float]]] = {}
    rows = []

    print(f"Running matched held-out evaluation on {len(frozen)} frozen test prompts...")
    for idx, item in enumerate(frozen, start=1):
        raw_inp = item["raw_input"]
        task = item["task"]
        ref = item["reference_target"]
        cat = item["category"]
        has_neg = bool(item["input_has_negation"])

        # Retrieval
        t0 = time.perf_counter()
        r_preds = retriever.predict(raw_inp, task=task, top_k=3)
        r_ms = (time.perf_counter() - t0) * 1000.0
        r_best_rl = max((rouge_l_f1(p, ref) for p in r_preds), default=0.0)
        r_best_kr = max((keyword_recall(raw_inp, p) for p in r_preds), default=0.0)
        r_neg = any(bool(set(tokenize(p)) & NEGATION_WORDS) for p in r_preds) if has_neg else None

        # T5-Small
        t5_res = predictor.generate_sentences(raw_inp, task=task, top_k=3)
        t_preds = t5_res["suggestions"]
        t_ms = float(t5_res["latency_ms"])
        t_best_rl = max((rouge_l_f1(p, ref) for p in t_preds), default=0.0)
        t_best_kr = max((keyword_recall(raw_inp, p) for p in t_preds), default=0.0)
        t_neg = any(bool(set(tokenize(p)) & NEGATION_WORDS) for p in t_preds) if has_neg else None

        ret_rl.append(r_best_rl)
        ret_kr.append(r_best_kr)
        ret_lat.append(r_ms)
        t5_rl.append(t_best_rl)
        t5_kr.append(t_best_kr)
        t5_lat.append(t_ms)

        if has_neg:
            neg_n += 1
            if r_neg:
                ret_neg_ok += 1
            if t_neg:
                t5_neg_ok += 1

        bucket = cat_stats.setdefault(cat, {"ret_rl": [], "t5_rl": [], "ret_kr": [], "t5_kr": []})
        bucket["ret_rl"].append(r_best_rl)
        bucket["t5_rl"].append(t_best_rl)
        bucket["ret_kr"].append(r_best_kr)
        bucket["t5_kr"].append(t_best_kr)

        rows.append({
            "prompt_id": item["prompt_id"],
            "category": cat,
            "source": item["source"],
            "task": task,
            "raw_input": raw_inp,
            "reference_target": ref,
            "input_has_negation": has_neg,
            "retrieval_top3": " | ".join(r_preds),
            "retrieval_best_rouge_l": round(r_best_rl, 4),
            "retrieval_best_kw_recall": round(r_best_kr, 4),
            "retrieval_neg_preserved": r_neg,
            "t5_top3": " | ".join(t_preds),
            "t5_best_rouge_l": round(t_best_rl, 4),
            "t5_best_kw_recall": round(t_best_kr, 4),
            "t5_neg_preserved": t_neg,
            "t5_latency_ms": round(t_ms, 1),
        })
        if idx % 10 == 0 or idx == len(frozen):
            print(f"  completed {idx}/{len(frozen)} frozen prompts", flush=True)

    category_summary = {}
    for cat, vals in sorted(cat_stats.items()):
        category_summary[cat] = {
            "count": len(vals["ret_rl"]),
            "retrieval_rouge_l": round(sum(vals["ret_rl"]) / len(vals["ret_rl"]), 4),
            "t5_rouge_l": round(sum(vals["t5_rl"]) / len(vals["t5_rl"]), 4),
            "retrieval_kw_recall": round(sum(vals["ret_kr"]) / len(vals["ret_kr"]), 4),
            "t5_kw_recall": round(sum(vals["t5_kr"]) / len(vals["t5_kr"]), 4),
        }

    metrics = {
        "retrieval_full_test_1500": {
            "num_examples": len(test_pairs),
            "mean_best_of_3_rouge_l": round(sum(all_rl) / len(all_rl), 4),
            "mean_best_of_3_keyword_recall": round(sum(all_kr) / len(all_kr), 4),
            "negation_cases": all_neg_n,
            "negation_preservation_pct": round(100.0 * all_neg_ok / max(1, all_neg_n), 2),
            "median_latency_ms": round(percentile(all_lats, 50), 3),
            "p95_latency_ms": round(percentile(all_lats, 95), 3),
        },
        "frozen_50_matched": {
            "num_examples": len(frozen),
            "negation_cases": neg_n,
            "keyword_retrieval_baseline": {
                "mean_best_of_3_rouge_l": round(sum(ret_rl) / len(ret_rl), 4),
                "mean_best_of_3_keyword_recall": round(sum(ret_kr) / len(ret_kr), 4),
                "negation_preservation_pct": round(100.0 * ret_neg_ok / max(1, neg_n), 2),
                "median_latency_ms": round(percentile(ret_lat, 50), 3),
                "p95_latency_ms": round(percentile(ret_lat, 95), 3),
            },
            "t5_small_aac": {
                "mean_best_of_3_rouge_l": round(sum(t5_rl) / len(t5_rl), 4),
                "mean_best_of_3_keyword_recall": round(sum(t5_kr) / len(t5_kr), 4),
                "negation_preservation_pct": round(100.0 * t5_neg_ok / max(1, neg_n), 2),
                "median_latency_ms": round(percentile(t5_lat, 50), 1),
                "p95_latency_ms": round(percentile(t5_lat, 95), 1),
            },
            "by_category": category_summary,
        },
    }
    return metrics, pd.DataFrame(rows)


def eval_action_savings_20_trials(predictor: SpeakEasePredictor) -> tuple[dict, pd.DataFrame]:
    """Evaluate 20 scripted trials with deterministic physical action counts.

    Counts:
    - manual_actions = len(target_message) + 1 (Speak click)
    - ai_actions_accept_as_is = len(short_input) + 1 (Generate) + 1 (Select) + 1 (Speak)
    - ai_actions_exact_edit = ai_actions_accept_as_is + min_levenshtein(best_candidate, target)
    (Exact edit distance honestly penalizes short or imperfect suggestions, yielding
    negative savings whenever manual editing costs more than typing from scratch!)
    """
    rows = []
    for trial_id, target, short_inp in SCRIPTED_20_TRIALS:
        manual_actions = len(target) + 1
        t5_res = predictor.generate_sentences(short_inp, task="expand_keywords", top_k=3)
        t5_cands = t5_res["suggestions"]
        ret_cands = predictor.retrieval_baseline.predict(short_inp, task="expand_keywords", top_k=3)

        # Best candidate for exact target edit cost
        t5_best_cand = min(t5_cands, key=lambda c: levenshtein_chars(c, target))
        ret_best_cand = min(ret_cands, key=lambda c: levenshtein_chars(c, target))

        t5_edit_cost = levenshtein_chars(t5_best_cand, target)
        ret_edit_cost = levenshtein_chars(ret_best_cand, target)

        accept_actions = len(short_inp) + 3  # input chars + Generate + Select + Speak
        t5_exact_actions = accept_actions + t5_edit_cost
        ret_exact_actions = accept_actions + ret_edit_cost

        accept_savings_pct = 100.0 * (manual_actions - accept_actions) / manual_actions
        t5_exact_savings_pct = 100.0 * (manual_actions - t5_exact_actions) / manual_actions
        ret_exact_savings_pct = 100.0 * (manual_actions - ret_exact_actions) / manual_actions

        t5_best_rl = max((rouge_l_f1(c, target) for c in t5_cands), default=0.0)
        ret_best_rl = max((rouge_l_f1(c, target) for c in ret_cands), default=0.0)
        t5_kw = max((keyword_recall(short_inp, c) for c in t5_cands), default=0.0)

        rows.append({
            "trial": trial_id,
            "target_message": target,
            "short_input": short_inp,
            "t5_best_suggestion": t5_best_cand,
            "retrieval_best_suggestion": ret_best_cand,
            "manual_actions": manual_actions,
            "ai_accept_actions": accept_actions,
            "ai_accept_savings_pct": round(accept_savings_pct, 1),
            "t5_edit_chars": t5_edit_cost,
            "t5_exact_actions": t5_exact_actions,
            "t5_exact_savings_pct": round(t5_exact_savings_pct, 1),
            "retrieval_edit_chars": ret_edit_cost,
            "retrieval_exact_actions": ret_exact_actions,
            "retrieval_exact_savings_pct": round(ret_exact_savings_pct, 1),
            "t5_best_rouge_l": round(t5_best_rl, 4),
            "retrieval_best_rouge_l": round(ret_best_rl, 4),
            "t5_kw_recall": round(t5_kw, 4),
            "t5_latency_ms": round(float(t5_res["latency_ms"]), 1),
        })

    df = pd.DataFrame(rows)
    summary = {
        "note": (
            "Deterministic scripted action-count simulation across the 20 trials from "
            "SpeakEase_AI_4_Week_Training_Plan.xlsx (Sheet 6). Not a clinical human-subject study."
        ),
        "num_trials": len(df),
        "mean_manual_actions": round(float(df["manual_actions"].mean()), 2),
        "mean_ai_accept_actions": round(float(df["ai_accept_actions"].mean()), 2),
        "mean_ai_accept_savings_pct": round(float(df["ai_accept_savings_pct"].mean()), 2),
        "mean_t5_exact_actions": round(float(df["t5_exact_actions"].mean()), 2),
        "mean_t5_exact_savings_pct": round(float(df["t5_exact_savings_pct"].mean()), 2),
        "mean_retrieval_exact_actions": round(float(df["retrieval_exact_actions"].mean()), 2),
        "mean_retrieval_exact_savings_pct": round(float(df["retrieval_exact_savings_pct"].mean()), 2),
        "t5_positive_exact_savings_trials": int((df["t5_exact_savings_pct"] > 0).sum()),
        "t5_mean_rouge_l": round(float(df["t5_best_rouge_l"].mean()), 4),
        "retrieval_mean_rouge_l": round(float(df["retrieval_best_rouge_l"].mean()), 4),
        "t5_mean_kw_recall": round(float(df["t5_kw_recall"].mean()), 4),
        "t5_median_latency_ms": round(float(df["t5_latency_ms"].median()), 1),
    }
    return summary, df


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading SpeakEasePredictor (LSTM + T5-Small + Week 1 baselines)...")
    predictor = SpeakEasePredictor(load_baselines=True)
    print("Status:", json.dumps(predictor.status()))

    print("\n[1/3] Evaluating next-word models on held-out test split (10,348 rows)...")
    nw_results = eval_next_word_test(predictor)

    print("\n[2/3] Evaluating sentence models on held-out test split & 50 frozen prompts...")
    sent_results, frozen_df = eval_sentence_test(predictor)

    print("\n[3/3] Running 20 matched scripted communication action-saving trials...")
    action_summary, action_df = eval_action_savings_20_trials(predictor)

    t5_cfg_path = PROJECT_ROOT / "models" / "t5_small_aac" / "training_config.json"
    t5_train_meta = json.loads(t5_cfg_path.read_text(encoding="utf-8")) if t5_cfg_path.exists() else {}

    final = {
        "evaluated_at": "Week 4 Final (frozen configurations, no tuning on test set)",
        "t5_checkpoint_info": {
            "train_examples": t5_train_meta.get("train_examples"),
            "epochs": t5_train_meta.get("epochs"),
            "best_val_loss": t5_train_meta.get("best_val_loss"),
            "mode": t5_train_meta.get("mode"),
        },
        "next_word_test": nw_results,
        "sentence_test": sent_results,
        "action_savings_20_trials": action_summary,
    }

    (EVAL_DIR / "week4_final_metrics.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    frozen_df.to_csv(EVAL_DIR / "week4_frozen_50_comparison.csv", index=False)
    action_df.to_csv(EVAL_DIR / "week4_action_savings_20_trials.csv", index=False)

    print("\n=== WEEK 4 FINAL HELD-OUT EVALUATION COMPLETE ===")
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
