"""Day 5 — Simple, transparent baselines & metrics for SpeakEase AI.

1. NextWordNgramBaseline:
   - Unigram + Bigram + Trigram count backoff predictor (`collections.Counter`)
   - Trained strictly on `next_word_train.csv`
   - Returns top-3 next words

2. KeywordRetrievalBaseline:
   - IDF-weighted keyword overlap retrieval over `train_pairs.jsonl`
   - Includes a negation alignment bonus/penalty so "no coffee" prefers
     negative sentences instead of affirmative ones
   - Includes fixed everyday AAC quick-phrase fallback if input is empty or
     no training sentence overlaps strongly
   - Returns up to 3 distinct candidate sentences

3. Evaluation & Frozen Test Prompts:
   - Evaluates both baselines on the VALIDATION split only (test remains untouched)
   - Measures Top-1/Top-3 word accuracy, ROUGE-L F1 (best of top-3),
     keyword recall, negation preservation rate, and median/p95 CPU latency (ms)
   - Freezes 50 stratified held-out prompts from `test_pairs.jsonl` for Week 4
     final testing (no tuning on these prompts!)
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EVAL_DIR = PROJECT_ROOT / "evaluation"

WORD_RE = re.compile(r"[A-Za-z0-9']+")
NEGATION_WORDS = {
    "no", "not", "never", "none", "nothing", "nobody", "neither", "nowhere",
    "without", "don't", "doesn't", "didn't", "can't", "cannot", "won't",
    "wouldn't", "couldn't", "shouldn't", "isn't", "aren't", "wasn't", "weren't",
    "haven't", "hasn't", "hadn't", "ain't",
}
STOPWORDS = {
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "to", "of",
    "in", "on", "at", "for", "with", "and", "or", "but", "it", "this", "that",
    "i", "me", "my", "you", "your", "we", "our", "he", "she", "they",
}

FIXED_QUICK_PHRASES = [
    "Yes, please.",
    "No, thank you.",
    "Please help me.",
    "Thank you very much.",
    "I need a moment, please.",
    "Please bring me some water.",
]


def tokenize(text: str) -> list[str]:
    return [w for w in WORD_RE.findall(str(text).lower()) if w]


def content_tokens(text: str) -> list[str]:
    toks = tokenize(text)
    return [t for t in toks if t in NEGATION_WORDS or t.isdigit() or t not in STOPWORDS]


def strip_task_prefix(text: str) -> str:
    s = str(text).strip()
    for p in ("expand keywords:", "complete sentence:"):
        if s.lower().startswith(p):
            return s[len(p) :].strip()
    return s


class NextWordNgramBaseline:
    """Trigram -> Bigram -> Unigram backoff next-word predictor."""

    def __init__(self) -> None:
        self.unigrams: Counter[str] = Counter()
        self.bigrams: dict[str, Counter[str]] = defaultdict(Counter)
        self.trigrams: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.top_unigrams: list[str] = []

    def fit(self, prefixes: list[str], next_words: list[str]) -> "NextWordNgramBaseline":
        for pref, nxt in zip(prefixes, next_words):
            toks = tokenize(pref)
            w = str(nxt).strip().lower()
            if not w:
                continue
            self.unigrams[w] += 1
            if len(toks) >= 1:
                self.bigrams[toks[-1]][w] += 1
            if len(toks) >= 2:
                self.trigrams[(toks[-2], toks[-1])][w] += 1
        self.top_unigrams = [w for w, _ in self.unigrams.most_common(20)]
        return self

    def predict(self, prefix: str, top_k: int = 3) -> list[str]:
        toks = tokenize(prefix)
        preds: list[str] = []
        seen: set[str] = set()

        def _add(counter: Counter[str] | None) -> None:
            if not counter:
                return
            for word, _ in counter.most_common(top_k * 2):
                if word not in seen:
                    preds.append(word)
                    seen.add(word)
                    if len(preds) >= top_k:
                        return

        if len(toks) >= 2:
            _add(self.trigrams.get((toks[-2], toks[-1])))
        if len(preds) < top_k and len(toks) >= 1:
            _add(self.bigrams.get(toks[-1]))
        if len(preds) < top_k:
            for word in self.top_unigrams:
                if word not in seen:
                    preds.append(word)
                    seen.add(word)
                    if len(preds) >= top_k:
                        break
        return preds[:top_k]


class KeywordRetrievalBaseline:
    """IDF-weighted inverted-index keyword overlap retrieval with negation awareness."""

    def __init__(self) -> None:
        self.sentences: list[str] = []
        self.sent_tokens: list[set[str]] = []
        self.sent_has_neg: list[bool] = []
        self.sent_norm_prefix: list[str] = []
        self.idf: dict[str, float] = {}
        self.inv_index: dict[str, list[int]] = defaultdict(list)

    def fit(self, sentences: list[str]) -> "KeywordRetrievalBaseline":
        seen_lower: set[str] = set()
        unique_sents: list[str] = []
        for s in sentences:
            clean = str(s).strip()
            low = clean.lower()
            if clean and low not in seen_lower:
                seen_lower.add(low)
                unique_sents.append(clean)

        self.sentences = unique_sents
        df: Counter[str] = Counter()
        for idx, s in enumerate(self.sentences):
            toks = set(content_tokens(s))
            if not toks:
                toks = set(tokenize(s))
            self.sent_tokens.append(toks)
            self.sent_has_neg.append(bool(set(tokenize(s)) & NEGATION_WORDS))
            self.sent_norm_prefix.append(" ".join(tokenize(s)))
            for t in toks:
                df[t] += 1
                self.inv_index[t].append(idx)

        n_docs = max(1, len(self.sentences))
        self.idf = {t: math.log((n_docs + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        return self

    def predict(
        self, query: str, task: str = "expand_keywords", top_k: int = 3
    ) -> list[str]:
        raw = strip_task_prefix(query)
        q_all = tokenize(raw)
        if not q_all:
            return FIXED_QUICK_PHRASES[:top_k]

        q_toks = set(content_tokens(raw)) or set(q_all)
        q_has_neg = bool(set(q_all) & NEGATION_WORDS)
        q_norm = " ".join(q_all)

        # Gather candidate docs from inverted index (skip ultra-frequent stop tokens if possible)
        candidate_ids: set[int] = set()
        for t in q_toks:
            postings = self.inv_index.get(t)
            if postings:
                candidate_ids.update(postings)

        if not candidate_ids:
            return FIXED_QUICK_PHRASES[:top_k]

        q_weight_total = sum(self.idf.get(t, 1.0) for t in q_toks) or 1.0
        scored: list[tuple[float, int]] = []

        for idx in candidate_ids:
            s_toks = self.sent_tokens[idx]
            overlap = q_toks & s_toks
            if not overlap:
                continue
            idf_recall = sum(self.idf.get(t, 1.0) for t in overlap) / q_weight_total
            jaccard = len(overlap) / max(1, len(q_toks | s_toks))
            score = 0.70 * idf_recall + 0.30 * jaccard

            # Reward matching prefix for prefix-completion queries
            if task == "complete_prefix" and self.sent_norm_prefix[idx].startswith(q_norm):
                score += 0.45

            # Penalize negation mismatch so "no coffee" avoids affirmative matches
            if q_has_neg and self.sent_has_neg[idx]:
                score += 0.15
            elif q_has_neg != self.sent_has_neg[idx]:
                score -= 0.12

            scored.append((score, idx))

        if not scored:
            return FIXED_QUICK_PHRASES[:top_k]

        scored.sort(key=lambda item: (-item[0], len(self.sentences[item[1]])))
        results: list[str] = []
        seen_out: set[str] = set()
        for _, idx in scored:
            cand = self.sentences[idx]
            low = cand.lower()
            if low not in seen_out:
                results.append(cand)
                seen_out.add(low)
                if len(results) >= top_k:
                    break

        if not results:
            return FIXED_QUICK_PHRASES[:top_k]
        return results


def rouge_l_f1(pred: str, ref: str) -> float:
    """Word-level ROUGE-L F1 score."""
    p = tokenize(pred)
    r = tokenize(ref)
    if not p or not r:
        return 0.0
    m, n = len(p), len(r)
    dp = [0] * (n + 1)
    for tok_p in p:
        prev = 0
        for j, tok_r in enumerate(r, start=1):
            tmp = dp[j]
            if tok_p == tok_r:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = tmp
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return 2 * prec * rec / (prec + rec)


def keyword_recall(query: str, pred: str) -> float:
    q_toks = set(content_tokens(strip_task_prefix(query)))
    if not q_toks:
        return 0.0
    p_toks = set(tokenize(pred))
    return len(q_toks & p_toks) / len(q_toks)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[k]


def evaluate_next_word(model: NextWordNgramBaseline, val_df: pd.DataFrame) -> dict:
    # Warm-up
    _ = model.predict("i want to", top_k=3)

    top1 = 0
    top3 = 0
    latencies_ms: list[float] = []
    n = len(val_df)
    for pref, target in zip(val_df["prefix"], val_df["next_word"]):
        tgt = str(target).strip().lower()
        t0 = time.perf_counter()
        preds = model.predict(str(pref), top_k=3)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if preds and preds[0] == tgt:
            top1 += 1
        if tgt in preds:
            top3 += 1

    return {
        "model": "trigram_backoff_ngram",
        "split": "validation",
        "num_examples": n,
        "top1_accuracy_pct": round(100.0 * top1 / n, 2),
        "top3_accuracy_pct": round(100.0 * top3 / n, 2),
        "median_latency_ms": round(percentile(latencies_ms, 50), 4),
        "p95_latency_ms": round(percentile(latencies_ms, 95), 4),
    }


def evaluate_retrieval(model: KeywordRetrievalBaseline, val_df: pd.DataFrame) -> dict:
    # Warm-up
    _ = model.predict("water cold", task="expand_keywords", top_k=3)

    best_rouges: list[float] = []
    best_kw_recalls: list[float] = []
    latencies_ms: list[float] = []
    neg_total = 0
    neg_preserved = 0
    prefix_rouges: list[float] = []
    kw_rouges: list[float] = []

    for _, r in val_df.iterrows():
        raw_inp = str(r["raw_input"])
        task = str(r["task"])
        ref = str(r["target_text"])
        inp_neg = bool(r["input_has_negation"])

        t0 = time.perf_counter()
        preds = model.predict(raw_inp, task=task, top_k=3)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        rl = max((rouge_l_f1(p, ref) for p in preds), default=0.0)
        kr = max((keyword_recall(raw_inp, p) for p in preds), default=0.0)
        best_rouges.append(rl)
        best_kw_recalls.append(kr)

        if task == "complete_prefix":
            prefix_rouges.append(rl)
        else:
            kw_rouges.append(rl)

        if inp_neg:
            neg_total += 1
            if any(bool(set(tokenize(p)) & NEGATION_WORDS) for p in preds):
                neg_preserved += 1

    return {
        "model": "keyword_overlap_retrieval",
        "split": "validation",
        "num_examples": len(val_df),
        "mean_best_of_3_rouge_l": round(sum(best_rouges) / len(best_rouges), 4),
        "mean_best_of_3_rouge_l_keywords": round(sum(kw_rouges) / max(1, len(kw_rouges)), 4),
        "mean_best_of_3_rouge_l_prefix": round(sum(prefix_rouges) / max(1, len(prefix_rouges)), 4),
        "mean_best_of_3_keyword_recall": round(sum(best_kw_recalls) / len(best_kw_recalls), 4),
        "negation_cases": neg_total,
        "negation_preservation_pct": round(100.0 * neg_preserved / max(1, neg_total), 2),
        "median_latency_ms": round(percentile(latencies_ms, 50), 3),
        "p95_latency_ms": round(percentile(latencies_ms, 95), 3),
    }


def freeze_test_prompts(test_df: pd.DataFrame, total: int = 50, seed: int = 42) -> list[dict]:
    """Select 50 stratified held-out prompts from test_pairs and freeze them for Week 4.

    We do NOT evaluate or tune on these prompts during Week 1-3.
    """
    neg_pool = test_df[(test_df["input_has_negation"]) & (test_df["source"] == "aac_conversations")]
    qty_pool = test_df[(test_df["has_quantity"]) & (~test_df["input_has_negation"]) & (test_df["source"] == "aac_conversations")]
    q_pool = test_df[(test_df["is_question"]) & (~test_df["input_has_negation"]) & (test_df["source"] == "aac_conversations")]
    pref_pool = test_df[(test_df["task"] == "complete_prefix") & (~test_df["input_has_negation"])]
    cg_pool = test_df[test_df["source"] == "commongen"]
    gen_pool = test_df[(test_df["source"] == "aac_conversations") & (test_df["task"] == "expand_keywords")]

    chosen_parts = [
        (neg_pool.sample(n=min(10, len(neg_pool)), random_state=seed), "negation"),
        (qty_pool.sample(n=min(8, len(qty_pool)), random_state=seed), "quantity"),
        (q_pool.sample(n=min(8, len(q_pool)), random_state=seed), "question"),
        (pref_pool.sample(n=min(8, len(pref_pool)), random_state=seed), "prefix_completion"),
        (cg_pool.sample(n=min(8, len(cg_pool)), random_state=seed), "commongen_concepts"),
        (gen_pool.sample(n=min(15, len(gen_pool)), random_state=seed), "general_aac"),
    ]

    records = []
    seen_targets: set[str] = set()
    for part, category in chosen_parts:
        for _, r in part.iterrows():
            if r["norm_target"] in seen_targets:
                continue
            seen_targets.add(r["norm_target"])
            records.append({
                "prompt_id": f"FP-{len(records)+1:02d}",
                "category": category,
                "source": str(r["source"]),
                "task": str(r["task"]),
                "raw_input": str(r["raw_input"]),
                "model_input": str(r["model_input"]),
                "reference_target": str(r["target_text"]),
                "input_has_negation": bool(r["input_has_negation"]),
                "has_quantity": bool(r["has_quantity"]),
                "group_id": str(r["group_id"]),
            })
            if len(records) >= total:
                break
        if len(records) >= total:
            break

    return records


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    nw_train = pd.read_csv(PROCESSED_DIR / "next_word_train.csv")
    nw_val = pd.read_csv(PROCESSED_DIR / "next_word_val.csv")
    train_pairs = pd.read_csv(PROCESSED_DIR / "train_pairs.csv")
    val_pairs = pd.read_csv(PROCESSED_DIR / "val_pairs.csv")
    test_pairs = pd.read_csv(PROCESSED_DIR / "test_pairs.csv")

    print("Training next-word n-gram baseline on train split...")
    ngram = NextWordNgramBaseline().fit(
        nw_train["prefix"].astype(str).tolist(),
        nw_train["next_word"].astype(str).tolist(),
    )
    nw_metrics = evaluate_next_word(ngram, nw_val)

    print("Building keyword-overlap retrieval index on train split...")
    retriever = KeywordRetrievalBaseline().fit(train_pairs["target_text"].astype(str).tolist())
    ret_metrics = evaluate_retrieval(retriever, val_pairs)

    results = {
        "evaluated_on": "validation_split_only (test split untouched for Week 4)",
        "next_word_baseline": nw_metrics,
        "sentence_retrieval_baseline": ret_metrics,
    }
    json_path = EVAL_DIR / "week1_baseline_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    csv_rows = [
        {"task": "next_word", "model": nw_metrics["model"], "metric": "top1_accuracy_pct", "value": nw_metrics["top1_accuracy_pct"]},
        {"task": "next_word", "model": nw_metrics["model"], "metric": "top3_accuracy_pct", "value": nw_metrics["top3_accuracy_pct"]},
        {"task": "next_word", "model": nw_metrics["model"], "metric": "median_latency_ms", "value": nw_metrics["median_latency_ms"]},
        {"task": "sentence_expansion", "model": ret_metrics["model"], "metric": "mean_best_of_3_rouge_l", "value": ret_metrics["mean_best_of_3_rouge_l"]},
        {"task": "sentence_expansion", "model": ret_metrics["model"], "metric": "mean_best_of_3_keyword_recall", "value": ret_metrics["mean_best_of_3_keyword_recall"]},
        {"task": "sentence_expansion", "model": ret_metrics["model"], "metric": "negation_preservation_pct", "value": ret_metrics["negation_preservation_pct"]},
        {"task": "sentence_expansion", "model": ret_metrics["model"], "metric": "median_latency_ms", "value": ret_metrics["median_latency_ms"]},
    ]
    csv_path = EVAL_DIR / "week1_baseline_results.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    # Freeze 50 held-out test prompts for Week 4 (DO NOT inspect for tuning!)
    frozen = freeze_test_prompts(test_pairs, total=50, seed=42)
    frozen_json = EVAL_DIR / "frozen_test_prompts.json"
    frozen_csv = EVAL_DIR / "frozen_test_prompts.csv"
    frozen_json.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    pd.DataFrame(frozen).to_csv(frozen_csv, index=False)

    print("\n=== WEEK 1 BASELINE RESULTS (VALIDATION SPLIT) ===")
    print(json.dumps(results, indent=2))
    print(f"\nFrozen {len(frozen)} held-out test prompts -> {frozen_csv}")
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
