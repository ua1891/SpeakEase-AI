"""Day 4 — Group-disjoint splits & task pair generation for SpeakEase AI.

Follows Proposal Table 4.1:
- 70% train / 15% validation / 15% test (strictly grouped BEFORE creating pairs)
- Target ~10,000 cleaned input-output sentence-generation pairs combining
  AAC Conversations (primary) + CommonGen (concept-to-sentence support)

Note: The 4-week training plan spreadsheet mentions 80/10/10 as an alternative;
we follow the formal submitted Proposal Table 4.1 (70/15/15) for larger, more
reliable held-out validation and test sets.

Leakage prevention:
- Union-Find links rows sharing `group_id` (conversation_id+batch+lang for AAC,
  canonical sorted concept set for CommonGen) OR sharing `norm_target`.
- All task pairs and next-word sequences are generated AFTER split assignment.
- Hard assertions verify zero group_id and zero norm_target overlap across splits.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DOCS_DIR = PROJECT_ROOT / "docs"

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

# Target sentence-generation dataset size (~10,000 pairs per Proposal Objective 1)
TARGET_AAC_PAIRS = 8000
TARGET_CG_PAIRS = 2000

WORD_RE = re.compile(r"[A-Za-z0-9']+")

# Stopwords explicitly EXCLUDE negation, quantities, and wh-question words!
STOPWORDS = {
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "with", "about", "into", "from", "by",
    "as", "that", "this", "these", "those", "it", "its", "i", "me", "my",
    "we", "us", "our", "you", "your", "he", "him", "his", "she", "her",
    "they", "them", "their", "and", "or", "but", "so", "if", "then", "than",
    "just", "really", "very", "also", "too", "quite", "well", "oh", "um", "uh",
    "please", "would", "could", "should", "will", "shall", "might", "may",
    "do", "does", "did", "have", "has", "had", "got", "get", "let", "let's",
    "there", "here", "been", "like", "im", "i'm", "i'd", "i'll", "i've",
    "it's", "that's", "we're", "you're", "they're",
}

NEGATION_WORDS = {
    "no", "not", "never", "none", "nothing", "nobody", "neither", "nowhere",
    "without", "don't", "doesn't", "didn't", "can't", "cannot", "won't",
    "wouldn't", "couldn't", "shouldn't", "isn't", "aren't", "wasn't", "weren't",
    "haven't", "hasn't", "hadn't", "ain't",
}


def tokenize_words(text: str) -> list[str]:
    return [w for w in WORD_RE.findall(text.lower()) if w]


def extract_keywords(sentence: str, min_kw: int = 2, max_kw: int = 5) -> str:
    """Extract informative keywords while preserving negation, numbers, and names."""
    raw_tokens = WORD_RE.findall(sentence)
    lower_tokens = [t.lower() for t in raw_tokens]

    kept: list[str] = []
    seen: set[str] = set()
    for idx, (orig, tok) in enumerate(zip(raw_tokens, lower_tokens)):
        is_neg = tok in NEGATION_WORDS
        is_digit = tok.isdigit()
        is_proper = idx > 0 and orig[0].isupper() and tok not in STOPWORDS
        is_content = tok not in STOPWORDS and len(tok) >= 2

        if is_neg or is_digit or is_proper or is_content:
            if tok not in seen:
                kept.append(tok)
                seen.add(tok)

    # Fallback if sentence was mostly stopwords
    if len(kept) < min_kw:
        for tok in lower_tokens:
            if tok not in seen and len(tok) >= 2:
                kept.append(tok)
                seen.add(tok)
            if len(kept) >= min_kw:
                break

    # If longer than max_kw, always keep negation/digits first, then preserve order
    if len(kept) > max_kw:
        priority = {t for t in kept if t in NEGATION_WORDS or t.isdigit()}
        selected = []
        for t in kept:
            if t in priority:
                selected.append(t)
        for t in kept:
            if t not in priority and len(selected) < max_kw:
                selected.append(t)
        # Restore original sentence order
        order = {t: i for i, t in enumerate(kept)}
        kept = sorted(selected, key=lambda t: order[t])

    return " ".join(kept)


def build_prefix(sentence: str, rng: random.Random) -> str:
    """Truncate a sentence to a natural leading prefix (2 to ~55% of words)."""
    words = sentence.split()
    if len(words) <= 3:
        return " ".join(words[:1])
    max_pref = max(2, min(6, int(len(words) * 0.6)))
    min_pref = 2
    k = rng.randint(min_pref, max_pref)
    return " ".join(words[:k]).rstrip(",;:")


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_grouped_splits(df: pd.DataFrame, seed: int = SEED) -> pd.Series:
    """Assign 70/15/15 splits grouping by BOTH `group_id` and `norm_target`."""
    n = len(df)
    uf = UnionFind(n)

    group_first: dict[str, int] = {}
    target_first: dict[str, int] = {}

    for idx, (gid, nt) in enumerate(zip(df["group_id"], df["norm_target"])):
        if gid in group_first:
            uf.union(idx, group_first[gid])
        else:
            group_first[gid] = idx

        if nt in target_first:
            uf.union(idx, target_first[nt])
        else:
            target_first[nt] = idx

    components: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        components[uf.find(idx)].append(idx)

    comp_ids = list(components.keys())
    rng = random.Random(seed)
    rng.shuffle(comp_ids)

    n_train_target = int(n * TRAIN_RATIO)
    n_val_target = int(n * VAL_RATIO)

    splits = [""] * n
    counts = {"train": 0, "validation": 0, "test": 0}
    for cid in comp_ids:
        members = components[cid]
        if counts["train"] < n_train_target:
            sp = "train"
        elif counts["validation"] < n_val_target:
            sp = "validation"
        else:
            sp = "test"
        for m in members:
            splits[m] = sp
        counts[sp] += len(members)

    return pd.Series(splits, index=df.index, name="split")


def create_aac_pairs(aac_df: pd.DataFrame, target_total: int, seed: int = SEED) -> pd.DataFrame:
    """Sample balanced AAC rows per split and create keyword or prefix pairs."""
    rng = random.Random(seed)
    split_targets = {
        "train": int(target_total * TRAIN_RATIO),
        "validation": int(target_total * VAL_RATIO),
        "test": target_total - int(target_total * TRAIN_RATIO) - int(target_total * VAL_RATIO),
    }

    rows = []
    for sp, cap in split_targets.items():
        sub = aac_df[aac_df["split"] == sp].copy()
        # Prioritize authentic telegraphic pairs, negation, and quantities
        sub["priority"] = (
            sub["is_telegraphic"].astype(int) * 2
            + sub["has_negation"].astype(int) * 2
            + sub["has_quantity"].astype(int)
        )
        sub = sub.sample(frac=1.0, random_state=seed).sort_values("priority", ascending=False)
        chosen = sub.head(min(cap, len(sub))).copy()

        # Re-shuffle chosen rows so task assignment is unbiased
        chosen = chosen.sample(frac=1.0, random_state=seed + 1)
        for i, (_, r) in enumerate(chosen.iterrows()):
            target = r["target_text"]
            # ~70% keyword expansion (preferring clean authentic telegraphic utterance when aligned),
            # ~30% prefix completion
            use_prefix = (i % 10 in (2, 5, 8)) and (not r["is_telegraphic"]) and (r["word_count"] >= 5)

            if use_prefix:
                inp = build_prefix(target, rng)
                task = "complete_prefix"
                model_input = f"complete sentence: {inp}"
                pair_origin = "aac_prefix"
            else:
                if r["is_telegraphic"] and 2 <= r["u_word_count"] <= 7:
                    inp = re.sub(r"[^\w\s']", " ", str(r["raw_utterance"]).lower())
                    inp = re.sub(r"\s+", " ", inp).strip()
                    pair_origin = "aac_telegraphic"
                else:
                    inp = extract_keywords(target)
                    pair_origin = "aac_extracted_kw"
                task = "expand_keywords"
                model_input = f"expand keywords: {inp}"

            if not inp:
                continue

            rows.append({
                "source": "aac_conversations",
                "pair_origin": pair_origin,
                "task": task,
                "split": sp,
                "group_id": r["group_id"],
                "raw_input": inp,
                "model_input": model_input,
                "target_text": target,
                "norm_target": r["norm_target"],
                "has_negation": bool(r["has_negation"]),
                "has_quantity": bool(r["has_quantity"]),
                "is_question": bool(r["is_question"]),
                "input_has_negation": bool(set(tokenize_words(inp)) & NEGATION_WORDS),
            })

    return pd.DataFrame(rows)


def create_commongen_pairs(cg_df: pd.DataFrame, target_total: int, seed: int = SEED) -> pd.DataFrame:
    split_targets = {
        "train": int(target_total * TRAIN_RATIO),
        "validation": int(target_total * VAL_RATIO),
        "test": target_total - int(target_total * TRAIN_RATIO) - int(target_total * VAL_RATIO),
    }

    rows = []
    for sp, cap in split_targets.items():
        sub = cg_df[cg_df["split"] == sp].copy()
        chosen = sub.sample(n=min(cap, len(sub)), random_state=seed)
        for _, r in chosen.iterrows():
            inp = str(r["keywords_text"]).strip()
            if not inp:
                continue
            rows.append({
                "source": "commongen",
                "pair_origin": "commongen_concepts",
                "task": "expand_keywords",
                "split": sp,
                "group_id": r["group_id"],
                "raw_input": inp,
                "model_input": f"expand keywords: {inp}",
                "target_text": r["target_text"],
                "norm_target": r["norm_target"],
                "has_negation": bool(r["has_negation"]),
                "has_quantity": bool(r["has_quantity"]),
                "is_question": bool(r["is_question"]),
                "input_has_negation": bool(set(tokenize_words(inp)) & NEGATION_WORDS),
            })

    return pd.DataFrame(rows)


def create_next_word_pairs(aac_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create prefix -> next_word pairs strictly inside each split."""
    out: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for _, r in aac_df.iterrows():
        toks = tokenize_words(r["target_text"])
        if len(toks) < 3:
            continue
        sp = r["split"]
        gid = r["group_id"]
        for i in range(1, len(toks)):
            prefix_toks = toks[max(0, i - 6) : i]  # keep up to last 6 words of context
            out[sp].append({
                "group_id": gid,
                "prefix": " ".join(prefix_toks),
                "next_word": toks[i],
                "context_len": len(prefix_toks),
            })
    return {sp: pd.DataFrame(rows) for sp, rows in out.items()}


def write_jsonl(df: pd.DataFrame, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in df.to_dict(orient="records"):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_review_30(train_df: pd.DataFrame, path: Path) -> None:
    """Save 30 diverse training pairs for manual inspection (never sample test!)."""
    parts = [
        train_df[train_df["input_has_negation"]].head(8),
        train_df[train_df["has_quantity"] & (train_df["source"] == "aac_conversations")].head(6),
        train_df[train_df["task"] == "complete_prefix"].head(6),
        train_df[train_df["pair_origin"] == "aac_telegraphic"].head(5),
        train_df[train_df["source"] == "commongen"].head(5),
    ]
    sample = pd.concat(parts).drop_duplicates(subset=["model_input", "target_text"]).head(30)
    lines = [
        "# Week 1 Day 4 — 30 Reviewed Training Pairs",
        "",
        "Sampled strictly from `train_pairs.jsonl` (test split untouched). Includes negation, quantities, prefix completions, authentic telegraphic AAC inputs, and CommonGen concept sets.",
        "",
        "| # | Origin | Task | Model Input | Target Sentence | Neg? | Qty? |",
        "|---:|---|---|---|---|---|---|",
    ]
    for idx, (_, r) in enumerate(sample.iterrows(), start=1):
        inp = str(r["model_input"]).replace("|", "\\|")
        tgt = str(r["target_text"]).replace("|", "\\|")
        lines.append(
            f"| {idx} | `{r['pair_origin']}` | `{r['task']}` | {inp} | {tgt} | "
            f"{'yes' if r['input_has_negation'] else 'no'} | {'yes' if r['has_quantity'] else 'no'} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    aac_df = pd.read_csv(PROCESSED_DIR / "aac_english_clean.csv")
    cg_df = pd.read_csv(PROCESSED_DIR / "commongen_clean.csv")

    # Assign group-disjoint splits independently per source, checking cross-source target overlap too
    aac_df["split"] = assign_grouped_splits(aac_df, seed=SEED)
    cg_df["split"] = assign_grouped_splits(cg_df, seed=SEED + 100)

    # Remove any rare cross-source exact norm_target collision between splits
    aac_split_by_target = dict(zip(aac_df["norm_target"], aac_df["split"]))
    cg_df = cg_df[
        ~cg_df.apply(
            lambda r: r["norm_target"] in aac_split_by_target and aac_split_by_target[r["norm_target"]] != r["split"],
            axis=1,
        )
    ].copy()

    # Build sentence-generation pairs AFTER splitting
    aac_pairs = create_aac_pairs(aac_df, TARGET_AAC_PAIRS, seed=SEED)
    cg_pairs = create_commongen_pairs(cg_df, TARGET_CG_PAIRS, seed=SEED + 200)
    all_pairs = pd.concat([aac_pairs, cg_pairs], ignore_index=True)

    # Hard leakage checks!
    splits = ["train", "validation", "test"]
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            g1 = set(all_pairs[all_pairs["split"] == s1]["group_id"])
            g2 = set(all_pairs[all_pairs["split"] == s2]["group_id"])
            t1 = set(all_pairs[all_pairs["split"] == s1]["norm_target"])
            t2 = set(all_pairs[all_pairs["split"] == s2]["norm_target"])
            assert len(g1 & g2) == 0, f"Group leakage between {s1} and {s2}: {len(g1 & g2)}"
            assert len(t1 & t2) == 0, f"Target leakage between {s1} and {s2}: {len(t1 & t2)}"

    # Save sentence-generation splits
    pair_counts = {}
    for sp, fname in [("train", "train_pairs"), ("validation", "val_pairs"), ("test", "test_pairs")]:
        sub = all_pairs[all_pairs["split"] == sp].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        sub.to_csv(PROCESSED_DIR / f"{fname}.csv", index=False)
        write_jsonl(sub, PROCESSED_DIR / f"{fname}.jsonl")
        pair_counts[sp] = {
            "total": len(sub),
            "by_source": {k: int(v) for k, v in Counter(sub["source"]).items()},
            "by_task": {k: int(v) for k, v in Counter(sub["task"]).items()},
            "by_origin": {k: int(v) for k, v in Counter(sub["pair_origin"]).items()},
            "target_has_negation": int(sub["has_negation"].sum()),
            "input_has_negation": int(sub["input_has_negation"].sum()),
            "has_quantity": int(sub["has_quantity"].sum()),
        }

    # Build next-word prediction splits from ALL clean AAC utterances
    nw_splits = create_next_word_pairs(aac_df)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            g1 = set(nw_splits[s1]["group_id"])
            g2 = set(nw_splits[s2]["group_id"])
            assert len(g1 & g2) == 0, f"Next-word group leakage between {s1} and {s2}"

    nw_counts = {}
    for sp, fname in [("train", "next_word_train"), ("validation", "next_word_val"), ("test", "next_word_test")]:
        nw_splits[sp].to_csv(PROCESSED_DIR / f"{fname}.csv", index=False)
        nw_counts[sp] = len(nw_splits[sp])

    # Verify zero cross-task group leakage between next_word_train and val/test pairs
    nw_train_groups = set(nw_splits["train"]["group_id"])
    val_test_aac_groups = set(
        all_pairs[(all_pairs["split"].isin(["validation", "test"])) & (all_pairs["source"] == "aac_conversations")]["group_id"]
    )
    assert len(nw_train_groups & val_test_aac_groups) == 0, "Cross-task AAC group leakage!"

    # Save 30 reviewed training pairs
    write_review_30(all_pairs[all_pairs["split"] == "train"], DOCS_DIR / "review_30_pairs.md")

    summary = {
        "split_ratio": "70/15/15 (Proposal Table 4.1; grouped by conversation/concept_set + norm_target)",
        "seed": SEED,
        "total_sentence_pairs": len(all_pairs),
        "sentence_pairs": pair_counts,
        "next_word_pairs": nw_counts,
        "leakage_checks": {
            "sentence_group_overlap": 0,
            "sentence_norm_target_overlap": 0,
            "next_word_group_overlap": 0,
            "cross_task_aac_group_overlap": 0,
        },
        "aac_negation_input_retention_pct": round(
            100.0
            * all_pairs[(all_pairs["source"] == "aac_conversations") & (all_pairs["has_negation"])]["input_has_negation"].mean(),
            1,
        ),
    }
    summary_path = PROCESSED_DIR / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== GROUPED SPLITS COMPLETE (ZERO LEAKAGE VERIFIED) ===")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved review file: {DOCS_DIR / 'review_30_pairs.md'}")


if __name__ == "__main__":
    main()
