"""Day 3 — Clean AAC Conversations (English) and CommonGen datasets.

Outputs:
- data/processed/aac_english_clean.csv
- data/processed/commongen_clean.csv
- docs/aac_50_review_sample.csv
- evaluation/cleaning_report.json

Key quality safeguards discovered during raw inspection:
1. AAC raw train/test splits share 100% of composite conversation IDs, so we
   combine both splits first and build group-disjoint splits in Day 4.
2. ~3.6% of AAC `fully_corrected` / `utterance_intended` entries are third-person
   meta-descriptions ("Expressing positive feeling.", "Saying the news...").
   We filter those out so the model only learns speakable first-person English.
3. Smart quotes/apostrophes are normalized to ASCII so tokenization, negation
   detection, and n-gram counts stay consistent.
4. CommonGen's official HF `test` split has blank targets, so we only keep
   `train` + `validation` and group by canonical concept set (not raw idx).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from datasets import load_from_disk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DOCS_DIR = PROJECT_ROOT / "docs"
EVAL_DIR = PROJECT_ROOT / "evaluation"

# Meta-description filter (third-person action labels instead of speakable text)
META_START_RE = re.compile(
    r"^(saying|expressing|acknowledging|greeting|asking|showing|requesting|"
    r"confirming|thanking|agreeing|disagreeing|responding|telling|explaining|"
    r"mentioning|sharing|offering|suggesting|checking|informing|clarifying|"
    r"apologizing|refusing|declining|answering|commenting|noting|wishing|"
    r"reminding|reporting|advising|complimenting|describing|inquiring|replying|"
    r"reassuring|warning|encouraging|accepting|repeating|giving|indicating|"
    r"stating|emphasizing|reiterating|summarizing|politely|warmly|"
    r"enthusiastically|briefly|calmly|gently|casually|kindly|playfully|joking|"
    r"teasing|pointing|referring|admitting|denying|wondering|hoping|feeling|"
    r"complaining|congratulating|inviting|welcoming|introducing|bidding|"
    r"exclaiming|reacting|supporting|validating|empathizing|sympathizing|"
    r"reminiscing|reflecting|planning|deciding|preferring|choosing|liking|"
    r"loving|missing|needing|wanting|promising|urging|begging|pleading|"
    r"insisting|interrupting|correcting|updating|signaling|prompting|"
    r"initiating|closing|ending|starting|continuing|pausing|switching|"
    r"changing|following|building|adding|recalling|concluding|opening|"
    r"appreciating|respecting|understanding|recognizing|highlighting|"
    r"referencing|recounting|extending|sending|passing|seeking|"
    r"proposing|recommending|comparing|contrasting|observing|identifying|"
    r"voicing|conveying|communicating|signifying|demonstrating|illustrating)\b",
    re.IGNORECASE,
)
META_PHRASE_RE = re.compile(
    r"(^i am (expressing|stating|acknowledging|asking|saying|indicating|sharing|describing|showing)\b"
    r"|\bthe aac user\b|\baac user's\b|\bthe speaker\b)",
    re.IGNORECASE,
)

# Sensitive / PII patterns
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
PHONE_RE = re.compile(r"(\+?\d[\d\s\-().]{7,}\d)")

# Allow standard English letters, digits, basic punctuation, and whitespace
ALLOWED_ASCII_RATIO_MIN = 0.95
WORD_RE = re.compile(r"[A-Za-z0-9']+")

NEGATION_WORDS = {
    "no", "not", "never", "none", "nothing", "nobody", "neither", "nowhere",
    "without", "don't", "doesn't", "didn't", "can't", "cannot", "won't",
    "wouldn't", "couldn't", "shouldn't", "isn't", "aren't", "wasn't", "weren't",
    "haven't", "hasn't", "hadn't", "ain't",
}
QUANTITY_WORDS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "half", "quarter", "dozen", "pair", "couple", "few", "several", "many", "much",
    "more", "less", "little", "lot", "lots", "both", "all", "every", "some", "any",
    "first", "second", "third", "twice", "once",
}


def normalize_text(text: str | None) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = str(text)
    s = (
        s.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", " - ")
        .replace("\u2026", "...")
        .replace("\u00a0", " ")
    )
    s = re.sub(r"\s+", " ", s).strip()
    # Remove stray outer quotes if balanced
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1].strip()
    return s


def ascii_ratio(text: str) -> float:
    if not text:
        return 0.0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    return ascii_chars / len(text)


def norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9']+", " ", text.lower()).strip()


def has_pii(text: str) -> bool:
    return bool(EMAIL_RE.search(text) or URL_RE.search(text) or PHONE_RE.search(text))


def has_negation(text: str) -> bool:
    toks = set(WORD_RE.findall(text.lower()))
    return bool(toks & NEGATION_WORDS)


def has_quantity(text: str) -> bool:
    if re.search(r"\b\d+\b", text):
        return True
    toks = set(WORD_RE.findall(text.lower()))
    return bool(toks & QUANTITY_WORDS)


def clean_aac() -> tuple[pd.DataFrame, dict]:
    aac_raw = load_from_disk(str(PROJECT_ROOT / "data" / "raw" / "aac"))
    cols = [
        "conversation_id", "turn_number", "language_code", "scene",
        "speaker", "utterance", "utterance_intended", "fully_corrected",
        "minimally_corrected", "batch_id", "model",
    ]
    tr = aac_raw["train"].select_columns(cols).to_pandas()
    tr["raw_split"] = "train"
    te = aac_raw["test"].select_columns(cols).to_pandas()
    te["raw_split"] = "test"
    df = pd.concat([tr, te], ignore_index=True)

    stats = {"raw_total_rows": len(df)}

    # 1. English filter
    df = df[df["language_code"].fillna("").str.lower().str.startswith("en")].copy()
    stats["english_rows"] = len(df)

    # 2. Composite conversation group ID (fixes raw split ID reuse)
    df["group_id"] = (
        "aac__" + df["batch_id"].astype(str) + "__" +
        df["language_code"].astype(str) + "__" +
        df["conversation_id"].astype(str)
    )
    df["utterance_clean"] = df["utterance"].map(normalize_text)
    df["fc_clean"] = df["fully_corrected"].map(normalize_text)
    df["intended_clean"] = df["utterance_intended"].map(normalize_text)
    df["target_text"] = df["fc_clean"].where(df["fc_clean"] != "", df["intended_clean"])
    df["scene_clean"] = df["scene"].map(normalize_text)

    # 3. Quality filters (track drop reasons step by step)
    drops = {}

    mask_empty = df["target_text"] == ""
    drops["empty_target"] = int(mask_empty.sum())
    df = df[~mask_empty]

    mask_meta = df["target_text"].str.match(META_START_RE) | df["target_text"].str.contains(META_PHRASE_RE)
    drops["meta_description_target"] = int(mask_meta.sum())
    df = df[~mask_meta]

    mask_pii = df["target_text"].map(has_pii) | df["utterance_clean"].map(has_pii)
    drops["pii_or_url"] = int(mask_pii.sum())
    df = df[~mask_pii]

    mask_non_ascii = df["target_text"].map(ascii_ratio) < ALLOWED_ASCII_RATIO_MIN
    drops["low_ascii_ratio"] = int(mask_non_ascii.sum())
    df = df[~mask_non_ascii]

    df["word_count"] = df["target_text"].map(lambda s: len(WORD_RE.findall(s)))
    mask_len = (df["word_count"] < 3) | (df["word_count"] > 24)
    drops["word_count_out_of_range"] = int(mask_len.sum())
    df = df[~mask_len]

    # Drop utterance meta-descriptions (clear utterance field if utterance itself is meta)
    mask_u_meta = df["utterance_clean"].str.match(META_START_RE) | df["utterance_clean"].str.contains(META_PHRASE_RE)
    df.loc[mask_u_meta, "utterance_clean"] = ""
    stats["utterance_meta_cleared"] = int(mask_u_meta.sum())

    # 4. Exact normalized duplicate removal (prefer rows with non-empty shorter telegraphic utterance)
    df["norm_target"] = df["target_text"].map(norm_key)
    df["u_word_count"] = df["utterance_clean"].map(lambda s: len(WORD_RE.findall(s)))
    df["is_telegraphic"] = (
        (df["u_word_count"] >= 2)
        & (df["u_word_count"] < df["word_count"])
        & (df["utterance_clean"].str.lower() != df["target_text"].str.lower())
    )
    df = df.sort_values(
        by=["is_telegraphic", "word_count", "language_code"],
        ascending=[False, True, True],
    )
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["norm_target"], keep="first").copy()
    drops["exact_normalized_duplicates"] = before_dedup - len(df)

    # 5. Annotate properties
    df["has_negation"] = df["target_text"].map(has_negation)
    df["has_quantity"] = df["target_text"].map(has_quantity)
    df["is_question"] = df["target_text"].str.endswith("?")
    df["source"] = "aac_conversations"

    keep_out = [
        "source", "group_id", "conversation_id", "turn_number", "language_code",
        "speaker", "scene_clean", "utterance_clean", "target_text", "norm_target",
        "word_count", "u_word_count", "is_telegraphic", "has_negation",
        "has_quantity", "is_question", "raw_split",
    ]
    out_df = df[keep_out].rename(
        columns={"scene_clean": "scene", "utterance_clean": "raw_utterance"}
    ).reset_index(drop=True)

    stats["drops"] = drops
    stats["clean_rows"] = len(out_df)
    stats["unique_groups"] = int(out_df["group_id"].nunique())
    stats["telegraphic_rows"] = int(out_df["is_telegraphic"].sum())
    stats["negation_rows"] = int(out_df["has_negation"].sum())
    stats["quantity_rows"] = int(out_df["has_quantity"].sum())
    stats["question_rows"] = int(out_df["is_question"].sum())
    stats["language_breakdown"] = {str(k): int(v) for k, v in out_df["language_code"].value_counts().items()}
    return out_df, stats


def clean_commongen() -> tuple[pd.DataFrame, dict]:
    cg_raw = load_from_disk(str(PROJECT_ROOT / "data" / "raw" / "commongen"))
    tr = cg_raw["train"].to_pandas()
    tr["raw_split"] = "train"
    va = cg_raw["validation"].to_pandas()
    va["raw_split"] = "validation"
    df = pd.concat([tr, va], ignore_index=True)

    stats = {"raw_labeled_rows": len(df), "skipped_blank_test_rows": len(cg_raw["test"])}

    df["target_text"] = df["target"].map(normalize_text)
    df["concepts_norm"] = df["concepts"].map(
        lambda cs: [re.sub(r"\s+", " ", str(c).strip().lower()) for c in cs if str(c).strip()]
    )
    df["concepts_sorted"] = df["concepts_norm"].map(lambda cs: "|".join(sorted(set(cs))))
    df["keywords_text"] = df["concepts_norm"].map(lambda cs: " ".join(cs))
    df["group_id"] = "cg__" + df["concepts_sorted"]
    df["norm_target"] = df["target_text"].map(norm_key)
    df["word_count"] = df["target_text"].map(lambda s: len(WORD_RE.findall(s)))

    drops = {}
    mask_bad = (df["target_text"] == "") | (df["concepts_norm"].str.len() < 3)
    drops["empty_or_few_concepts"] = int(mask_bad.sum())
    df = df[~mask_bad]

    mask_pii = df["target_text"].map(has_pii)
    drops["pii_or_url"] = int(mask_pii.sum())
    df = df[~mask_pii]

    mask_ascii = df["target_text"].map(ascii_ratio) < ALLOWED_ASCII_RATIO_MIN
    drops["low_ascii_ratio"] = int(mask_ascii.sum())
    df = df[~mask_ascii]

    mask_len = (df["word_count"] < 4) | (df["word_count"] > 24)
    drops["word_count_out_of_range"] = int(mask_len.sum())
    df = df[~mask_len]

    before_dedup = len(df)
    # Keep 1 crisp sentence per canonical concept set so concept diversity stays high
    df = df.sort_values(by=["word_count", "norm_target"], ascending=[True, True])
    df = df.drop_duplicates(subset=["norm_target"], keep="first")
    df = df.drop_duplicates(subset=["group_id"], keep="first").copy()
    drops["duplicates_and_extra_refs_per_concept_set"] = before_dedup - len(df)

    df["has_negation"] = df["target_text"].map(has_negation)
    df["has_quantity"] = df["target_text"].map(has_quantity)
    df["is_question"] = df["target_text"].str.endswith("?")
    df["source"] = "commongen"

    out_df = df[[
        "source", "group_id", "keywords_text", "target_text", "norm_target",
        "word_count", "has_negation", "has_quantity", "is_question", "raw_split",
    ]].reset_index(drop=True)

    stats["drops"] = drops
    stats["clean_unique_concept_rows"] = len(out_df)
    stats["negation_rows"] = int(out_df["has_negation"].sum())
    stats["quantity_rows"] = int(out_df["has_quantity"].sum())
    return out_df, stats


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    aac_df, aac_stats = clean_aac()
    cg_df, cg_stats = clean_commongen()

    aac_path = PROCESSED_DIR / "aac_english_clean.csv"
    cg_path = PROCESSED_DIR / "commongen_clean.csv"
    aac_df.to_csv(aac_path, index=False)
    cg_df.to_csv(cg_path, index=False)

    # Save 50 reviewed examples (deterministic stratified sample across negation, quantity, telegraphic, general)
    parts = [
        aac_df[aac_df["has_negation"]].sample(n=min(12, int(aac_df["has_negation"].sum())), random_state=42),
        aac_df[aac_df["has_quantity"]].sample(n=min(10, int(aac_df["has_quantity"].sum())), random_state=42),
        aac_df[aac_df["is_telegraphic"]].sample(n=min(14, int(aac_df["is_telegraphic"].sum())), random_state=42),
        aac_df.sample(n=25, random_state=42),
    ]
    sample_50 = pd.concat(parts).drop_duplicates(subset=["norm_target"]).head(50)
    sample_path = DOCS_DIR / "aac_50_review_sample.csv"
    sample_50.to_csv(sample_path, index=False)

    report = {"aac": aac_stats, "commongen": cg_stats}
    report_path = EVAL_DIR / "cleaning_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== CLEANING COMPLETE ===")
    print(f"AAC English clean: {aac_stats['clean_rows']:,} rows ({aac_stats['unique_groups']:,} groups)")
    print(f"  telegraphic={aac_stats['telegraphic_rows']:,}, negation={aac_stats['negation_rows']:,}, quantity={aac_stats['quantity_rows']:,}, question={aac_stats['question_rows']:,}")
    print(f"  drops={aac_stats['drops']}")
    print(f"CommonGen clean (1 per concept set): {cg_stats['clean_unique_concept_rows']:,} rows")
    print(f"  drops={cg_stats['drops']}")
    print(f"Saved: {aac_path}")
    print(f"Saved: {cg_path}")
    print(f"Saved: {sample_path}")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
