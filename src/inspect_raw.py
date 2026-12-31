"""Day 3 — Raw dataset schema, language, leakage, and quality audit (fast pandas version)."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from datasets import load_from_disk

PROJECT_ROOT = Path(__file__).resolve().parents[1]

META_DESC_RE = re.compile(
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


def main() -> None:
    aac_raw = load_from_disk(str(PROJECT_ROOT / "data" / "raw" / "aac"))
    cg_raw = load_from_disk(str(PROJECT_ROOT / "data" / "raw" / "commongen"))

    keep_cols = [
        "conversation_id", "turn_number", "language_code", "scene",
        "speaker", "utterance", "utterance_intended", "fully_corrected",
        "minimally_corrected", "batch_id", "model",
    ]
    tr_df = aac_raw["train"].select_columns(keep_cols).to_pandas()
    tr_df["raw_split"] = "train"
    te_df = aac_raw["test"].select_columns(keep_cols).to_pandas()
    te_df["raw_split"] = "test"
    aac_df = pd.concat([tr_df, te_df], ignore_index=True)

    print("=== AAC RAW SPLITS ===")
    print(f"  train: {len(tr_df):,} rows | test: {len(te_df):,} rows | total: {len(aac_df):,} rows")

    en_df = aac_df[aac_df["language_code"].fillna("").str.lower().str.startswith("en")].copy()
    print(f"\nTotal en* rows: {len(en_df):,}")
    lang_counts = en_df["language_code"].value_counts().to_dict()
    print("en* language codes:", lang_counts)

    en_df["comp_key"] = (
        en_df["batch_id"].astype(str) + "__" +
        en_df["language_code"].astype(str) + "__" +
        en_df["conversation_id"].astype(str)
    )
    print(f"Unique (batch_id, language_code, conversation_id): {en_df['comp_key'].nunique():,}")

    tr_keys = set(en_df[en_df["raw_split"] == "train"]["comp_key"])
    te_keys = set(en_df[en_df["raw_split"] == "test"]["comp_key"])
    print(f"Composite conv key overlap (raw train vs raw test): {len(tr_keys & te_keys)} / {len(te_keys)}")

    en_df["fc_text"] = en_df["fully_corrected"].fillna("").astype(str).str.strip()
    en_df["int_text"] = en_df["utterance_intended"].fillna("").astype(str).str.strip()
    en_df["u_text"] = en_df["utterance"].fillna("").astype(str).str.strip()
    en_df["target_raw"] = en_df["fc_text"].where(en_df["fc_text"] != "", en_df["int_text"])

    is_empty = en_df["target_raw"] == ""
    is_meta_fc = en_df["target_raw"].str.match(META_DESC_RE)
    is_meta_u = en_df["u_text"].str.match(META_DESC_RE)

    print(
        f"\nfully_corrected/intended: empty={int(is_empty.sum())}, "
        f"meta_desc={int(is_meta_fc.sum()):,} ({100*is_meta_fc.mean():.1f}%), "
        f"non_meta={int((~is_empty & ~is_meta_fc).sum()):,} ({100*(~is_empty & ~is_meta_fc).mean():.1f}%)"
    )
    print(f"utterance: meta_desc={int(is_meta_u.sum()):,} ({100*is_meta_u.mean():.1f}%)")

    meta_first = Counter(
        s.split()[0].lower().strip(".,!?\"'")
        for s in en_df.loc[is_meta_fc, "target_raw"] if s.split()
    )
    non_meta_first = Counter(
        s.split()[0].lower().strip(".,!?\"'")
        for s in en_df.loc[~is_empty & ~is_meta_fc, "target_raw"] if s.split()
    )
    print("Top meta first words:", meta_first.most_common(15))
    print("Top non-meta first words:", non_meta_first.most_common(25))

    # How many rows have speakable non-meta target vs clean utterance?
    non_meta = en_df[~is_empty & ~is_meta_fc].copy()
    non_meta["target_wc"] = non_meta["target_raw"].str.split().str.len()
    print(f"Non-meta target word count (3..22 words): {int(((non_meta['target_wc'] >= 3) & (non_meta['target_wc'] <= 22)).sum()):,}")
    print(f"Unique lower non-meta targets: {non_meta['target_raw'].str.lower().nunique():,}")

    # Check if utterance itself is often telegraphic/keyword-like while target is complete
    print("\n15 sample non-meta rows (u -> target_raw):")
    sample_nm = non_meta[(non_meta["target_wc"] >= 4) & (non_meta["target_wc"] <= 18)].head(15)
    for _, row in sample_nm.iterrows():
        print(f"  [{row['language_code']}] u={row['u_text']!r}  ->  fc={row['target_raw']!r}")

    print("\n10 sample rows where target_raw IS meta_desc (showing why filtering matters):")
    sample_m = en_df[is_meta_fc].head(10)
    for _, row in sample_m.iterrows():
        print(f"  [{row['language_code']}] u={row['u_text']!r}  ->  fc={row['target_raw']!r}")

    # Check speakers
    print("\nTop speakers in en*:", en_df["speaker"].value_counts().head(15).to_dict())

    # Check CommonGen
    print("\n=== COMMONGEN RAW SPLITS ===")
    cg_counts = {}
    for split in cg_raw.keys():
        df_s = cg_raw[split].to_pandas()
        nonempty = int((df_s["target"].fillna("").str.strip() != "").sum())
        uniq = int(df_s["concept_set_idx"].nunique())
        cg_counts[split] = len(df_s)
        print(f"  {split}: {len(df_s):,} rows | non-empty targets: {nonempty:,} | unique concept sets: {uniq:,}")

    cg_tr_sets = set(cg_raw["train"]["concept_set_idx"])
    cg_va_sets = set(cg_raw["validation"]["concept_set_idx"])
    print(f"  CG train/val concept_set_idx overlap: {len(cg_tr_sets & cg_va_sets)}")

    summary = {
        "aac_raw_train_rows": len(tr_df),
        "aac_raw_test_rows": len(te_df),
        "aac_en_total_rows": len(en_df),
        "aac_en_lang_counts": {str(k): int(v) for k, v in lang_counts.items()},
        "aac_en_unique_composite_convs": int(en_df["comp_key"].nunique()),
        "aac_en_raw_train_test_composite_overlap": len(tr_keys & te_keys),
        "aac_en_empty_fc": int(is_empty.sum()),
        "aac_en_meta_desc_fc": int(is_meta_fc.sum()),
        "aac_en_non_meta_fc": int((~is_empty & ~is_meta_fc).sum()),
        "aac_en_meta_desc_u": int(is_meta_u.sum()),
        "commongen_raw_splits": cg_counts,
        "commongen_train_val_overlap": len(cg_tr_sets & cg_va_sets),
    }
    out = PROJECT_ROOT / "evaluation" / "raw_data_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved audit to: {out}")


if __name__ == "__main__":
    main()
