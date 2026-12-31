# Dataset Card & Provenance — SpeakEase AI

## Sources & Licensing

| Dataset | Role | Licence | Source | Notes |
|---|---|---|---|---|
| **AAC Conversations** (Will Wade, 2024) | Primary everyday English AAC utterances & telegraphic inputs | **CC BY 4.0** | https://huggingface.co/datasets/willwade/AACConversations | Synthetic multi-language conversations; English subset (`en*`) only. |
| **CommonGen** (AllenAI, Lin et al. 2020) | Secondary concept-to-sentence examples | **MIT** | https://huggingface.co/datasets/allenai/common_gen | Labeled `train` + `validation` splits only (official HF `test` has blank targets). |

> **Attribution:** This research prototype uses **AAC Conversations** (`willwade/AACConversations`, CC BY 4.0) and **CommonGen** (`allenai/common_gen`, MIT). All AAC Conversations examples are **synthetic**; results do **not** establish real-world clinical efficacy.

---

## Raw Schema & Audit Findings (`src/inspect_raw.py`)

### 1. AAC Conversations (`data/raw/aac`)
- Raw rows: **86,024** (`train`: 68,819, `test`: 17,205)
- English (`en*`) rows combined: **13,820**
  - `en-GB`: 2,947 | `en-AU`: 2,032 | `en-NZ`: 2,003 | `en-ZA`: 1,961 | `en-CA`: 1,946 | `en-US`: 1,940 | `en`: 991
- Key columns: `conversation_id`, `turn_number`, `language_code`, `scene`, `speaker`, `utterance`, `utterance_intended`, `fully_corrected`, `batch_id`, `model` (plus simulated noisy typing variants excluded from our clean target corpus).
- **Critical Leakage Finding:** Raw `train` and `test` splits share **1,653 / 1,653 (100%)** composite `(batch_id, language_code, conversation_id)` keys. Therefore, we **discard the upstream split** and re-split from scratch by conversation group + normalized target text.
- **Critical Quality Finding:** **512** `fully_corrected` / `utterance_intended` entries (~3.7%) are third-person meta-descriptions (e.g., *"Expressing positive feeling."*, *"Saying the news reports that roads are busy."*, *"Requesting a dish that reflects the AAC user's cultural identity."*) rather than speakable first-person sentences. We filter those out during cleaning.

### 2. CommonGen (`data/raw/commongen`)
- Raw rows: `train`: 67,389 | `validation`: 4,018 | `test`: 1,497 (all `test` targets are **empty**, so `test` is skipped).
- Key columns: `concept_set_idx`, `concepts`, `target`.
- **Critical Leakage Finding:** `concept_set_idx` restarts per HF split (**993** overlapping IDs between raw `train` and `validation`). Therefore, we group strictly by canonical sorted concept set (`"cg__" + "|".join(sorted(set(concepts)))`).

---

## Cleaning Summary (`src/clean_data.py`)

### AAC English Clean (`data/processed/aac_english_clean.csv`)
- **Clean rows retained:** **12,005** across **2,142** unique conversation groups
  - Authentic telegraphic pairs (`raw_utterance` shorter than `target_text`): **1,190**
  - Contains negation: **1,076**
  - Contains quantity/number: **1,789**
  - Questions: **981**
- **Drop breakdown:**
  - Empty target: `0`
  - Meta-description target: `512`
  - PII / URL / phone pattern: `0`
  - Low ASCII ratio (< 0.95): `2`
  - Word count outside `[3, 24]`: `710`
  - Exact normalized duplicates: `591`
- Unicode smart quotes/apostrophes/dashes normalized to ASCII.
- 50 reviewed examples saved to [aac_50_review_sample.csv](aac_50_review_sample.csv).

### CommonGen Clean (`data/processed/commongen_clean.csv`)
- **Clean rows retained (1 shortest crisp sentence per unique concept set):** **29,763**
- Drop breakdown:
  - Empty target or <3 concepts: `0`
  - PII / URL: `0`
  - Low ASCII ratio: `0`
  - Word count outside `[4, 24]`: `45`
  - Duplicate targets & extra references per concept set: `41,599`

---

## Grouped Splits & Task Pairs (`src/build_splits.py`)

- **Split ratio:** **70% train / 15% validation / 15% test** (`seed=42`), following **Proposal Table 4.1**. *(Note: The 4-week training plan spreadsheet mentions 80/10/10 as an alternative; 70/15/15 matches the submitted proposal and provides larger held-out validation/test sets.)*
- **Leakage prevention:** Union-Find groups rows sharing either `group_id` OR `norm_target` **before** generating any keyword/prefix/next-word pairs.
- **Verified overlaps:** `0` sentence group overlap, `0` sentence target overlap, `0` next-word group overlap, `0` cross-task AAC group overlap.

### Sentence-Generation Dataset (Total: **9,997** pairs)

| Split | Total | AAC Conversations | CommonGen | `expand_keywords` | `complete_prefix` | Input Has Negation | Has Quantity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 6,997 | 5,597 | 1,400 | 6,150 | 847 | 675 | 1,352 |
| Validation | 1,500 | 1,200 | 300 | 1,312 | 188 | 168 | 318 |
| Test (held out) | 1,500 | 1,200 | 300 | 1,311 | 189 | 131 | 316 |

- **AAC pair origins (Train):** `aac_extracted_kw`: 4,040 | `aac_telegraphic`: 710 | `aac_prefix`: 847 | `commongen_concepts`: 1,400.
- **Negation retention in AAC inputs:** **90.3%** (the remaining ~9.7% are `complete_prefix` prompts truncated before a negation appearing later in the sentence).
- 30 inspected training pairs saved to [review_30_pairs.md](review_30_pairs.md).

### Next-Word Prediction Dataset (All Clean AAC Utterances)

| Split | Prefix → Next-Word Pairs |
|---|---:|
| Train | 46,009 |
| Validation | 10,231 |
| Test (held out) | 10,348 |

---

## Known Limitations (Honest Notes)
1. AAC Conversations is **LLM-generated synthetic data**, not real recordings from AAC users; some utterances reflect role-play dialogue scenarios (e.g., cafes, clinics, festivals) rather than core urgent requests.
2. CommonGen targets are short **caption-style phrases** (sometimes lowercase and missing trailing punctuation), which is helpful for combining concepts but slightly different in register from polite AAC sentences.
3. Exact normalized deduplication prevents identical duplicates across splits, though synthetic conversations may still contain topically similar everyday phrases.
4. No real personal user inputs are stored or logged anywhere in this repository.
