# SpeakEase AI — Evaluation Metrics & Rubric (Week 1, Day 5)

> **Important Scope Note:** These metrics evaluate a student research prototype using synthetic public datasets and scripted trials. They do **not** establish clinical effectiveness or real-world accessibility validation.

## 1. Next-Word Prediction Metrics
Evaluated on the exact same held-out prefixes from `next_word_val.csv` (development) and `next_word_test.csv` (Week 4 final).

- **Top-1 Word Accuracy:** Percentage of prefixes where the true next word is ranked #1.
- **Top-3 Word Accuracy (Top-3 Hit):** Percentage of prefixes where the true next word appears anywhere in the top 3 predicted words.
- **Median / p95 Latency (ms):** Wall-clock inference time per query on CPU after warm-up.

## 2. Sentence Expansion Metrics
Evaluated on matched keyword/prefix prompts from `val_pairs` (development) and the frozen held-out test set (Week 4 final).

- **Automated Proxy Metrics (fast, reproducible):**
  - **Keyword Retention / Recall:** Fraction of non-punctuation input keywords present in the candidate sentence (with negation checked separately).
  - **Negation Preservation Rate:** On prompts containing negation (`no`, `not`, `never`, `don't`, `can't`, `won't`, etc.), fraction of cases where at least one of the top-3 candidates preserves the negation.
  - **ROUGE-L F1 (best of top-3):** Longest common subsequence overlap F1 between candidate sentences and the reference target sentence (matching Proposal Section 4.6).
- **Manual Meaning-Preservation Rubric (for the frozen 50 held-out prompts / 100 scenarios):**
  Score each prompt across its top-3 suggestions (`Pass = 1`, `Fail = 0`):
  - **Pass (1 — Intent Preserved):** At least one of the top-3 suggestions accurately expresses the user's core intent, keeps any **negation**, **quantity/number**, and **key entity** intact, and is grammatically understandable without changing meaning (minor wording/politeness differences allowed).
  - **Fail (0 — Intent Altered or Missing):** All 3 suggestions drop or flip negation (e.g., `no coffee` → `I want coffee`), drop key nouns/quantities (e.g., `two pillows` → `a pillow`), hallucinate conflicting facts, or are incoherent/unusable.
  - Target from Proposal: ≥ 70% top-3 intent-preserving sentence success.

## 3. Physical Action Savings (Week 4 Scripted Trials)
From Proposal Section 4.6 and the 4-Week Training Plan:

$$\text{Action Savings (\%)} = 100 \times \frac{\text{Manual Actions} - \text{Assisted Actions}}{\text{Manual Actions}}$$

- Count **every** physical action honestly:
  - Manual baseline: each character typed + spaces + punctuation + Backspace/corrections + **Speak** click.
  - AI-assisted: each character or symbol tap + **Generate** click + suggestion selection click + any edits/corrections + **Speak** click.
- Record zero and negative savings honestly (do not cherry-pick winning trials).
- Proposal target: ≥ 30% mean reduction in input actions on matched scripted tasks.

## 4. Latency
- **Median latency (ms)** and **p95 latency (ms)** measured on the same machine after warm-up, comparing:
  - N-gram baseline vs. LSTM (Week 2/4)
  - Keyword-overlap retrieval baseline vs. T5-Small (Week 2/4)

## 5. Frozen Test Prompts Discipline
- `evaluation/frozen_test_prompts.csv` and `.json` contain **50** held-out prompts sampled from the **test** split (`test_pairs.jsonl`).
- These prompts are **frozen on Week 1 Day 5**. Do **not** inspect them to tune cleaning rules, keyword extraction, n-grams, LSTM, or T5 hyperparameters.
- They are reserved strictly for Week 4 final manual + automated evaluation across matched methods.
