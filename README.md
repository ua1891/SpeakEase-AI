# SpeakEase AI

**AI Predictive Communication Assistant for People with Disabilities**
BSCS Semester 4 AI Lab Project | Submitted by **Hafiz Usman Ashfaq (`2025(S)-CS-83`)** | Supervised by **Miss Nimra Akram**

> **Research Prototype Notice:** SpeakEase AI is an English-only student research prototype built on synthetic public datasets (**AAC Conversations**, CC BY 4.0; **CommonGen**, MIT). It is **not** a clinically validated assistive device.

## Project Scope
- **Core features (4-week plan):**
  1. Next-word prediction (trigram backoff baseline in Week 1; PyTorch LSTM in Week 2)
  2. Keyword & prefix-to-sentence expansion (keyword-overlap retrieval baseline in Week 1; fine-tuned T5-Small in Week 2)
  3. Accessible React + FastAPI web interface with 12–16 labelled symbol buttons, quick phrases, editing, and **confirmed-only** browser speech (Week 3)
  4. Held-out evaluation, action-saving trials, automated tests, and final report/demo (Week 4)
- **Out of scope:** Login/database, eye tracking, Roman Urdu/multilingual support, advanced personalization, or clinical deployment claims.

## Repository Structure
```text
SpeakEase-AI/
├── backend/
│   └── main.py                         # FastAPI /health skeleton (Week 3 adds inference routes)
├── data/
│   ├── raw/                            # Ignored by git (local HF datasets: aac, commongen)
│   └── processed/                      # Clean CSVs, 70/15/15 JSONL/CSV splits, next-word splits
├── docs/
│   ├── dataset_card.md                 # Provenance, licences, leakage & quality findings
│   ├── evaluation_rubric.md            # Metrics & manual meaning-preservation rubric
│   ├── pytorch_basics_notes.md         # Week 1 Day 2 concept notes
│   ├── aac_50_review_sample.csv        # 50 reviewed clean English AAC examples
│   └── review_30_pairs.md              # 30 reviewed training task pairs
├── evaluation/
│   ├── day2_pytorch_lr_comparison.png  # Day 2 learning rate comparison plot
│   ├── day2_pytorch_summary.json       # Day 2 logged metrics
│   ├── raw_data_audit.json             # Raw dataset quality & leakage audit
│   ├── cleaning_report.json            # Cleaning drop reasons & counts
│   ├── week1_baseline_results.json/csv # Validation baseline metrics
│   ├── week1_demo_outputs.json         # Week 1 sample input/output demo log
│   └── frozen_test_prompts.json/csv    # 50 frozen held-out test prompts (for Week 4 ONLY)
├── notebooks/
│   ├── 01_pytorch_basics.ipynb         # Day 2 PyTorch basics
│   ├── 02_inspect_and_clean_aac.ipynb  # Day 3 dataset inspection & cleaning
│   └── 02b_splits_and_baselines.ipynb  # Days 4–5 grouped splits, baselines & demo
├── src/
│   ├── pytorch_basics.py               # Runnable Day 2 script
│   ├── inspect_raw.py                  # Raw dataset quality & leakage audit
│   ├── clean_data.py                   # Cleaning pipeline for AAC + CommonGen
│   ├── build_splits.py                 # 70/15/15 group-disjoint splits & pair builder
│   ├── baselines.py                    # Trigram backoff + keyword-overlap retrieval
│   └── week1_demo.py                   # Week 1 CLI demo
└── tests/
    └── test_week1.py                   # Automated pytest checks for Week 1 deliverables
```

## Setup & Reproducibility (Windows PowerShell)
```powershell
# Activate existing virtual environment
.\.venv\Scripts\Activate.ps1

# Day 2 — PyTorch basics & learning rate experiment
python src/pytorch_basics.py

# Day 3 — Audit and clean datasets
python src/inspect_raw.py
python src/clean_data.py

# Day 4 — Build 70/15/15 group-disjoint splits & 9,997 sentence pairs
python src/build_splits.py

# Day 5 — Evaluate baselines (validation only), freeze 50 test prompts, run demo
python src/baselines.py
python src/week1_demo.py

# Run FastAPI health endpoint skeleton
python -m uvicorn backend.main:app --reload

# Run automated Week 1 tests
pytest -v
```

## Week 1 Summary & Measured Results (Validation Split Only)

- **Clean English AAC corpus:** `12,005` utterances (`2,142` conversation groups; `512` meta-descriptions removed; `591` exact duplicates removed)
- **Clean CommonGen corpus:** `29,763` unique concept sets (1 sentence per concept set)
- **Grouped sentence-generation pairs:** `9,997` total (`6,997` train / `1,500` val / `1,500` test), **zero leakage verified** across `group_id` and `norm_target`
- **Next-word prediction pairs:** `46,009` train / `10,231` val / `10,348` test
- **Frozen held-out test prompts:** `50` prompts saved to `evaluation/frozen_test_prompts.csv` (untouched until Week 4)

### Baseline Validation Metrics

| Task | Model | Primary Metric | Value | Median Latency |
|---|---|---|---:|---:|
| Next-word prediction | Trigram backoff N-gram | Top-1 / Top-3 accuracy | **17.01% / 29.44%** | `0.009 ms` |
| Sentence expansion | Keyword-overlap retrieval | Best-of-3 ROUGE-L F1 | **0.3981** | `0.828 ms` |
| Sentence expansion | Keyword-overlap retrieval | Best-of-3 keyword recall | **0.5781** | `0.828 ms` |
| Sentence expansion | Keyword-overlap retrieval | Lexical negation match* | **100.0%** (168 cases) | `0.828 ms` |

*\*Honest error note:* Lexical negation matching is high because the retriever boosts sentences containing any negation word, **not** because meaning is preserved — e.g., for `"no coffee"`, it returns `"Black coffee with no sugar please."` and `"Owls can't even make coffee."`. This clearly motivates fine-tuning **T5-Small** in Week 2!

## Weekly Progress
- [x] **Week 1:** Foundations, dataset audit/cleaning, 70/15/15 group-disjoint splits, baselines, frozen prompts, tests
- [ ] **Week 2:** PyTorch LSTM next-word model + T5-Small fine-tuning + `predict.py` inference engine
- [ ] **Week 3:** FastAPI inference API + React/Vite UI + 12–16 symbols + confirmed SpeechSynthesis
- [ ] **Week 4:** Held-out evaluation, action-saving trials, automated QA, report & final demo
