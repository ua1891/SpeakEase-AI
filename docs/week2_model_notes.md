# Week 2 Model Notes — LSTM Next-Word Model & T5-Small Setup

## 1. Day 6–7: PyTorch LSTM Next-Word Model (`models/lstm/`)

- **Architecture:** `Embedding(3717, 128, pad=0) -> LSTM(128, 128) -> Dropout(0.2) -> Linear(128, 3717)` (Proposal Table 4.2)
- **Vocabulary:** Built strictly from `next_word_train.csv` (`min_freq=2`, `3,717` tokens; `3.89%` OOV targets on validation).
- **Padding:** Left-padded to `max_len=6` so timestep `-1` always represents the most recent word.
- **Training:** `Adam(lr=0.001)`, `batch_size=64`, gradient clipping `1.0`, `8` epochs on CPU (`170.3s` total).
- **Best checkpoint:** Epoch `6` (`val_loss=4.9485`). Epochs 7–8 showed classic mild overfitting (`train_loss` dropped `4.19 -> 3.77` while `val_loss` rose `4.95 -> 4.97`).

### Validation Comparison (Exact Same 10,231 Examples)

| Model | Top-1 Accuracy | Top-3 Accuracy | Median Latency (CPU) | p95 Latency (CPU) |
|---|---:|---:|---:|---:|
| Trigram backoff N-gram (Week 1) | 17.01% | **29.44%** | **0.0091 ms** | **0.0269 ms** |
| PyTorch LSTM-128 (best epoch 6) | **17.14%** | 28.22% | 0.940 ms | 1.664 ms |
| **Delta (LSTM − N-gram)** | **+0.13 pp** | −1.22 pp | +0.931 ms | +1.637 ms |

> **Honest takeaway:** With ~46k next-word pairs and 3.89% OOV words, a small LSTM trained from scratch slightly edges out trigram counting on Top-1 (`+0.13 pp`) while slightly trailing on Top-3 (`−1.22 pp`, though epoch 8 reached `28.85%`) and running ~100× slower. Both remain available in `src/predict.py`, and Week 4 will compare them again on the untouched held-out `test` split.

---

## 2. Day 8–9: T5-Small (`google-t5/t5-small`) Sentence Expansion

- **Tokenization & masking verified locally** via `models/t5_pretrained/` (SentencePiece tokenizer, `pad_token_id=0`, `eos_token_id=1`, padding labels masked to `-100`). Results logged in `evaluation/day8_t5_tokenization_check.json`.
- **Why local weight download was paused:**
  - Measured Hugging Face CDN speed on this network: **~67 KB/s** (~1 hour for `230.8 MB` `model.safetensors`), and the `hf_xet` downloader stalled.
  - This laptop also has **8.08 GB RAM (~0.89 GB free)** and **CPU-only PyTorch (`CUDA: False`)**, so full T5-Small training locally is slow and memory-constrained.
- **Recommended path (3–5 minutes total):**
  1. Open [04_colab_t5_full_training.ipynb](../notebooks/04_colab_t5_full_training.ipynb) in **Google Colab** (`Runtime -> T4 GPU`).
  2. Run `python src/train_t5.py --mode full` (trains on all **6,997** clean pairs, 3 epochs, batch 8, `AdamW lr=2e-4`).
  3. Download `t5_small_aac_full.zip` and extract `models/t5_small_aac/` into this repository.
- **Alternative local path (when on faster Wi-Fi):**
  ```powershell
  curl.exe -L --retry 5 -C - -o models\t5_pretrained\model.safetensors https://huggingface.co/google-t5/t5-small/resolve/main/model.safetensors
  python src/train_t5.py --mode smoke
  python src/train_t5.py --mode cpu
  ```
  `src/train_t5.py` automatically detects `models/t5_pretrained/model.safetensors` when present!

---

## 3. Day 10: Unified Prediction Engine (`src/predict.py`)

- Loads `models/lstm/` and (once placed) `models/t5_small_aac/` **once** at startup.
- Enforces `MAX_INPUT_CHARS=120`, handles blank/whitespace inputs safely, deduplicates outputs, and never logs raw user inputs.
- Automatically falls back to Week 1 baselines (`trigram_backoff_fallback` / `keyword_retrieval_fallback`) whenever a neural checkpoint is unavailable.
- CLI demo output saved to `evaluation/week2_demo_outputs.json`.
