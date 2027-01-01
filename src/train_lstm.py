"""Day 7 — Train PyTorch LSTM next-word predictor and compare with N-gram baseline.

Saves:
- models/lstm/best_lstm.pt
- models/lstm/vocab.json
- models/lstm/config.json
- evaluation/day7_lstm_history.json
- evaluation/day7_lstm_loss.png
- evaluation/day7_lstm_vs_ngram.json

Evaluation discipline:
- Vocabulary built strictly from `next_word_train.csv`.
- Best checkpoint selected strictly by lowest VALIDATION loss.
- Top-1 / Top-3 word accuracy masks <pad> and <unk> logits and compares against
  the TRUE target strings on all 10,231 validation rows (apples-to-apples with
  Week 1's trigram backoff baseline).
- Test split remains completely untouched until Week 4.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.lstm_model import (
    PAD_ID,
    UNK_ID,
    NextWordDataset,
    NextWordLSTM,
    Vocabulary,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models" / "lstm"
EVAL_DIR = PROJECT_ROOT / "evaluation"

SEED = 42
MAX_LEN = 6
EMBED_DIM = 128
HIDDEN_DIM = 128
NUM_LAYERS = 1
DROPOUT = 0.2
BATCH_SIZE = 64
EPOCHS = 8
LR = 0.001
MIN_FREQ = 2
MAX_VOCAB = 8000


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[k]


@torch.no_grad()
def evaluate_loader(
    model: NextWordLSTM,
    loader: DataLoader,
    criterion: nn.Module,
    vocab: Vocabulary,
    raw_targets: list[str],
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total = 0
    top1 = 0
    top3 = 0
    offset = 0

    for xb, yb in loader:
        logits = model(xb)
        loss = criterion(logits, yb)
        bs = len(yb)
        total_loss += loss.item() * bs
        total += bs

        # Mask special tokens so <pad>/<unk> can never be predicted as real words
        masked = logits.clone()
        masked[:, PAD_ID] = float("-inf")
        masked[:, UNK_ID] = float("-inf")
        top3_ids = masked.topk(k=3, dim=1).indices.tolist()

        for i, ids in enumerate(top3_ids):
            preds = [vocab.decode_id(idx) for idx in ids]
            true_word = raw_targets[offset + i]
            if preds[0] == true_word:
                top1 += 1
            if true_word in preds:
                top3 += 1
        offset += bs

    return (
        total_loss / max(1, total),
        100.0 * top1 / max(1, total),
        100.0 * top3 / max(1, total),
    )


@torch.no_grad()
def benchmark_cpu_latency(
    model: NextWordLSTM,
    vocab: Vocabulary,
    sample_prefixes: list[str],
    max_len: int = MAX_LEN,
) -> tuple[float, float]:
    model.eval()
    # Warm-up
    for _ in range(5):
        x = torch.tensor([vocab.encode_prefix("i would like", max_len=max_len)], dtype=torch.long)
        _ = model(x)

    lats: list[float] = []
    for pref in sample_prefixes[:300]:
        t0 = time.perf_counter()
        x = torch.tensor([vocab.encode_prefix(pref, max_len=max_len)], dtype=torch.long)
        logits = model(x)
        logits[:, PAD_ID] = float("-inf")
        logits[:, UNK_ID] = float("-inf")
        _ = logits.topk(k=3, dim=1).indices[0].tolist()
        lats.append((time.perf_counter() - t0) * 1000.0)
    return round(percentile(lats, 50), 3), round(percentile(lats, 95), 3)


def main() -> None:
    torch.manual_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DIR / "next_word_train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "next_word_val.csv")

    train_prefs = train_df["prefix"].astype(str).tolist()
    train_targets = train_df["next_word"].astype(str).tolist()
    val_prefs = val_df["prefix"].astype(str).tolist()
    val_targets = val_df["next_word"].astype(str).tolist()

    # Build vocab STRICTLY from train split
    vocab = Vocabulary.build_from_train(
        train_prefs, train_targets, min_freq=MIN_FREQ, max_size=MAX_VOCAB
    )
    vocab_path = MODEL_DIR / "vocab.json"
    vocab.save(vocab_path)

    train_ds = NextWordDataset(train_prefs, train_targets, vocab, max_len=MAX_LEN)
    val_ds = NextWordDataset(val_prefs, val_targets, vocab, max_len=MAX_LEN)

    unk_val_pct = 100.0 * (val_ds.y == UNK_ID).float().mean().item()
    print(f"Vocab size (train-only): {len(vocab):,} | OOV targets in val: {unk_val_pct:.2f}%")
    print(f"Train pairs: {len(train_ds):,} | Val pairs: {len(val_ds):,}")

    # Day 6 one-batch shape sanity check
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    xb0, yb0 = next(iter(train_loader))

    model = NextWordLSTM(
        vocab_size=len(vocab),
        embedding_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    )
    with torch.no_grad():
        sample_logits = model(xb0)
    print(
        f"One-batch shape check -> x: {tuple(xb0.shape)}, y: {tuple(yb0.shape)}, "
        f"logits: {tuple(sample_logits.shape)}"
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_metrics = (0.0, 0.0)
    ckpt_path = MODEL_DIR / "best_lstm.pt"

    t_start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item() * len(yb)
            seen += len(yb)

        train_loss = running_loss / max(1, seen)
        val_loss, val_top1, val_top3 = evaluate_loader(
            model, val_loader, criterion, vocab, val_ds.raw_targets
        )
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_top1_pct": round(val_top1, 2),
            "val_top3_pct": round(val_top3, 2),
            "epoch_sec": round(ep_sec, 1),
        }
        history.append(row)
        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_metrics = (val_top1, val_top3)
            torch.save(model.state_dict(), ckpt_path)
            marker = "  *saved best*"
        print(
            f"Epoch {epoch:2d}/{EPOCHS} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} "
            f"| top1={val_top1:5.2f}% | top3={val_top3:5.2f}% | {ep_sec:.1f}s{marker}"
        )

    total_sec = time.perf_counter() - t_start

    # Reload best checkpoint for latency benchmark & demo
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    med_ms, p95_ms = benchmark_cpu_latency(model, vocab, val_prefs)

    config = {
        "architecture": "Embedding -> LSTM -> Dropout -> Linear",
        "vocab_size": len(vocab),
        "min_freq": MIN_FREQ,
        "max_vocab": MAX_VOCAB,
        "max_len": MAX_LEN,
        "embedding_dim": EMBED_DIM,
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "batch_size": BATCH_SIZE,
        "epochs_run": EPOCHS,
        "learning_rate": LR,
        "optimizer": "Adam",
        "seed": SEED,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "oov_val_pct": round(unk_val_pct, 2),
        "total_train_sec": round(total_sec, 1),
    }
    (MODEL_DIR / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (EVAL_DIR / "day7_lstm_history.json").write_text(
        json.dumps({"config": config, "history": history}, indent=2), encoding="utf-8"
    )

    # Compare with Week 1 trigram baseline on the exact same validation set
    ngram_path = EVAL_DIR / "week1_baseline_results.json"
    ngram_metrics = json.loads(ngram_path.read_text(encoding="utf-8"))["next_word_baseline"]

    comparison = {
        "split": "validation (exact same 10,231 examples)",
        "trigram_backoff_ngram": ngram_metrics,
        "pytorch_lstm": {
            "model": "pytorch_lstm_128",
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 4),
            "num_examples": len(val_ds),
            "top1_accuracy_pct": round(best_metrics[0], 2),
            "top3_accuracy_pct": round(best_metrics[1], 2),
            "median_latency_ms": med_ms,
            "p95_latency_ms": p95_ms,
        },
        "delta_top1_pp": round(best_metrics[0] - ngram_metrics["top1_accuracy_pct"], 2),
        "delta_top3_pp": round(best_metrics[1] - ngram_metrics["top3_accuracy_pct"], 2),
    }
    (EVAL_DIR / "day7_lstm_vs_ngram.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )

    # Save loss & accuracy plot
    epochs_x = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].plot(epochs_x, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    axes[0].plot(epochs_x, [h["val_loss"] for h in history], marker="s", label="Val Loss")
    axes[0].axvline(best_epoch, color="green", linestyle="--", alpha=0.6, label=f"Best epoch {best_epoch}")
    axes[0].set_title("LSTM Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs_x, [h["val_top1_pct"] for h in history], marker="o", label="LSTM Top-1")
    axes[1].plot(epochs_x, [h["val_top3_pct"] for h in history], marker="s", label="LSTM Top-3")
    axes[1].axhline(ngram_metrics["top1_accuracy_pct"], color="tab:blue", linestyle=":", label="N-gram Top-1")
    axes[1].axhline(ngram_metrics["top3_accuracy_pct"], color="tab:orange", linestyle=":", label="N-gram Top-3")
    axes[1].set_title("Validation Next-Word Accuracy vs. N-gram")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.suptitle("Day 7: PyTorch LSTM Next-Word Model Training")
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "day7_lstm_loss.png", dpi=140)
    plt.close(fig)

    print("\n=== DAY 7 LSTM vs. TRIGRAM BASELINE (VALIDATION) ===")
    print(json.dumps(comparison, indent=2))
    print(f"\nSaved checkpoint -> {ckpt_path}")
    print(f"Saved plot -> {EVAL_DIR / 'day7_lstm_loss.png'}")


if __name__ == "__main__":
    main()
