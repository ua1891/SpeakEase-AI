"""Days 8–9 — Fine-tune google-t5/t5-small for SpeakEase AI sentence expansion.

Supports three modes:
  --mode smoke : Day 8 quick check (64 train / 32 val pairs, 1 epoch)
  --mode cpu   : Day 9 laptop-safe fine-tune (1,200 stratified train / 240 val, 2 epochs)
  --mode full  : Full Colab/GPU fine-tune (all 6,997 train / 1,500 val, 3 epochs)

Uses a lightweight, version-proof PyTorch training loop with:
- Separate input/target tokenization (`max_input=48`, `max_target=48`)
- Padding masked to `-100` in target labels so loss ignores padding
- AdamW optimizer with linear warmup & decay + gradient clipping
- Best checkpoint selected strictly by lowest VALIDATION loss
- Beam search (num_beams=4, num_return_sequences=3) for diverse top-3 candidates
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import NEGATION_WORDS, keyword_recall, percentile, rouge_l_f1, tokenize

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models" / "t5_small_aac"
EVAL_DIR = PROJECT_ROOT / "evaluation"

MODEL_NAME = "google-t5/t5-small"
MAX_INPUT_LEN = 48
MAX_TARGET_LEN = 48
SEED = 42


class Seq2SeqTextDataset(Dataset):
    def __init__(
        self,
        inputs: list[str],
        targets: list[str],
        tokenizer,
        max_input_len: int = MAX_INPUT_LEN,
        max_target_len: int = MAX_TARGET_LEN,
    ):
        enc = tokenizer(
            inputs,
            max_length=max_input_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        dec = tokenizer(
            text_target=targets,
            max_length=max_target_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = dec["input_ids"].clone()
        labels[labels == tokenizer.pad_token_id] = -100

        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def stratified_subset(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """Select n rows prioritizing negation, telegraphic AAC, quantities, and task balance."""
    if n >= len(df):
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Keep ~80% AAC, ~20% CommonGen; inside AAC keep all/most negation & telegraphic
    aac_cap = int(round(n * 0.80))
    cg_cap = n - aac_cap

    aac = df[df["source"] == "aac_conversations"].copy()
    cg = df[df["source"] == "commongen"].copy()

    aac["prio"] = (
        aac["input_has_negation"].astype(int) * 3
        + (aac["pair_origin"] == "aac_telegraphic").astype(int) * 2
        + (aac["task"] == "complete_prefix").astype(int) * 2
        + aac["has_quantity"].astype(int)
    )
    aac_sel = (
        aac.sample(frac=1.0, random_state=seed)
        .sort_values("prio", ascending=False)
        .head(min(aac_cap, len(aac)))
        .drop(columns=["prio"])
    )
    cg_sel = cg.sample(n=min(cg_cap, len(cg)), random_state=seed)
    return pd.concat([aac_sel, cg_sel]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_loss(model, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_items = 0
    for batch in loader:
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["labels"].to(device),
        )
        bs = batch["input_ids"].size(0)
        total_loss += out.loss.item() * bs
        total_items += bs
    return total_loss / max(1, total_items)


@torch.no_grad()
def generate_top3(
    model,
    tokenizer,
    model_input: str,
    device: torch.device,
    max_new_tokens: int = 36,
    num_beams: int = 4,
) -> list[str]:
    model.eval()
    enc = tokenizer(
        model_input,
        max_length=MAX_INPUT_LEN,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    seqs = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        num_return_sequences=min(num_beams, 3),
        no_repeat_ngram_size=2,
        early_stopping=True,
    )
    raw_texts = tokenizer.batch_decode(seqs, skip_special_tokens=True)
    cleaned: list[str] = []
    seen: set[str] = set()
    for t in raw_texts:
        s = re.sub(r"\s+", " ", t).strip()
        low = s.lower()
        if s and low not in seen:
            cleaned.append(s)
            seen.add(low)
    return cleaned[:3]


def lr_lambda(current_step: int, warmup_steps: int, total_steps: int) -> float:
    if current_step < warmup_steps:
        return float(current_step + 1) / float(max(1, warmup_steps))
    progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.05, 1.0 - progress)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "cpu", "full"], default="cpu")
    parser.add_argument("--train-size", type=int, default=None)
    parser.add_argument("--val-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--eval-gen-count", type=int, default=None)
    parser.add_argument("--model-path", type=str, default=None)
    args = parser.parse_args()

    local_pretrained = PROJECT_ROOT / "models" / "t5_pretrained"
    model_source = args.model_path or (
        str(local_pretrained) if (local_pretrained / "model.safetensors").exists() else MODEL_NAME
    )

    presets = {
        "smoke": dict(train_size=64, val_size=32, epochs=1, batch_size=4, grad_accum=1, lr=5e-5, eval_gen=12),
        "cpu":   dict(train_size=1200, val_size=240, epochs=2, batch_size=4, grad_accum=2, lr=2e-4, eval_gen=100),
        "full":  dict(train_size=6997, val_size=1500, epochs=3, batch_size=8, grad_accum=1, lr=2e-4, eval_gen=300),
    }
    cfg = presets[args.mode]
    train_size = args.train_size or cfg["train_size"]
    val_size = args.val_size or cfg["val_size"]
    epochs = args.epochs or cfg["epochs"]
    batch_size = args.batch_size or cfg["batch_size"]
    grad_accum = args.grad_accum or cfg["grad_accum"]
    lr = args.lr or cfg["lr"]
    eval_gen = args.eval_gen_count or cfg["eval_gen"]

    set_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== T5-Small Training | mode={args.mode} | device={device} ===")
    print(
        f"train_size={train_size}, val_size={val_size}, epochs={epochs}, "
        f"batch={batch_size}x{grad_accum}, lr={lr}"
    )

    train_full = pd.read_csv(PROCESSED_DIR / "train_pairs.csv")
    val_full = pd.read_csv(PROCESSED_DIR / "val_pairs.csv")

    train_df = stratified_subset(train_full, train_size, seed=SEED)
    val_df = stratified_subset(val_full, val_size, seed=SEED + 1)

    print(f"Loading tokenizer and pretrained T5-Small from: {model_source}")
    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_source)
    model.config.use_cache = False  # reduces RAM during training
    model.to(device)

    train_ds = Seq2SeqTextDataset(
        train_df["model_input"].astype(str).tolist(),
        train_df["target_text"].astype(str).tolist(),
        tokenizer,
    )
    val_ds = Seq2SeqTextDataset(
        val_df["model_input"].astype(str).tolist(),
        val_df["target_text"].astype(str).tolist(),
        tokenizer,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Check masking & shapes on one batch
    b0 = next(iter(train_loader))
    n_ignored = int((b0["labels"] == -100).sum().item())
    print(
        f"Batch check -> input_ids: {tuple(b0['input_ids'].shape)}, "
        f"mask: {tuple(b0['attention_mask'].shape)}, "
        f"ignored_pad_labels: {n_ignored}"
    )

    total_opt_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)
    warmup_steps = max(1, int(0.1 * total_opt_steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: lr_lambda(s, warmup_steps, total_opt_steps)
    )

    history = []
    best_val_loss = float("inf")
    best_epoch = 0

    t_all = time.perf_counter()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        seen = 0

        for step, batch in enumerate(train_loader, start=1):
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss = out.loss / grad_accum
            loss.backward()

            bs = batch["input_ids"].size(0)
            running_loss += out.loss.item() * bs
            seen += bs

            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step == 1 or step % max(1, len(train_loader) // 4) == 0 or step == len(train_loader):
                print(
                    f"  ep {epoch} step {step:3d}/{len(train_loader)} "
                    f"| running_loss={running_loss/max(1,seen):.4f} "
                    f"| elapsed={time.perf_counter()-ep_t0:.1f}s",
                    flush=True,
                )

        train_loss = running_loss / max(1, seen)
        val_loss = evaluate_loss(model, val_loader, device)
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "epoch_sec": round(ep_sec, 1),
        }
        history.append(row)

        saved_msg = ""
        if args.mode != "smoke" and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            model.config.use_cache = True
            model.save_pretrained(str(MODEL_DIR))
            tokenizer.save_pretrained(str(MODEL_DIR))
            model.config.use_cache = False
            saved_msg = "  *saved best*"
        elif args.mode == "smoke":
            best_val_loss = val_loss
            best_epoch = epoch

        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} "
            f"| {ep_sec:.1f}s{saved_msg}",
            flush=True,
        )
        gc.collect()

    total_sec = time.perf_counter() - t_all
    model.config.use_cache = True

    if args.mode == "smoke":
        out_smoke = {
            "mode": "smoke",
            "device": str(device),
            "train_size": len(train_df),
            "val_size": len(val_df),
            "history": history,
            "total_sec": round(total_sec, 1),
            "sec_per_train_example": round(total_sec / max(1, len(train_df)), 3),
        }
        smoke_path = EVAL_DIR / "day8_t5_smoke.json"
        smoke_path.write_text(json.dumps(out_smoke, indent=2), encoding="utf-8")
        print(f"\nSmoke test done! {json.dumps(out_smoke, indent=2)}")
        return

    # Reload best checkpoint for clean generation evaluation
    del model
    gc.collect()
    model = AutoModelForSeq2SeqLM.from_pretrained(str(MODEL_DIR)).to(device)
    model.eval()

    # Evaluate generation on stratified validation sample (negation + prefixes + general + CG)
    eval_sub = stratified_subset(val_full, min(eval_gen, len(val_full)), seed=99)
    # Warm-up
    _ = generate_top3(model, tokenizer, "expand keywords: cold water", device)

    rouges, kw_recalls, lats = [], [], []
    neg_total, neg_kept = 0, 0
    reviewed = []

    print(f"\nEvaluating top-3 beam generation on {len(eval_sub)} validation prompts...")
    for idx, (_, r) in enumerate(eval_sub.iterrows()):
        inp = str(r["model_input"])
        raw_inp = str(r["raw_input"])
        ref = str(r["target_text"])
        inp_neg = bool(r["input_has_negation"])

        t0 = time.perf_counter()
        preds = generate_top3(model, tokenizer, inp, device)
        lats.append((time.perf_counter() - t0) * 1000.0)

        rl = max((rouge_l_f1(p, ref) for p in preds), default=0.0)
        kr = max((keyword_recall(raw_inp, p) for p in preds), default=0.0)
        rouges.append(rl)
        kw_recalls.append(kr)

        if inp_neg:
            neg_total += 1
            if any(bool(set(tokenize(p)) & NEGATION_WORDS) for p in preds):
                neg_kept += 1

        if len(reviewed) < 10 and (idx < 4 or inp_neg or r["has_quantity"] or r["task"] == "complete_prefix"):
            reviewed.append({
                "task": str(r["task"]),
                "source": str(r["source"]),
                "input": inp,
                "reference": ref,
                "top3_predictions": preds,
                "best_rouge_l": round(rl, 4),
            })

    summary = {
        "model": MODEL_NAME,
        "mode": args.mode,
        "device": str(device),
        "train_examples": len(train_df),
        "val_examples_loss": len(val_df),
        "val_examples_generation": len(eval_sub),
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "learning_rate": lr,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "total_train_sec": round(total_sec, 1),
        "history": history,
        "generation_metrics_val": {
            "mean_best_of_3_rouge_l": round(sum(rouges) / max(1, len(rouges)), 4),
            "mean_best_of_3_keyword_recall": round(sum(kw_recalls) / max(1, len(kw_recalls)), 4),
            "negation_cases": neg_total,
            "negation_preservation_pct": round(100.0 * neg_kept / max(1, neg_total), 2),
            "median_latency_ms": round(percentile(lats, 50), 1),
            "p95_latency_ms": round(percentile(lats, 95), 1),
        },
        "reviewed_10_predictions": reviewed,
    }
    (MODEL_DIR / "training_config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (EVAL_DIR / "day9_t5_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== DAY 9 T5-SMALL TRAINING COMPLETE ===")
    print(json.dumps(summary["generation_metrics_val"], indent=2))
    print(f"Saved checkpoint -> {MODEL_DIR}")
    print(f"Saved summary -> {EVAL_DIR / 'day9_t5_training_summary.json'}")


if __name__ == "__main__":
    main()
