"""Generate crisp 300 DPI diagrams and result charts for Final Report & Slides."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = PROJECT_ROOT / "evaluation"
FIG_DIR = EVAL_DIR / "report_figures"


def _box(ax, x, y, w, h, title, subtitle="", fc="#EBF3FA", ec="#1B5C8C", title_color="#102A49", fs=9.5):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=fc, edgecolor=ec, linewidth=1.6,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=7.8, color="#334E68")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=title_color)


def _arrow(ax, x1, y1, x2, y2, color="#334E68", lw=1.6, label="", lx=0, ly=0):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6,head_width=3.5", color=color, linewidth=lw)
    ax.add_patch(arr)
    if label:
        ax.text(lx, ly, label, ha="center", va="center", fontsize=7.6, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))


def make_pipeline_diagram() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 2.7))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 2.7)
    ax.axis("off")

    steps = [
        ("1. Data Collection", "AAC Conversations\n+ CommonGen", "#DCEAF5"),
        ("2. Cleaning & Audit", "Filter meta-desc,\ndedup, ASCII norm", "#DCEAF5"),
        ("3. Grouped Split", "70 / 15 / 15\nzero leakage", "#DDEFE8"),
        ("4. Model Training", "N-gram, Retrieval,\nLSTM-128, T5-Small", "#FFF1D6"),
        ("5. Evaluation", "Held-out test +\n50 frozen + 20 trials", "#EAE5F4"),
        ("6. Deployment", "FastAPI + React\n+ confirmed TTS", "#DDEFE8"),
    ]
    xs = [0.25, 1.95, 3.65, 5.35, 7.05, 8.75]
    for (title, sub, fc), x in zip(steps, xs):
        _box(ax, x, 0.72, 1.42, 1.25, title, sub, fc=fc, fs=8.3)
    for i in range(5):
        _arrow(ax, xs[i] + 1.44, 1.34, xs[i + 1] - 0.02, 1.34)

    ax.text(5.25, 2.32, "SpeakEase AI — End-to-End Development Pipeline", ha="center", va="center",
            fontsize=12, fontweight="bold", color="#102A49")
    ax.text(5.25, 0.30, "English-only research prototype | CC BY 4.0 & MIT public datasets | No raw user input stored",
            ha="center", va="center", fontsize=8.2, color="#4B5D75")

    fig.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "fig_4_1_pipeline.png", dpi=300, facecolor="white")
    plt.close(fig)


def make_architecture_diagram() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    ax.text(5.25, 4.05, "SpeakEase AI — System Architecture", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color="#102A49")

    # Frontend lane
    _box(ax, 0.3, 1.55, 2.5, 2.1, "", "", fc="#F2F7FB", ec="#1B5C8C")
    ax.text(1.55, 3.43, "React + Vite UI (Port 5173)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1B5C8C")
    _box(ax, 0.5, 2.68, 2.1, 0.55, "Text & 16 Symbols", "Keywords / prefix", fc="#FFFFFF", fs=8.3)
    _box(ax, 0.5, 1.85, 2.1, 0.62, "Editable Review Box", "Confirm -> SpeechSynthesis", fc="#E2F4EC", ec="#196B4E", fs=8.3)

    # Backend API lane
    _box(ax, 3.45, 1.35, 2.65, 2.3, "", "", fc="#FFF9EB", ec="#B88422")
    ax.text(4.77, 3.43, "FastAPI Service (Port 8000)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#7A530B")
    _box(ax, 3.65, 2.68, 2.25, 0.52, "GET /health", "Model status flags", fc="#FFFFFF", ec="#B88422", fs=8.3)
    _box(ax, 3.65, 2.08, 2.25, 0.48, "POST /predict-word", "Pydantic 120-char guard", fc="#FFFFFF", ec="#B88422", fs=8.1)
    _box(ax, 3.65, 1.50, 2.25, 0.48, "POST /generate", "CORS + no input logging", fc="#FFFFFF", ec="#B88422", fs=8.1)

    # Models lane
    _box(ax, 6.75, 1.35, 3.45, 2.3, "", "", fc="#F2FBF6", ec="#196B4E")
    ax.text(8.47, 3.43, "Prediction Engine (src/predict.py)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#12523B")
    _box(ax, 6.95, 2.60, 1.5, 0.65, "PyTorch LSTM", "Emb->LSTM->Linear\n(Top-3 words)", fc="#FFFFFF", ec="#196B4E", fs=8.0)
    _box(ax, 8.55, 2.60, 1.5, 0.65, "T5-Small AAC", "Encoder-Decoder\n(Beam Top-3)", fc="#FFFFFF", ec="#196B4E", fs=8.0)
    _box(ax, 6.95, 1.62, 1.5, 0.68, "Trigram N-gram", "Fallback & Baseline", fc="#F1F5F9", ec="#64748B", fs=7.8)
    _box(ax, 8.55, 1.62, 1.5, 0.68, "IDF Retrieval", "Fallback & Baseline", fc="#F1F5F9", ec="#64748B", fs=7.8)

    # Offline Quick Phrases bar
    _box(ax, 0.3, 0.45, 9.9, 0.62, "Offline Fallback Layer: Plain Typing + 6 Fixed Quick Phrases + Browser SpeechSynthesis",
         "Always usable even if backend API is stopped or unavailable — zero raw user data stored", fc="#EAE5F4", ec="#6C5B9E", fs=8.6)

    # Arrows
    _arrow(ax, 2.82, 2.80, 3.43, 2.35, label="HTTP JSON", lx=3.12, ly=2.92)
    _arrow(ax, 3.43, 1.90, 2.82, 2.15, color="#196B4E", label="Top-3", lx=3.12, ly=1.80)
    _arrow(ax, 6.12, 2.32, 6.73, 2.85)
    _arrow(ax, 6.12, 1.74, 6.73, 1.96)
    _arrow(ax, 7.70, 2.58, 7.70, 2.32, color="#64748B", lw=1.2)
    _arrow(ax, 9.30, 2.58, 9.30, 2.32, color="#64748B", lw=1.2)

    fig.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "fig_4_2_architecture.png", dpi=300, facecolor="white")
    plt.close(fig)


def make_flowchart_diagram() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 3.3))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.3)
    ax.axis("off")

    ax.text(5.1, 3.0, "SpeakEase AI — User Interaction & Speech-Confirmation Flowchart", ha="center", va="center",
            fontsize=11.8, fontweight="bold", color="#102A49")

    _box(ax, 0.25, 1.55, 1.55, 0.9, "Start:\nType or Tap\nSymbols", "", fc="#DCEAF5", fs=8.3)
    _box(ax, 2.15, 1.55, 1.55, 0.9, "Press\nGenerate\nSuggestions", "", fc="#DCEAF5", fs=8.3)
    _box(ax, 4.05, 1.55, 1.75, 0.9, "API Returns\nUp to 3 Options\n(LSTM / T5)", "", fc="#FFF1D6", ec="#B88422", fs=8.0)
    _box(ax, 6.15, 1.55, 1.65, 0.9, "User Reviews:\nSelect / Edit\nMessage", "", fc="#DDEFE8", ec="#196B4E", fs=8.2)
    _box(ax, 8.15, 1.55, 1.75, 0.9, "User Presses\nSPEAK\n(Confirm)", "", fc="#E2F4EC", ec="#196B4E", fs=8.3)

    _box(ax, 2.15, 0.35, 3.65, 0.72, "Reject / Offline Fallback", "Clear, edit manually, or pick a fixed quick phrase", fc="#FDECEC", ec="#CC5252", fs=8.2)
    _box(ax, 6.15, 0.35, 3.75, 0.72, "Browser SpeechSynthesis Playback", "STOP button cancels anytime; text stays on screen", fc="#EAE5F4", ec="#6C5B9E", fs=8.2)

    _arrow(ax, 1.82, 2.0, 2.13, 2.0)
    _arrow(ax, 3.72, 2.0, 4.03, 2.0)
    _arrow(ax, 5.82, 2.0, 6.13, 2.0)
    _arrow(ax, 7.82, 2.0, 8.13, 2.0)
    _arrow(ax, 4.92, 1.53, 4.92, 1.09, color="#CC5252", label="Reject / Error", lx=5.48, ly=1.32)
    _arrow(ax, 2.13, 0.71, 1.02, 1.53, color="#CC5252")
    _arrow(ax, 9.02, 1.53, 9.02, 1.09, color="#6C5B9E", label="Approved", lx=9.48, ly=1.32)

    fig.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "fig_4_3_flowchart.png", dpi=300, facecolor="white")
    plt.close(fig)


def make_model_comparison_chart() -> None:
    metrics = json.loads((EVAL_DIR / "week4_final_metrics.json").read_text(encoding="utf-8"))
    nw = metrics["next_word_test"]
    f50 = metrics["sentence_test"]["frozen_50_matched"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # Left: Next-word test (10,348 examples)
    labels_nw = ["Top-1 Accuracy", "Top-3 Accuracy"]
    ng_vals = [nw["trigram_backoff_ngram"]["top1_accuracy_pct"], nw["trigram_backoff_ngram"]["top3_accuracy_pct"]]
    lstm_vals = [nw["pytorch_lstm_128"]["top1_accuracy_pct"], nw["pytorch_lstm_128"]["top3_accuracy_pct"]]
    x = [0, 1]
    w = 0.34
    b1 = axes[0].bar([i - w / 2 for i in x], ng_vals, width=w, color="#64748B", label="Trigram Backoff")
    b2 = axes[0].bar([i + w / 2 for i in x], lstm_vals, width=w, color="#1B5C8C", label="PyTorch LSTM-128")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_nw)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, max(max(ng_vals), max(lstm_vals)) + 8)
    axes[0].set_title(f"Next-Word Held-Out Test (n={nw['num_examples']:,})")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    # Right: Sentence expansion on 50 frozen test prompts
    labels_s = ["Best-of-3\nROUGE-L (%)", "Keyword\nRecall (%)", "Negation\nMatch (%)"]
    ret_s = [
        f50["keyword_retrieval_baseline"]["mean_best_of_3_rouge_l"] * 100,
        f50["keyword_retrieval_baseline"]["mean_best_of_3_keyword_recall"] * 100,
        f50["keyword_retrieval_baseline"]["negation_preservation_pct"],
    ]
    t5_s = [
        f50["t5_small_aac"]["mean_best_of_3_rouge_l"] * 100,
        f50["t5_small_aac"]["mean_best_of_3_keyword_recall"] * 100,
        f50["t5_small_aac"]["negation_preservation_pct"],
    ]
    xs = [0, 1, 2]
    b3 = axes[1].bar([i - w / 2 for i in xs], ret_s, width=w, color="#64748B", label="Keyword Retrieval")
    b4 = axes[1].bar([i + w / 2 for i in xs], t5_s, width=w, color="#196B4E", label="T5-Small (AAC)")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(labels_s)
    axes[1].set_ylabel("Score (%)")
    axes[1].set_ylim(0, 118)
    axes[1].set_title(f"Sentence Expansion: 50 Frozen Test Prompts")
    axes[1].legend(fontsize=8.5, loc="upper left")
    axes[1].grid(axis="y", alpha=0.3)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold")

    fig.suptitle("SpeakEase AI — Held-Out Test Comparison vs. Baselines", fontsize=12, fontweight="bold", color="#102A49")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_7_3_model_comparison.png", dpi=300, facecolor="white")
    plt.close(fig)


def make_action_savings_chart() -> None:
    df = pd.read_csv(EVAL_DIR / "week4_action_savings_20_trials.csv")
    fig, ax = plt.subplots(figsize=(10.5, 4.1))
    trials = df["trial"].tolist()
    x = list(range(len(trials)))
    w = 0.38

    b1 = ax.bar([i - w / 2 for i in x], df["ai_accept_savings_pct"], width=w, color="#196B4E",
                label="Accept suggestion as-is (mean {:.1f}%)".format(df["ai_accept_savings_pct"].mean()))
    b2 = ax.bar([i + w / 2 for i in x], df["t5_exact_savings_pct"], width=w, color="#1B5C8C",
                label="Edit to exact target (mean {:.1f}%)".format(df["t5_exact_savings_pct"].mean()))

    ax.axhline(0, color="#334E68", linewidth=1.0)
    ax.axhline(30, color="#CC5252", linestyle="--", linewidth=1.1, label="Proposal target (30% savings)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{t}" for t in trials], fontsize=8.5)
    ax.set_ylabel("Action Savings (%)")
    ax.set_xlabel("Scripted Communication Trial (Sheet 6 Evaluation)")
    ax.set_title("20 Matched Scripted Trials: Deterministic Action Savings vs. Manual Typing")
    ax.legend(fontsize=8.3)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_7_4_action_savings.png", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_pipeline_diagram()
    make_architecture_diagram()
    make_flowchart_diagram()
    if (EVAL_DIR / "week4_final_metrics.json").exists():
        make_model_comparison_chart()
        make_action_savings_chart()
    print(f"Generated figures in {FIG_DIR}:")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
