"""Day 2 — PyTorch & Deep Learning Basics for SpeakEase AI.

Demonstrates:
1. Tensor creation, shapes, dtypes, and autograd.
2. A tiny neural classifier (`nn.Module`) trained on a synthetic intent dataset
   (representing short AAC keyword bag-of-words features).
3. Cross-entropy loss, backpropagation, optimizer step, and train/val/test loops.
4. Learning-rate comparison (0.001 vs 0.01 vs 0.1 with SGD, plus Adam 0.01).
5. Saves a training-loss comparison chart and JSON metrics summary.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def demo_tensors() -> dict:
    """Basic tensor creation, shapes, dtypes, and autograd check."""
    torch.manual_seed(42)
    x = torch.rand(2, 3)
    token_ids = torch.tensor([[12, 45, 7], [3, 9, 0]], dtype=torch.long)

    w = torch.tensor([2.0, -3.0], requires_grad=True)
    loss_scalar = (w ** 2).sum()
    loss_scalar.backward()

    return {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "rand_shape": list(x.shape),
        "rand_dtype": str(x.dtype),
        "token_ids_shape": list(token_ids.shape),
        "token_ids_dtype": str(token_ids.dtype),
        "autograd_grad": w.grad.tolist(),
    }


def make_synthetic_intent_data(n_per_class: int = 120, seed: int = 42):
    """Create a 4-class synthetic AAC intent classification dataset.

    Classes: 0=water/drink, 1=food/eat, 2=help/urgent, 3=rest/comfort
    Features: 8 noisy continuous bag-of-words activation values.
    Split 70% train / 15% validation / 15% test.
    """
    gen = torch.Generator().manual_seed(seed)
    n_classes = 4
    n_features = 8

    # Each class strongly activates 2 distinct features
    prototypes = torch.zeros(n_classes, n_features)
    for c in range(n_classes):
        prototypes[c, 2 * c] = 1.6
        prototypes[c, 2 * c + 1] = 1.4

    xs, ys = [], []
    for c in range(n_classes):
        noise = torch.randn(n_per_class, n_features, generator=gen) * 0.65
        xs.append(prototypes[c] + noise)
        ys.append(torch.full((n_per_class,), c, dtype=torch.long))

    X = torch.cat(xs, dim=0)
    y = torch.cat(ys, dim=0)

    perm = torch.randperm(len(X), generator=gen)
    X, y = X[perm], y[perm]

    n_total = len(X)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)

    return (
        (X[:n_train], y[:n_train]),
        (X[n_train : n_train + n_val], y[n_train : n_train + n_val]),
        (X[n_train + n_val :], y[n_train + n_val :]),
    )


class TinyIntentClassifier(nn.Module):
    """Two-layer MLP mapping 8 numeric features to 4 intent logits."""

    def __init__(self, in_features: int = 8, hidden_dim: int = 16, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for xb, yb in loader:
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += loss.item() * len(yb)
        preds = logits.argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += len(yb)
    return total_loss / total, correct / total


def train_experiment(
    label: str,
    optimizer_name: str,
    lr: float,
    train_data,
    val_data,
    test_data,
    epochs: int = 25,
    batch_size: int = 32,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    model = TinyIntentClassifier()
    criterion = nn.CrossEntropyLoss()

    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_loader = DataLoader(TensorDataset(*train_data), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(*val_data), batch_size=batch_size)
    test_loader = DataLoader(TensorDataset(*test_data), batch_size=batch_size)

    train_losses, val_losses, val_accs = [], [], []
    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        seen = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(yb)
            seen += len(yb)

        t_loss = running_loss / seen
        v_loss, v_acc = evaluate(model, val_loader, criterion)
        train_losses.append(round(t_loss, 4))
        val_losses.append(round(v_loss, 4))
        val_accs.append(round(v_acc, 4))

    test_loss, test_acc = evaluate(model, test_loader, criterion)
    return {
        "label": label,
        "optimizer": optimizer_name,
        "lr": lr,
        "epochs": epochs,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_accs": val_accs,
        "final_val_loss": val_losses[-1],
        "final_val_acc": val_accs[-1],
        "test_loss": round(test_loss, 4),
        "test_acc": round(test_acc, 4),
    }


def main() -> None:
    tensor_info = demo_tensors()
    print("=== Tensor & Autograd Check ===")
    print(json.dumps(tensor_info, indent=2))

    train_data, val_data, test_data = make_synthetic_intent_data()
    print(
        f"\nSynthetic dataset sizes -> train: {len(train_data[0])}, "
        f"val: {len(val_data[0])}, test: {len(test_data[0])}"
    )

    configs = [
        ("SGD lr=0.001 (too small)", "sgd", 0.001),
        ("SGD lr=0.01 (slow)", "sgd", 0.01),
        ("SGD lr=0.1 (good)", "sgd", 0.1),
        ("Adam lr=0.01 (fast)", "adam", 0.01),
    ]

    results = []
    print("\n=== Learning Rate Comparison (25 epochs) ===")
    for label, opt, lr in configs:
        res = train_experiment(label, opt, lr, train_data, val_data, test_data)
        results.append(res)
        print(
            f"{label:26s} | final val_loss={res['final_val_loss']:.4f} "
            f"| val_acc={res['final_val_acc']*100:5.1f}% | test_acc={res['test_acc']*100:5.1f}%"
        )

    # Plot validation & training loss curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for res in results:
        epochs = range(1, res["epochs"] + 1)
        axes[0].plot(epochs, res["train_losses"], label=res["label"])
        axes[1].plot(epochs, res["val_losses"], label=res["label"])

    axes[0].set_title("Training Loss vs. Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Validation Loss vs. Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.suptitle("Day 2 PyTorch Basics: Learning Rate Comparison (Synthetic AAC Intents)")
    fig.tight_layout()
    plot_path = OUT_DIR / "day2_pytorch_lr_comparison.png"
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)

    summary_path = OUT_DIR / "day2_pytorch_summary.json"
    summary_path.write_text(
        json.dumps({"tensor_check": tensor_info, "experiments": results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved plot to: {plot_path}")
    print(f"Saved summary to: {summary_path}")


if __name__ == "__main__":
    main()
