import glob
import json
import os
import numpy as np
import matplotlib.pyplot as plt


def load_history(path):
    with open(path, "r") as fh:
        data = json.load(fh)

    if isinstance(data, dict):
        first_col = next(iter(data.values()))
        epochs = data.get("epoch") or data.get("epochs") or list(range(1, len(first_col) + 1))
        losses = data.get("loss") or data.get("train_loss") or []
        val_accs = data.get("val_acc") or data.get("val_accuracy") or []
        val_f1s = data.get("val_f1") or data.get("macro_f1") or data.get("val_macro_f1") or []
    else:
        epochs = [r.get("epoch", i + 1) for i, r in enumerate(data)]
        losses = [r.get("loss", r.get("train_loss", 0.0)) for r in data]
        val_accs = [r.get("val_acc", r.get("val_accuracy", 0.0)) for r in data]
        val_f1s = [r.get("val_f1", r.get("macro_f1", r.get("val_macro_f1", 0.0))) for r in data]

    val_accs = [v * 100.0 if v <= 1.0 else float(v) for v in val_accs]
    val_f1s = [v * 100.0 if v <= 1.0 else float(v) for v in val_f1s]
    return epochs, losses, val_accs, val_f1s


def save_epoch_plot(candidates, out_png, title):
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        print(f"[MISSING] None of {candidates} exist in {os.getcwd()}")
        return

    epochs, losses, val_accs, val_f1s = load_history(path)
    best_idx = int(np.argmax(val_f1s))
    best_ep = epochs[best_idx]
    best_f1 = val_f1s[best_idx]
    best_acc = val_accs[best_idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    fig.suptitle(f"{title} ({max(epochs)} Epochs)", fontsize=13, fontweight="bold", y=0.98)

    # Left: Training Loss
    ax1.plot(epochs, losses, color="#1f77b4", linewidth=2.2, label="Train Loss")
    ax1.set_title("Training Loss vs. Epoch", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Loss", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=9)

    # Right: Validation Accuracy & Macro-F1
    ax2.plot(epochs, val_accs, color="#1f77b4", linewidth=2.2, label="Val Top-1 Accuracy (%)")
    ax2.plot(epochs, val_f1s, color="#d62728", linewidth=2.2, linestyle="-.", label="Val Macro-F1 (%)")
    ax2.scatter([best_ep], [best_f1], color="#d62728", s=65, zorder=5)
    ax2.annotate(
        f"Best Val F1: {best_f1:.1f}%\n(Acc: {best_acc:.1f}% @ Ep {best_ep})",
        xy=(best_ep, best_f1),
        xytext=(max(2, best_ep - 24), max(15.0, best_f1 - 16.0)),
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff8f8", ec="#d62728", lw=1),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
    )
    ax2.set_title("Validation Accuracy & Macro-F1 vs. Epoch", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 100)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[SAVED] {os.path.abspath(out_png)}  (from {path})")


def main():
    print("JSON files found in src/:", glob.glob("*.json"))
    save_epoch_plot(
        ["conformer_50_history.json", "training_history.json"],
        "conformer_50_epoch_plot.png",
        "3D Multi-Branch Conformer — 50 Classes",
    )
    save_epoch_plot(
        ["gru_50_history.json", "gru_history.json"],
        "gru_50_epoch_plot.png",
        "2D Bidirectional GRU — 50 Classes",
    )


if __name__ == "__main__":
    main()