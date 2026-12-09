"""
plot_metrics.py  -  Inspect per-sign model stats and generate confusion matrix + training curves.

Run from src/:
    python plot_metrics.py
"""
import json
import os
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# Signs to display in the console breakdown and annotated confusion matrix
INSPECT_WORDS = ["hear", "listen", "ear", "wake", "awake", "pizza", "hello"]

# Logged checkpoints from the completed 250-class MultiBranch Conformer run (fallback if no JSON/log file)
DEFAULT_LOG = """
epoch  1  loss 4.554  val acc 0.108  val macro-F1 0.064  (18.8m)
epoch  5  loss 3.879  val acc 0.348  val macro-F1 0.335  (65.3m)
epoch 10  loss 2.600  val acc 0.405  val macro-F1 0.390  (118.2m)
epoch 15  loss 2.270  val acc 0.438  val macro-F1 0.433  (173.4m)
epoch 20  loss 3.218  val acc 0.536  val macro-F1 0.534  (226.5m)
epoch 25  loss 1.802  val acc 0.545  val macro-F1 0.539  (279.3m)
epoch 30  loss 1.985  val acc 0.565  val macro-F1 0.561  (331.6m)
epoch 35  loss 1.628  val acc 0.613  val macro-F1 0.606  (384.0m)
epoch 40  loss 1.800  val acc 0.605  val macro-F1 0.603  (435.4m)
epoch 45  loss 1.781  val acc 0.632  val macro-F1 0.624  (489.9m)
epoch 50  loss 1.303  val acc 0.626  val macro-F1 0.618  (550.8m)
epoch 55  loss 1.168  val acc 0.634  val macro-F1 0.628  (605.4m)
epoch 60  loss 1.148  val acc 0.636  val macro-F1 0.630  (668.6m)
epoch 65  loss 2.864  val acc 0.638  val macro-F1 0.631  (724.2m)
"""


def split_signers(pid, seed=0, test_frac=0.2, val_frac=0.15):
    """Recreate the exact signer-disjoint train/val/test masks used during training."""
    rng = np.random.default_rng(seed)
    s = rng.permutation(np.unique(pid))
    n_test = max(1, int(round(len(s) * test_frac)))
    n_val = max(1, int(round(len(s) * val_frac)))
    test_mask = np.isin(pid, s[:n_test])
    val_mask = np.isin(pid, s[n_test:n_test + n_val])
    return ~(test_mask | val_mask), val_mask, test_mask


def parse_classification_report(report_path):
    """Parse precision, recall, f1-score, and support per sign from classification_report.txt."""
    metrics = {}
    if not os.path.exists(report_path):
        return metrics
    with open(report_path, "r") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) == 5:
                name, prec, rec, f1, sup = parts
                try:
                    metrics[name] = {
                        "precision": float(prec),
                        "recall": float(rec),
                        "f1": float(f1),
                        "support": int(sup),
                    }
                except ValueError:
                    continue
    return metrics


def load_confusion_matrix(cm_path):
    """Load class names and integer confusion matrix from conformer_confusion_matrix.csv."""
    with open(cm_path, "r") as fh:
        names = fh.readline().strip().split(",")
    cm = np.loadtxt(cm_path, delimiter=",", skiprows=1, dtype=int)
    return names, cm


def inspect_signs(words, cm_names, cm, report_metrics):
    """Print dataset counts, precision/recall/F1, and top test predictions for target signs."""
    has_processed = (
        os.path.exists("processed/y.npy")
        and os.path.exists("processed/participants.npy")
        and os.path.exists("processed/labels.json")
    )
    if has_processed:
        y = np.load("processed/y.npy")
        pid = np.load("processed/participants.npy")
        labels = json.load(open("processed/labels.json"))
        tr, va, te = split_signers(pid, seed=0)

    print("\n" + "=" * 86)
    print(f"{'SIGN':10s} | {'TRAIN':>5s} {'VAL':>5s} {'TEST':>5s} | {'PREC':>6s} {'REC':>6s} {'F1':>6s} | TOP TEST PREDICTIONS")
    print("=" * 86)

    for w in words:
        if has_processed and w in labels:
            idx = labels.index(w)
            n_tr = int(((y == idx) & tr).sum())
            n_va = int(((y == idx) & va).sum())
            n_te = int(((y == idx) & te).sum())
        else:
            n_tr = n_va = n_te = -1

        m = report_metrics.get(w, {})
        prec = f"{m['precision']:.3f}" if "precision" in m else "  n/a"
        rec = f"{m['recall']:.3f}" if "recall" in m else "  n/a"
        f1 = f"{m['f1']:.3f}" if "f1" in m else "  n/a"

        top_str = ""
        if w in cm_names:
            r = cm_names.index(w)
            row = cm[r]
            top_cols = np.argsort(row)[::-1][:4]
            top_str = ", ".join(f"{cm_names[c]}:{row[c]}" for c in top_cols if row[c] > 0)

        print(f"{w:10s} | {n_tr:5d} {n_va:5d} {n_te:5d} | {prec:>6s} {rec:>6s} {f1:>6s} | {top_str}")
    print("=" * 86 + "\n")


def plot_confusion_matrices(cm_names, cm, focus_words):
    """Save an annotated subset confusion matrix and the full 250x250 heatmap."""
    # 1. Focused subset heatmap (add top confused pairs around focus_words so matrix is readable)
    selected = [w for w in focus_words if w in cm_names]
    for w in list(selected):
        r = cm_names.index(w)
        off_diag = cm[r].copy()
        off_diag[r] = 0
        top_err = cm_names[int(np.argmax(off_diag))]
        if top_err not in selected and len(selected) < 16:
            selected.append(top_err)

    idx = [cm_names.index(w) for w in selected]
    sub_cm = cm[np.ix_(idx, idx)]

    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(sub_cm, cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Test Clip Count")

    ax.set_xticks(range(len(selected)))
    ax.set_yticks(range(len(selected)))
    ax.set_xticklabels(selected, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(selected, fontsize=10)
    ax.set_xlabel("Predicted Sign", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Sign", fontsize=11, fontweight="bold")
    ax.set_title("Test Confusion Matrix — Focused Signs (Conformer-3D)", fontsize=13, fontweight="bold")

    thresh = sub_cm.max() * 0.5
    for i in range(len(selected)):
        for j in range(len(selected)):
            val = sub_cm[i, j]
            if val > 0 or i == j:
                color = "white" if val > thresh else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=9)

    plt.tight_layout()
    plt.savefig("confusion_matrix_focus.png", dpi=200)
    plt.close(fig)

    # 2. Full 250x250 heatmap using log color scale so diagonal and hotspots stand out
    fig, ax = plt.subplots(figsize=(11, 9.5))
    cm_plot = np.maximum(cm, 0)
    im = ax.imshow(cm_plot + 0.1, cmap="viridis", norm=LogNorm(vmin=0.1, vmax=max(1, cm_plot.max())))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Test Clip Count (log scale)")
    ax.set_xlabel(f"Predicted Class Index (0–{len(cm_names) - 1})", fontsize=11, fontweight="bold")
    ax.set_ylabel(f"True Class Index (0–{len(cm_names) - 1})", fontsize=11, fontweight="bold")
    ax.set_title(f"Full {len(cm_names)}x{len(cm_names)} Test Confusion Matrix", fontsize=13, fontweight="bold")

    plt.tight_layout()
    plt.savefig("confusion_matrix_full.png", dpi=220)
    plt.close(fig)
    print("Saved confusion_matrix_focus.png and confusion_matrix_full.png")


def load_training_history(json_path="training_history.json", log_path="train_log.txt"):
    """Load epoch metrics from training_history.json, a console log file, or built-in log."""
    if os.path.exists(json_path):
        data = json.load(open(json_path))
        return (
            [d["epoch"] for d in data],
            [d["loss"] for d in data],
            [d["val_acc"] for d in data],
            [d["val_f1"] for d in data],
        )

    text = open(log_path).read() if os.path.exists(log_path) else DEFAULT_LOG
    pattern = re.compile(r"epoch\s+(\d+)\s+loss\s+([\d.]+)\s+val acc\s+([\d.]+)\s+val macro-F1\s+([\d.]+)")
    epochs, losses, val_accs, val_f1s = [], [], [], []
    for m in pattern.finditer(text):
        epochs.append(int(m.group(1)))
        losses.append(float(m.group(2)))
        val_accs.append(float(m.group(3)))
        val_f1s.append(float(m.group(4)))
    return epochs, losses, val_accs, val_f1s


def plot_training_curves(epochs, losses, val_accs, val_f1s):
    """Save side-by-side Training Loss and Validation Accuracy / Macro-F1 curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left panel: Training Loss
    ax1.plot(epochs, losses, marker="o", linewidth=2, color="#d95f02", label="Batch Training Loss")
    ax1.set_title("Training Loss vs. Epoch", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    # Right panel: Validation Top-1 Accuracy & Macro-F1
    ax2.plot(epochs, [a * 100 for a in val_accs], marker="o", linewidth=2, color="#1b9e77", label="Val Top-1 Acc (%)")
    ax2.plot(epochs, [f * 100 for f in val_f1s], marker="s", linewidth=2, color="#7570b3", label="Val Macro-F1 (%)")

    best_idx = int(np.argmax(val_f1s))
    ax2.annotate(
        f"Best F1: {val_f1s[best_idx]*100:.1f}% (ep {epochs[best_idx]})",
        xy=(epochs[best_idx], val_f1s[best_idx] * 100),
        xytext=(max(1, epochs[best_idx] - 22), val_f1s[best_idx] * 100 - 10),
        arrowprops=dict(arrowstyle="->", color="#333333"),
        fontsize=9.5,
        fontweight="bold",
    )

    ax2.set_title("Validation Accuracy & Macro-F1 vs. Epoch", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Score (%)", fontsize=11)
    ax2.set_ylim(0, 100)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=200)
    plt.close(fig)
    print("Saved training_curves.png")


def main():
    cm_path = "conformer_confusion_matrix.csv"
    report_path = "conformer_classification_report.txt"

    if not os.path.exists(cm_path):
        raise SystemExit(f"Could not find {cm_path}. Run this script from src/ where your model outputs are saved.")

    cm_names, cm = load_confusion_matrix(cm_path)
    report_metrics = parse_classification_report(report_path)

    inspect_signs(INSPECT_WORDS, cm_names, cm, report_metrics)
    plot_confusion_matrices(cm_names, cm, INSPECT_WORDS)

    epochs, losses, val_accs, val_f1s = load_training_history()
    if epochs:
        plot_training_curves(epochs, losses, val_accs, val_f1s)


if __name__ == "__main__":
    main()