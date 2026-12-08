# Trains 1D-CNN on 10 ASL signs for model comparison
# Run after preprocess.py, from the src/ folder:    python train_cnn.py

import json
import os
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

SEED = 0
EPOCHS = 120
BATCH = 64
LR = 2e-3


# ------------------------------------------------------------------ data helpers
def split_signers(pid, seed, test_frac=0.2, val_frac=0.15):
    rng = np.random.default_rng(seed)
    s = rng.permutation(np.unique(pid))
    n_test = max(1, int(round(len(s) * test_frac)))
    n_val = max(1, int(round(len(s) * val_frac)))
    test_mask = np.isin(pid, s[:n_test])
    val_mask = np.isin(pid, s[n_test:n_test + n_val])
    return ~(test_mask | val_mask), val_mask, test_mask


def mirror(x4):
    """Flip left<->right. x4 has shape (..., 48, 2)."""
    out = x4.copy()
    out[..., 0] *= -1
    lh = out[..., 0:21, :].copy()
    rh = out[..., 21:42, :].copy()
    out[..., 0:21, :] = rh
    out[..., 21:42, :] = lh
    for a, b in ((42, 43), (44, 45), (46, 47)):
        t = out[..., a, :].copy()
        out[..., a, :] = out[..., b, :]
        out[..., b, :] = t
    return out


def augment_one(x4, rng):
    """x4: (T, 48, 2) -> augmented copy. Undetected points (all zero) stay zero."""
    T = x4.shape[0]
    if rng.random() < 0.5:
        x4 = mirror(x4)
    L = int(rng.integers(int(0.7 * T), T + 1))
    start = int(rng.integers(0, T - L + 1))
    x4 = x4[np.linspace(start, start + L - 1, T).round().astype(int)]

    mask = (np.abs(x4).sum(-1, keepdims=True) > 0).astype(np.float32)
    ang = np.deg2rad(rng.uniform(-10, 10))
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float32)
    x4 = (x4 @ R.T) * rng.uniform(0.85, 1.15)
    x4 = x4 + rng.uniform(-0.1, 0.1, size=(1, 1, 2)).astype(np.float32)
    x4 = x4 + rng.normal(0, 0.01, size=x4.shape).astype(np.float32)
    return (x4 * mask).astype(np.float32)


def features(x4):
    """x4: (N, T, 48, 2) -> (N, T, 278) features."""
    N, T = x4.shape[:2]
    pos = x4.reshape(N, T, 96)
    present = (np.abs(x4[:, :, [0, 21], :]).sum(-1) > 0)
    lh, rh = x4[:, :, 0:21, :], x4[:, :, 21:42, :]
    rel_l = (lh - lh[:, :, :1, :]) * present[:, :, 0, None, None]
    rel_r = (rh - rh[:, :, :1, :]) * present[:, :, 1, None, None]
    rel = np.concatenate([rel_l, rel_r], axis=2).reshape(N, T, 84)
    vel = np.zeros_like(pos)
    vel[:, 1:] = pos[:, 1:] - pos[:, :-1]
    return np.concatenate([pos, rel, vel, present.astype(np.float32)], axis=2).astype(np.float32)


# ------------------------------------------------------------------ 1D-CNN model
def build_model(n_in, n_classes):
    import torch
    import torch.nn as nn

    class TemporalCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(n_in, 128, kernel_size=3, padding=1),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.2),

                nn.Conv1d(128, 256, kernel_size=3, padding=1),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(0.3),

                nn.Conv1d(256, 256, kernel_size=5, padding=2),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(0.3),
            )
            self.head = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(512, n_classes),
            )

        def forward(self, x):
            # x: (B, T, F) -> Conv1d expects (B, F, T)
            h = self.net(x.transpose(1, 2))
            pooled = torch.cat([h.mean(dim=2), h.max(dim=2).values], dim=1)
            return self.head(pooled)

    return TemporalCNN()


def main():
    import torch
    import torch.nn as nn

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)

    X = np.load("processed/X.npy").reshape(-1, 32, 48, 2)
    y = np.load("processed/y.npy")
    pid = np.load("processed/participants.npy")
    labels = json.load(open("processed/labels.json"))
    n_cls = len(labels)

    tr, va, te = split_signers(pid, SEED)
    print(f"train {tr.sum()} | val {va.sum()} | test {te.sum()} examples "
          f"(split by signer: {len(np.unique(pid[tr]))}/{len(np.unique(pid[va]))}/{len(np.unique(pid[te]))})")

    Ftr_clean = features(X[tr])
    mu = Ftr_clean.mean((0, 1), keepdims=True)
    sd = Ftr_clean.std((0, 1), keepdims=True) + 1e-6
    norm = lambda F: torch.tensor((F - mu) / sd, dtype=torch.float32)
    Fva, Fte = norm(features(X[va])), norm(features(X[te]))

    counts = np.bincount(y[tr], minlength=n_cls).astype(np.float32)
    w = (counts.max() / np.maximum(counts, 1)) ** 0.5
    model = build_model(Ftr_clean.shape[2], n_cls).to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, device=dev), label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=EPOCHS * int(np.ceil(tr.sum() / BATCH)))

    def predict(F):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(F), 256):
                out.append(torch.softmax(model(F[i:i + 256].to(dev)), 1).cpu())
        return torch.cat(out).numpy()

    Xtr, ytr = X[tr], y[tr]
    best_f1, best_state = -1, None
    for ep in range(1, EPOCHS + 1):
        model.train()
        Faug = norm(features(np.stack([augment_one(x, rng) for x in Xtr])))
        yt = torch.tensor(ytr)
        perm = torch.randperm(len(yt))
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Faug[b].to(dev)), yt[b].to(dev))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        p = predict(Fva).argmax(1)
        f1 = f1_score(y[va], p, average="macro")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == 1:
            print(f"epoch {ep:3d}  loss {loss.item():.3f}  val acc {accuracy_score(y[va], p):.3f}  "
                  f"val macro-F1 {f1:.3f}")

    model.load_state_dict(best_state)
    crops = [(0, 31), (2, 29), (0, 28), (3, 31)]
    prob = 0
    for a, b in crops:
        Xc = X[te][:, np.linspace(a, b, 32).round().astype(int)]
        prob = prob + 0.5 * (predict(norm(features(Xc))) + predict(norm(features(mirror(Xc)))))
    prob = prob / len(crops)
    pred = prob.argmax(1)
    yte = y[te]
    present = sorted(set(yte) | set(pred))
    names = [labels[i] for i in present]

    header = (f"TEST  accuracy {accuracy_score(yte, pred):.3f}   "
              f"macro-F1 {f1_score(yte, pred, average='macro'):.3f}   "
              f"(best val macro-F1 {best_f1:.3f})\n")
    report = classification_report(yte, pred, labels=present, target_names=names, zero_division=0)
    print("\n" + header)
    print(report)

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cnn_classification_report.txt"), "w") as fh:
        fh.write(header + "\n" + report)

    cm = confusion_matrix(yte, pred, labels=present)
    np.savetxt("cnn_confusion_matrix.csv", cm, fmt="%d", delimiter=",", header=",".join(names), comments="")
    torch.save({"state": best_state, "mu": mu, "sd": sd, "labels": labels}, "cnn_model.pt")
    print("saved cnn_model.pt, cnn_confusion_matrix.csv, cnn_classification_report.txt")


if __name__ == "__main__":
    main()