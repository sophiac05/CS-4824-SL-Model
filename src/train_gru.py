"""
train_gru.py  -  bidirectional GRU with attention pooling on all 250 ASL signs.

Run from src/:
    python train_gru.py
"""
import json
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

SEED = 0
EPOCHS = 90
BATCH = 64
LR = 2e-3
HID = 256


def split_signers(pid, seed, test_frac=0.2, val_frac=0.15):
    rng = np.random.default_rng(seed)
    s = rng.permutation(np.unique(pid))
    n_test = max(1, int(round(len(s) * test_frac)))
    n_val = max(1, int(round(len(s) * val_frac)))
    test_mask = np.isin(pid, s[:n_test])
    val_mask = np.isin(pid, s[n_test:n_test + n_val])
    return ~(test_mask | val_mask), val_mask, test_mask


def mirror(x4):
    out = x4.copy()
    out[..., 0] *= -1
    lh, rh = out[..., 0:21, :].copy(), out[..., 21:42, :].copy()
    out[..., 0:21, :], out[..., 21:42, :] = rh, lh
    for a, b in ((42, 43), (44, 45), (46, 47)):
        t = out[..., a, :].copy()
        out[..., a, :], out[..., b, :] = out[..., b, :], t
    return out


def augment_one(x4, rng):
    T = x4.shape[0]
    if rng.random() < 0.5:
        x4 = mirror(x4)
    L = int(rng.integers(int(0.7 * T), T + 1))
    start = int(rng.integers(0, T - L + 1))
    x4 = x4[np.linspace(start, start + L - 1, T).round().astype(int)]

    mask = (np.abs(x4).sum(-1, keepdims=True) > 0).astype(np.float32)
    ang = np.deg2rad(rng.uniform(-12, 12))
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float32)
    x4 = (x4 @ R.T) * rng.uniform(0.85, 1.15)
    x4 = x4 + rng.uniform(-0.1, 0.1, size=(1, 1, 2)).astype(np.float32)
    x4 = x4 + rng.normal(0, 0.01, size=x4.shape).astype(np.float32)
    return (x4 * mask).astype(np.float32)


def features(x4):
    """x4: (N, T, 48, 2) -> (N, T, 362) features."""
    N, T = x4.shape[:2]
    pos = x4.reshape(N, T, 96)
    lm_valid = (np.abs(x4).sum(-1) > 0)
    present = (np.abs(x4[:, :, [0, 21], :]).sum(-1) > 0)

    lh, rh = x4[:, :, 0:21, :], x4[:, :, 21:42, :]
    rel_l = (lh - lh[:, :, :1, :]) * present[:, :, 0, None, None]
    rel_r = (rh - rh[:, :, :1, :]) * present[:, :, 1, None, None]
    rel = np.concatenate([rel_l, rel_r], axis=2).reshape(N, T, 84)

    # Palm-normalized hand shape (distance-invariant)
    scale_l = np.linalg.norm(rel_l[:, :, 9, :], axis=-1, keepdims=True)[..., None]
    scale_r = np.linalg.norm(rel_r[:, :, 9, :], axis=-1, keepdims=True)[..., None]
    norm_l = np.where(scale_l > 1e-3, rel_l / np.maximum(scale_l, 1e-3), 0.0)
    norm_r = np.where(scale_r > 1e-3, rel_r / np.maximum(scale_r, 1e-3), 0.0)
    norm_hand = np.concatenate([norm_l, norm_r], axis=2).reshape(N, T, 84)

    # Clean velocity (zeroed when a hand appears/disappears)
    both_valid = (lm_valid[:, 1:] & lm_valid[:, :-1])[..., None]
    vel4 = np.zeros_like(x4)
    vel4[:, 1:] = np.where(both_valid, x4[:, 1:] - x4[:, :-1], 0.0)
    vel = vel4.reshape(N, T, 96)

    return np.concatenate([pos, rel, norm_hand, vel, present.astype(np.float32)], axis=2).astype(np.float32)


def compute_stats_chunked(X_arr, chunk=4096):
    """Compute feature mean and std in chunks to avoid high peak RAM."""
    n_total = 0
    feat_sum = None
    feat_sq_sum = None
    for i in range(0, len(X_arr), chunk):
        f = features(X_arr[i:i + chunk]).astype(np.float64)
        if feat_sum is None:
            feat_sum = np.zeros((1, f.shape[1], f.shape[2]), dtype=np.float64)
            feat_sq_sum = np.zeros((1, f.shape[1], f.shape[2]), dtype=np.float64)
        feat_sum += f.sum(axis=0, keepdims=True)
        feat_sq_sum += (f ** 2).sum(axis=0, keepdims=True)
        n_total += len(f)
    mu = (feat_sum / n_total).astype(np.float32)
    var = np.maximum(feat_sq_sum / n_total - (feat_sum / n_total) ** 2, 0.0)
    sd = (np.sqrt(var) + 1e-6).astype(np.float32)
    return mu, sd


class AttentionPool1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, h):
        return (h * torch.softmax(self.score(h), dim=1)).sum(dim=1)


def build_model(n_in, n_classes):
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(n_in, HID), nn.LayerNorm(HID), nn.GELU(), nn.Dropout(0.25))
            self.gru = nn.GRU(HID, HID, num_layers=3, batch_first=True, bidirectional=True, dropout=0.35)
            self.attn = AttentionPool1d(HID * 2)
            self.head = nn.Sequential(nn.LayerNorm(HID * 6), nn.Dropout(0.45), nn.Linear(HID * 6, n_classes))

        def forward(self, x):
            h, _ = self.gru(self.inp(x))
            return self.head(torch.cat([h.mean(1), h.max(1).values, self.attn(h)], dim=1))

    return Net()


def main():
    t0 = time.time()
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
    print(f"classes: {n_cls} | train {tr.sum()} | val {va.sum()} | test {te.sum()} examples")

    mu, sd = compute_stats_chunked(X[tr])
    norm_np = lambda F: torch.tensor((F - mu) / sd, dtype=torch.float32)
    Fva = norm_np(features(X[va]))
    Fte = norm_np(features(X[te]))

    counts = np.bincount(y[tr], minlength=n_cls).astype(np.float32)
    w = (counts.max() / np.maximum(counts, 1)) ** 0.5
    model = build_model(mu.shape[2], n_cls).to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, device=dev), label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=EPOCHS * int(np.ceil(tr.sum() / BATCH))
    )

    def predict(F):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(F), 256):
                out.append(torch.softmax(model(F[i:i + 256].to(dev)), 1).cpu())
        return torch.cat(out).numpy()

    Xtr, ytr = X[tr], y[tr]
    mu_t = torch.tensor(mu, dtype=torch.float32, device=dev)
    sd_t = torch.tensor(sd, dtype=torch.float32, device=dev)
    yt = torch.tensor(ytr, device=dev)

    best_f1, best_state = -1.0, None
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = rng.permutation(len(ytr))
        last_loss = 0.0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            batch_aug = np.stack([augment_one(Xtr[j], rng) for j in b])
            fb = (torch.tensor(features(batch_aug), device=dev) - mu_t) / sd_t
            opt.zero_grad()
            loss = loss_fn(model(fb), yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            last_loss = loss.item()

        p = predict(Fva).argmax(1)
        f1 = f1_score(y[va], p, average="macro")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"state": best_state, "mu": mu, "sd": sd, "labels": labels, "hid": HID}, "gru_model.pt")
        if ep % 5 == 0 or ep == 1:
            print(f"epoch {ep:3d}  loss {last_loss:.3f}  val acc {accuracy_score(y[va], p):.3f}  "
                  f"val macro-F1 {f1:.3f}  ({(time.time() - t0)/60:.1f}m)")

    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    prob = predict(Fte)
    pred = prob.argmax(1)
    yte = y[te]
    top3 = np.mean([yte[i] in np.argsort(prob[i])[-3:] for i in range(len(yte))])
    top5 = np.mean([yte[i] in np.argsort(prob[i])[-5:] for i in range(len(yte))])

    present = sorted(set(yte) | set(pred))
    names = [labels[i] for i in present]
    print(f"\nTEST  top-1 acc {accuracy_score(yte, pred):.3f}   top-3 acc {top3:.3f}   top-5 acc {top5:.3f}   "
          f"macro-F1 {f1_score(yte, pred, average='macro'):.3f}   (best val macro-F1 {best_f1:.3f})\n")

    report = classification_report(yte, pred, labels=present, target_names=names, zero_division=0)
    with open("gru_classification_report.txt", "w") as fh:
        fh.write(report)

    cm = confusion_matrix(yte, pred, labels=present)
    np.savetxt("gru_confusion_matrix.csv", cm, fmt="%d", delimiter=",", header=",".join(names), comments="")

    pairs = []
    for r in range(len(names)):
        for c in range(len(names)):
            if r != c and cm[r, c] > 0:
                pairs.append((cm[r, c], names[r], names[c]))
    pairs.sort(reverse=True)
    print("Top 20 confused sign pairs (true -> predicted):")
    for cnt, t_name, p_name in pairs[:20]:
        print(f"  {t_name:14s} -> {p_name:14s} ({cnt})")

    print(f"\nsaved gru_model.pt ({n_cls} classes), gru_classification_report.txt, and gru_confusion_matrix.csv "
          f"in {(time.time() - t0)/60:.1f} min")


if __name__ == "__main__":
    main()