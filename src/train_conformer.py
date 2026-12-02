"""
train_conformer.py  -  low-memory 1D-CNN + Transformer (Conformer) encoder on 50 ASL signs (3D).

Run from src/:
    python train_conformer.py
"""
import gc
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

TARGET_SIGNS = [
    # Original 10
    "hello", "thankyou", "please", "yes", "no",
    "drink", "look", "wait", "cat", "pizza",
    # Greetings & people (8)
    "sorry", "fine", "mom", "dad", "friend", "family", "boy", "girl",
    # Core verbs (12)
    "want", "need", "like", "love", "help", "go",
    "come", "eat", "see", "play", "sleep", "stop",
    # Questions (5)
    "what", "where", "who", "why", "how",
    # States & modifiers (8)
    "good", "bad", "happy", "sad", "hungry", "thirsty", "tired", "more",
    # Time & everyday nouns (7)
    "now", "later", "today", "water", "dog", "home", "bathroom",
]

SEED = 0
EPOCHS = 65
BATCH = 64
LR = 2.5e-3
DIM = 256
MAX_THREADS = 4     # prevents PyTorch from starving Windows / VS Code UI
MIXUP_PROB = 0.5
MIXUP_ALPHA = 0.2
NOSE_IDX = 52


def split_signers(pid, seed, test_frac=0.2, val_frac=0.15):
    rng = np.random.default_rng(seed)
    s = rng.permutation(np.unique(pid))
    n_test = max(1, int(round(len(s) * test_frac)))
    n_val = max(1, int(round(len(s) * val_frac)))
    test_mask = np.isin(pid, s[:n_test])
    val_mask = np.isin(pid, s[n_test:n_test + n_val])
    return ~(test_mask | val_mask), val_mask, test_mask


def mirror_3d(x):
    out = x.copy()
    out[..., 0] *= -1.0
    lh, rh = out[..., 0:21, :].copy(), out[..., 21:42, :].copy()
    out[..., 0:21, :], out[..., 21:42, :] = rh, lh
    for a, b in ((42, 43), (44, 45), (46, 47)):
        t = out[..., a, :].copy()
        out[..., a, :], out[..., b, :] = out[..., b, :], t
    fr, fl = out[..., 56:90, :].copy(), out[..., 90:124, :].copy()
    out[..., 56:90, :], out[..., 90:124, :] = fl, fr
    return out


def augment_one(x, log_len, rng):
    T = x.shape[0]
    if rng.random() < 0.5:
        x = mirror_3d(x)

    ratio = rng.uniform(0.72, 1.0)
    L = int(round(ratio * T))
    start = int(rng.integers(0, T - L + 1))
    x = x[np.linspace(start, start + L - 1, T).round().astype(int)]
    log_len = np.float32(np.log1p(np.expm1(log_len) * ratio))

    mask = (np.abs(x).sum(-1, keepdims=True) > 0).astype(np.float32)
    if rng.random() < 0.35:
        d_len = int(rng.integers(2, 4))
        d_start = int(rng.integers(0, T - d_len + 1))
        mask[d_start:d_start + d_len] = 0.0

    ang = np.deg2rad(rng.uniform(-12, 12))
    c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    x = (x @ R.T) * rng.uniform(0.85, 1.15)
    x = x + rng.uniform(-0.08, 0.08, size=(1, 1, 3)).astype(np.float32)
    x = x + rng.normal(0, 0.01, size=x.shape).astype(np.float32)
    return (x * mask).astype(np.float32), log_len


def features_3d(x, log_lens):
    """x: (N, T, 124, 3), log_lens: (N,) -> (N, T, 1006) features."""
    N, T = x.shape[:2]
    pos = x.reshape(N, T, 372)
    lm_valid = (np.abs(x).sum(-1) > 0)
    present = np.stack([
        lm_valid[:, :, 0],
        lm_valid[:, :, 21],
        lm_valid[:, :, NOSE_IDX],
    ], axis=-1).astype(np.float32)

    lh, rh = x[:, :, 0:21, :], x[:, :, 21:42, :]
    rel_l = (lh - lh[:, :, :1, :]) * present[:, :, 0, None, None]
    rel_r = (rh - rh[:, :, :1, :]) * present[:, :, 1, None, None]
    rel = np.concatenate([rel_l, rel_r], axis=2).reshape(N, T, 126)

    scale_l = np.linalg.norm(rel_l[:, :, 9, :], axis=-1, keepdims=True)[..., None]
    scale_r = np.linalg.norm(rel_r[:, :, 9, :], axis=-1, keepdims=True)[..., None]
    norm_l = np.where(scale_l > 1e-3, rel_l / np.maximum(scale_l, 1e-3), 0.0)
    norm_r = np.where(scale_r > 1e-3, rel_r / np.maximum(scale_r, 1e-3), 0.0)
    norm_hand = np.concatenate([norm_l, norm_r], axis=2).reshape(N, T, 126)

    nose = x[:, :, NOSE_IDX, :]
    l_to_nose = np.where((present[:, :, 0] > 0)[..., None] & (present[:, :, 2] > 0)[..., None],
                         lh[:, :, 0, :] - nose, 0.0)
    r_to_nose = np.where((present[:, :, 1] > 0)[..., None] & (present[:, :, 2] > 0)[..., None],
                         rh[:, :, 0, :] - nose, 0.0)
    face_rel = np.concatenate([l_to_nose, r_to_nose], axis=-1)

    both_valid = (lm_valid[:, 1:] & lm_valid[:, :-1])[..., None]
    vel4 = np.zeros_like(x)
    vel4[:, 1:] = np.where(both_valid, x[:, 1:] - x[:, :-1], 0.0)
    vel = vel4.reshape(N, T, 372)

    dur = np.broadcast_to(log_lens[:, None, None], (N, T, 1)).astype(np.float32)
    return np.concatenate([pos, rel, norm_hand, face_rel, vel, present, dur], axis=2).astype(np.float32)


def compute_stats_chunked(X, lengths, idx_arr, chunk=512):
    """Compute feature mean/std in small 512-clip chunks to keep RAM minimal."""
    n_total = 0
    feat_sum = None
    feat_sq_sum = None
    for i in range(0, len(idx_arr), chunk):
        sub = idx_arr[i:i + chunk]
        f = features_3d(X[sub], lengths[sub]).astype(np.float64)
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


class ConformerBlock(nn.Module):
    def __init__(self, dim, heads=4, kernel_size=5, dropout=0.25):
        super().__init__()
        self.conv_norm = nn.LayerNorm(dim)
        self.conv_mod = nn.Sequential(
            nn.Conv1d(dim, dim * 2, kernel_size=1),
            nn.GLU(dim=1),
            nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Conv1d(dim, dim, kernel_size=1),
            nn.Dropout(dropout),
        )
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        z = self.conv_norm(x).transpose(1, 2)
        x = x + self.conv_mod(z).transpose(1, 2)
        z = self.attn_norm(x)
        x = x + self.attn_drop(self.attn(z, z, z, need_weights=False)[0])
        x = x + self.ff(self.ff_norm(x))
        return x


class AttentionPool1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, h):
        return (h * torch.softmax(self.score(h), dim=1)).sum(dim=1)


class ASLConformer(nn.Module):
    def __init__(self, n_in, n_classes, dim=DIM, layers=3, dropout=0.25):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(n_in, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, 32, dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.blocks = nn.ModuleList([
            ConformerBlock(dim, heads=4, kernel_size=5, dropout=dropout) for _ in range(layers)
        ])
        self.attn_pool = AttentionPool1d(dim)
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Dropout(0.45),
            nn.Linear(dim * 3, n_classes),
        )

    def forward(self, x):
        h = self.inp(x) + self.pos_emb
        for blk in self.blocks:
            h = blk(h)
        pooled = torch.cat([h.mean(1), h.max(1).values, self.attn_pool(h)], dim=1)
        return self.head(pooled)


def predict_probs(model, X, lengths, idx_arr, mu_t, sd_t, dev, batch_size=256, time_idx=None, len_scale=1.0):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx_arr), batch_size):
            sub = idx_arr[i:i + batch_size]
            xb = X[sub] if time_idx is None else X[sub][:, time_idx]
            lb = lengths[sub] if len_scale == 1.0 else np.log1p(np.expm1(lengths[sub]) * len_scale).astype(np.float32)
            fb = (torch.tensor(features_3d(xb, lb), device=dev) - mu_t) / sd_t
            out.append(torch.softmax(model(fb), 1).cpu())
    return torch.cat(out).numpy()


def load_50_class_dataset():
    cache_x = "processed/X_50.npy"
    cache_meta = "processed/meta_50.npz"
    cache_labels = "processed/labels_50.json"

    if os.path.exists(cache_x) and os.path.exists(cache_meta) and os.path.exists(cache_labels):
        print("Loading cached 50-class dataset from processed/X_50.npy...", flush=True)
        X = np.load(cache_x).reshape(-1, 32, 124, 3)
        meta = np.load(cache_meta)
        labels = json.load(open(cache_labels))
        return X, meta["lengths"], meta["y"], meta["pid"], labels

    print("Extracting 50 target classes from processed/X.npy in 1,000-row chunks (one-time)...", flush=True)
    X_mmap = np.load("processed/X.npy", mmap_mode="r")
    if X_mmap.shape[-1] != 372:
        raise SystemExit(f"Expected X.npy with 372 features/frame, got {X_mmap.shape}. Run preprocess.py first.")

    lengths_all = np.load("processed/lengths.npy")
    y_all = np.load("processed/y.npy")
    pid_all = np.load("processed/participants.npy")
    orig_labels = json.load(open("processed/labels.json"))

    target_set = set(TARGET_SIGNS)
    labels = sorted([lbl for lbl in orig_labels if lbl in target_set])
    remap = {orig_labels.index(lbl): new_i for new_i, lbl in enumerate(labels)}

    keep_rows = np.flatnonzero(np.isin(y_all, list(remap.keys())))
    X = np.empty((len(keep_rows), 32, 372), dtype=np.float32)
    for s in range(0, len(keep_rows), 1000):
        sl = slice(s, min(s + 1000, len(keep_rows)))
        X[sl] = X_mmap[keep_rows[sl]]

    del X_mmap
    gc.collect()

    lengths = lengths_all[keep_rows].astype(np.float32)
    y = np.array([remap[int(old_y)] for old_y in y_all[keep_rows]], dtype=np.int64)
    pid = pid_all[keep_rows].astype(np.int64)

    np.save(cache_x, X)
    np.savez(cache_meta, lengths=lengths, y=y, pid=pid)
    with open(cache_labels, "w") as fh:
        json.dump(labels, fh)

    print(f"Saved cached 50-class subset ({len(y)} clips) to {cache_x}", flush=True)
    return X.reshape(-1, 32, 124, 3), lengths, y, pid, labels


def main():
    t0 = time.time()
    torch.set_num_threads(min(MAX_THREADS, os.cpu_count() or MAX_THREADS))
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev} | cpu threads: {torch.get_num_threads()}", flush=True)

    X, lengths, y, pid, labels = load_50_class_dataset()
    n_cls = len(labels)

    tr, va, te = split_signers(pid, SEED)
    tr_idx = np.flatnonzero(tr)
    va_idx = np.flatnonzero(va)
    te_idx = np.flatnonzero(te)
    print(f"classes: {n_cls} | train {len(tr_idx)} | val {len(va_idx)} | test {len(te_idx)} examples", flush=True)

    print("Computing feature mean/std...", flush=True)
    mu, sd = compute_stats_chunked(X, lengths, tr_idx, chunk=512)
    mu_t = torch.tensor(mu, dtype=torch.float32, device=dev)
    sd_t = torch.tensor(sd, dtype=torch.float32, device=dev)

    ytr = y[tr_idx]
    yva = y[va_idx]
    yte = y[te_idx]
    counts = np.bincount(ytr, minlength=n_cls).astype(np.float32)
    w = (counts.max() / np.maximum(counts, 1)) ** 0.5

    model = ASLConformer(mu.shape[2], n_cls, dim=DIM).to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, device=dev), label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=EPOCHS * int(np.ceil(len(tr_idx) / BATCH))
    )
    yt = torch.tensor(ytr, device=dev)

    print("Starting training...", flush=True)
    best_f1, best_state = -1.0, None
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = rng.permutation(len(tr_idx))
        last_loss = 0.0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            batch_rows = tr_idx[b]
            aug_pairs = [augment_one(X[j], lengths[j], rng) for j in batch_rows]
            bx = np.stack([p[0] for p in aug_pairs])
            bl = np.array([p[1] for p in aug_pairs], dtype=np.float32)
            fb = (torch.tensor(features_3d(bx, bl), device=dev) - mu_t) / sd_t
            yb = yt[b]

            opt.zero_grad()
            if rng.random() < MIXUP_PROB and len(b) > 1:
                lam = float(rng.beta(MIXUP_ALPHA, MIXUP_ALPHA))
                mix_idx = torch.randperm(len(b), device=dev)
                fb = lam * fb + (1.0 - lam) * fb[mix_idx]
                logits = model(fb)
                loss = lam * loss_fn(logits, yb) + (1.0 - lam) * loss_fn(logits, yb[mix_idx])
            else:
                loss = loss_fn(model(fb), yb)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            last_loss = loss.item()

        p = predict_probs(model, X, lengths, va_idx, mu_t, sd_t, dev).argmax(1)
        f1 = f1_score(yva, p, average="macro")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"state": best_state, "mu": mu, "sd": sd, "labels": labels, "dim": DIM}, "conformer_model.pt")
        if ep % 5 == 0 or ep == 1:
            print(f"epoch {ep:2d}  loss {last_loss:.3f}  val acc {accuracy_score(yva, p):.3f}  "
                  f"val macro-F1 {f1:.3f}  ({(time.time()-t0)/60:.1f}m)", flush=True)

    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    idx_tta = np.linspace(1, 30, 32).round().astype(int)
    prob_orig = predict_probs(model, X, lengths, te_idx, mu_t, sd_t, dev)
    prob_crop = predict_probs(model, X, lengths, te_idx, mu_t, sd_t, dev, time_idx=idx_tta, len_scale=30.0 / 32.0)
    prob = 0.5 * (prob_orig + prob_crop)
    pred = prob.argmax(1)

    top3 = np.mean([yte[i] in np.argsort(prob[i])[-3:] for i in range(len(yte))])
    top5 = np.mean([yte[i] in np.argsort(prob[i])[-5:] for i in range(len(yte))])

    present = sorted(set(yte) | set(pred))
    names = [labels[i] for i in present]
    print(f"\nTEST  top-1 acc {accuracy_score(yte, pred):.3f}   top-3 acc {top3:.3f}   top-5 acc {top5:.3f}   "
          f"macro-F1 {f1_score(yte, pred, average='macro'):.3f}   (best val macro-F1 {best_f1:.3f})\n", flush=True)

    report = classification_report(yte, pred, labels=present, target_names=names, zero_division=0)
    with open("conformer_classification_report.txt", "w") as fh:
        fh.write(report)

    cm = confusion_matrix(yte, pred, labels=present)
    np.savetxt("conformer_confusion_matrix.csv", cm, fmt="%d", delimiter=",", header=",".join(names), comments="")

    pairs = []
    for r in range(len(names)):
        for c in range(len(names)):
            if r != c and cm[r, c] > 0:
                pairs.append((cm[r, c], names[r], names[c]))
    pairs.sort(reverse=True)
    print("Top 15 confused sign pairs (true -> predicted):")
    for cnt, t_name, p_name in pairs[:15]:
        print(f"  {t_name:14s} -> {p_name:14s} ({cnt})")

    print(f"\nsaved conformer_model.pt (50 classes), conformer_classification_report.txt, "
          f"and conformer_confusion_matrix.csv in {(time.time() - t0)/60:.1f} min")


if __name__ == "__main__":
    main()