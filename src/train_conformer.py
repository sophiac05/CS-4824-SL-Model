"""
train_conformer.py  -  memory-streaming Multi-Branch 3D Conformer on all 250 Kaggle ASL signs.

Run from src/:
    python train_conformer.py
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

SEED = 0
EPOCHS = 65
BATCH = 64
LR = 2.5e-3
DIM = 256
MAX_THREADS = 4     # keeps Windows UI responsive during CPU training
MIXUP_PROB = 0.5
MIXUP_ALPHA = 0.2
NOSE_IDX = 52       # nose tip in the 124-landmark layout

# Directed parent -> child bone edges along the 21-point MediaPipe hand skeleton
BONE_PARENTS = [0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
BONE_CHILDREN = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]

# Feature slice widths produced by features_3d_torch()
LH_DIM = 379
RH_DIM = 379
PF_DIM = 740
TOTAL_FEAT_DIM = LH_DIM + RH_DIM + PF_DIM  # 1,504


def split_signers(pid, seed, test_frac=0.2, val_frac=0.15):
    rng = np.random.default_rng(seed)
    s = rng.permutation(np.unique(pid))
    n_test = max(1, int(round(len(s) * test_frac)))
    n_val = max(1, int(round(len(s) * val_frac)))
    test_mask = np.isin(pid, s[:n_test])
    val_mask = np.isin(pid, s[n_test:n_test + n_val])
    return ~(test_mask | val_mask), val_mask, test_mask


def repair_short_gaps(x, max_gap=3):
    """Linearly interpolate brief 1-3 frame zero-filled dropouts per landmark in x: (T, 124, 3)."""
    out = x.copy()
    valid = (np.abs(out).sum(axis=-1) > 0)  # (T, 124)
    has_missing = ~valid.all(axis=0)
    has_enough = valid.sum(axis=0) >= 2
    cols = np.flatnonzero(has_missing & has_enough)
    if len(cols) == 0:
        return out

    t_grid = np.arange(out.shape[0])
    for j in cols:
        v = valid[:, j]
        v_idx = t_grid[v]
        # Only fill interior gaps of length <= max_gap so long absences stay 0
        m_idx = t_grid[(~v) & (t_grid > v_idx[0]) & (t_grid < v_idx[-1])]
        if len(m_idx) == 0:
            continue
        pos = np.searchsorted(v_idx, m_idx)
        gap_lens = v_idx[pos] - v_idx[pos - 1] - 1
        fill = m_idx[gap_lens <= max_gap]
        if len(fill) > 0:
            for c in range(3):
                out[fill, j, c] = np.interp(fill, v_idx, out[v_idx, j, c])
    return out


def mirror_3d(x):
    """Exact left-right anatomical mirror for (T, 124, 3)."""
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
    """3D spatio-temporal augmentation for one clip x: (T, 124, 3)."""
    x = repair_short_gaps(x, max_gap=3)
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


def features_3d_torch(x, log_lens):
    """
    Vectorized PyTorch 3D biomechanical feature extractor.
    x: (B, T, 124, 3), log_lens: (B,) -> (B, T, 1504) grouped as [LeftHand | RightHand | PoseFace].
    """
    B, T = x.shape[:2]
    lm_valid = x.abs().sum(dim=-1) > 0  # (B, T, 124)
    present_l = lm_valid[:, :, 0:1].float()     # (B, T, 1)
    present_r = lm_valid[:, :, 21:22].float()   # (B, T, 1)
    present_n = lm_valid[:, :, NOSE_IDX:NOSE_IDX + 1].float()

    # Masked 3D velocity and 2nd-order acceleration
    both_v = (lm_valid[:, 1:] & lm_valid[:, :-1]).unsqueeze(-1)
    vel = torch.zeros_like(x)
    vel[:, 1:] = torch.where(both_v, x[:, 1:] - x[:, :-1], torch.zeros_like(x[:, 1:]))

    both_a = (lm_valid[:, 2:] & lm_valid[:, 1:-1] & lm_valid[:, :-2]).unsqueeze(-1)
    acc = torch.zeros_like(x)
    acc[:, 2:] = torch.where(both_a, vel[:, 2:] - vel[:, 1:-1], torch.zeros_like(x[:, 2:]))

    nose = x[:, :, NOSE_IDX, :]  # (B, T, 3)

    def hand_branch(sl, pres):
        h_pos = x[:, :, sl, :]                         # (B, T, 21, 3)
        h_vel = vel[:, :, sl, :].reshape(B, T, 63)
        h_acc = acc[:, :, sl, :].reshape(B, T, 63)
        rel = (h_pos - h_pos[:, :, :1, :]) * pres.unsqueeze(-1)
        scale = torch.linalg.norm(rel[:, :, 9, :], dim=-1, keepdim=True).unsqueeze(-1)
        norm_h = torch.where(scale > 1e-3, rel / scale.clamp_min(1e-3), torch.zeros_like(rel))
        bones = (h_pos[:, :, BONE_CHILDREN, :] - h_pos[:, :, BONE_PARENTS, :]) * pres.unsqueeze(-1)
        both_hn = (pres > 0) & (present_n > 0)
        to_nose = torch.where(both_hn, h_pos[:, :, 0, :] - nose, torch.zeros_like(nose))
        return torch.cat([
            h_pos.reshape(B, T, 63),
            rel.reshape(B, T, 63),
            norm_h.reshape(B, T, 63),
            bones.reshape(B, T, 60),
            h_vel,
            h_acc,
            to_nose,
            pres,
        ], dim=-1)  # (B, T, 382)

    lh_feat = hand_branch(slice(0, 21), present_l)
    rh_feat = hand_branch(slice(21, 42), present_r)

    pf_pos = x[:, :, 42:124, :].reshape(B, T, 246)
    pf_vel = vel[:, :, 42:124, :].reshape(B, T, 246)
    pf_acc = acc[:, :, 42:124, :].reshape(B, T, 246)
    dur = log_lens[:, None, None].expand(B, T, 1)
    pf_feat = torch.cat([pf_pos, pf_vel, pf_acc, present_n, dur], dim=-1)  # (B, T, 740)

    return torch.cat([lh_feat, rh_feat, pf_feat], dim=-1)


def compute_stats_streaming(X_mmap, lengths, idx_arr, dev, chunk=512):
    """Stream 512-clip chunks from disk memmap so peak RAM stays under 200 MB."""
    n_total = 0
    feat_sum = None
    feat_sq_sum = None
    with torch.no_grad():
        for i in range(0, len(idx_arr), chunk):
            sub = idx_arr[i:i + chunk]
            xb = np.stack([repair_short_gaps(np.array(X_mmap[j], dtype=np.float32).reshape(32, 124, 3)) for j in sub])
            lb = lengths[sub]
            f = features_3d_torch(torch.tensor(xb, device=dev), torch.tensor(lb, device=dev)).double()
            if feat_sum is None:
                feat_sum = torch.zeros((1, f.shape[1], f.shape[2]), dtype=torch.float64, device=dev)
                feat_sq_sum = torch.zeros((1, f.shape[1], f.shape[2]), dtype=torch.float64, device=dev)
            feat_sum += f.sum(dim=0, keepdim=True)
            feat_sq_sum += (f ** 2).sum(dim=0, keepdim=True)
            n_total += len(f)

    mu = (feat_sum / n_total).float().cpu().numpy()
    var = torch.clamp(feat_sq_sum / n_total - (feat_sum / n_total) ** 2, min=0.0)
    sd = (torch.sqrt(var) + 1e-6).float().cpu().numpy()
    return mu, sd


# ------------------------------------------------------------------ Multi-Branch Conformer
class SqueezeExcite1d(nn.Module):
    def __init__(self, dim, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // reduction),
            nn.SiLU(),
            nn.Linear(dim // reduction, dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: (B, C, T)
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class ConformerBlock(nn.Module):
    def __init__(self, dim, heads=4, kernel_size=5, dropout=0.15):
        super().__init__()
        self.conv_norm = nn.LayerNorm(dim)
        self.conv_mod = nn.Sequential(
            nn.Conv1d(dim, dim * 2, kernel_size=1),
            nn.GLU(dim=1),
            nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            SqueezeExcite1d(dim),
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


class MultiBranchASLConformer(nn.Module):
    def __init__(self, n_classes, dim=DIM, layers=3, dropout=0.15):
        super().__init__()
        b_dim = 96
        self.lh_stem = nn.Sequential(nn.Linear(LH_DIM, b_dim), nn.LayerNorm(b_dim), nn.GELU())
        self.rh_stem = nn.Sequential(nn.Linear(RH_DIM, b_dim), nn.LayerNorm(b_dim), nn.GELU())
        self.pf_stem = nn.Sequential(nn.Linear(PF_DIM, b_dim), nn.LayerNorm(b_dim), nn.GELU())

        self.fuse = nn.Sequential(
            nn.Linear(b_dim * 3, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, 32, dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        self.blocks = nn.ModuleList([
            ConformerBlock(dim, heads=4, kernel_size=5, dropout=dropout) for _ in range(layers)
        ])
        self.attn_pool = AttentionPool1d(dim)
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Dropout(dropout),
            nn.Linear(dim * 3, n_classes),
        )

    def forward(self, x, lh_mask, rh_mask):
        lh = self.lh_stem(x[:, :, :LH_DIM]) * lh_mask
        rh = self.rh_stem(x[:, :, LH_DIM:LH_DIM + RH_DIM]) * rh_mask
        pf = self.pf_stem(x[:, :, LH_DIM + RH_DIM:])

        h = self.fuse(torch.cat([lh, rh, pf], dim=-1)) + self.pos_emb
        for blk in self.blocks:
            h = blk(h)
        pooled = torch.cat([h.mean(1), h.max(1).values, self.attn_pool(h)], dim=1)
        return self.head(pooled)


def set_dropout_rate(model, p):
    """Adjust all Dropout and MultiheadAttention dropout rates dynamically."""
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = p
        elif isinstance(mod, nn.MultiheadAttention):
            mod.dropout = p


def predict_probs(model, X_mmap, lengths, idx_arr, mu_t, sd_t, dev, batch_size=256, time_idx=None, len_scale=1.0):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx_arr), batch_size):
            sub = idx_arr[i:i + batch_size]
            xb = np.stack([repair_short_gaps(np.array(X_mmap[j], dtype=np.float32).reshape(32, 124, 3)) for j in sub])
            if time_idx is not None:
                xb = xb[:, time_idx]
            lb = lengths[sub] if len_scale == 1.0 else np.log1p(np.expm1(lengths[sub]) * len_scale).astype(np.float32)

            xt = torch.tensor(xb, device=dev)
            lh_mask = (xt[:, :, 0:1, :].abs().sum(dim=-1) > 0).float()
            rh_mask = (xt[:, :, 21:22, :].abs().sum(dim=-1) > 0).float()
            fb = (features_3d_torch(xt, torch.tensor(lb, device=dev)) - mu_t) / sd_t
            out.append(torch.softmax(model(fb, lh_mask, rh_mask), 1).cpu())
    return torch.cat(out).numpy()


def main():
    t0 = time.time()
    torch.set_num_threads(min(MAX_THREADS, os.cpu_count() or MAX_THREADS))
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev} | cpu threads: {torch.get_num_threads()}", flush=True)

    X_mmap = np.load("processed/X.npy", mmap_mode="r")
    if X_mmap.shape[-1] != 372:
        raise SystemExit(f"Expected X.npy with 372 features/frame, got {X_mmap.shape}. Run 124-lm preprocess.py first.")

    lengths = np.load("processed/lengths.npy").astype(np.float32)
    y = np.load("processed/y.npy").astype(np.int64)
    pid = np.load("processed/participants.npy").astype(np.int64)
    labels = json.load(open("processed/labels.json"))
    n_cls = len(labels)

    tr, va, te = split_signers(pid, SEED)
    tr_idx = np.flatnonzero(tr)
    va_idx = np.flatnonzero(va)
    te_idx = np.flatnonzero(te)
    print(f"classes: {n_cls} (all Kaggle signs) | train {len(tr_idx)} | val {len(va_idx)} | test {len(te_idx)}", flush=True)

    print("Computing streaming feature mean/std...", flush=True)
    mu, sd = compute_stats_streaming(X_mmap, lengths, tr_idx, dev, chunk=512)
    mu_t = torch.tensor(mu, dtype=torch.float32, device=dev)
    sd_t = torch.tensor(sd, dtype=torch.float32, device=dev)

    ytr, yva, yte = y[tr_idx], y[va_idx], y[te_idx]
    counts = np.bincount(ytr, minlength=n_cls).astype(np.float32)
    w = (counts.max() / np.maximum(counts, 1)) ** 0.5

    model = MultiBranchASLConformer(n_cls, dim=DIM, dropout=0.10).to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, device=dev), label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=EPOCHS * int(np.ceil(len(tr_idx) / BATCH))
    )
    yt = torch.tensor(ytr, device=dev)

    print("Starting training...", flush=True)
    best_f1, best_state = -1.0, None
    for ep in range(1, EPOCHS + 1):
        # Late dropout schedule: low early to lock finger shape, higher late to prevent signer overfitting
        if ep == 1:
            set_dropout_rate(model, 0.10)
        elif ep == 21:
            set_dropout_rate(model, 0.25)
        elif ep == 46:
            set_dropout_rate(model, 0.35)

        model.train()
        perm = rng.permutation(len(tr_idx))
        last_loss = 0.0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            batch_rows = tr_idx[b]
            aug_pairs = [
                augment_one(np.array(X_mmap[j], dtype=np.float32).reshape(32, 124, 3), lengths[j], rng)
                for j in batch_rows
            ]
            bx = np.stack([p[0] for p in aug_pairs])
            bl = np.array([p[1] for p in aug_pairs], dtype=np.float32)

            xt = torch.tensor(bx, device=dev)
            lh_mask = (xt[:, :, 0:1, :].abs().sum(dim=-1) > 0).float()
            rh_mask = (xt[:, :, 21:22, :].abs().sum(dim=-1) > 0).float()
            fb = (features_3d_torch(xt, torch.tensor(bl, device=dev)) - mu_t) / sd_t
            yb = yt[b]

            opt.zero_grad()
            if rng.random() < MIXUP_PROB and len(b) > 1:
                lam = float(rng.beta(MIXUP_ALPHA, MIXUP_ALPHA))
                mix_idx = torch.randperm(len(b), device=dev)
                fb = lam * fb + (1.0 - lam) * fb[mix_idx]
                lh_mask = torch.maximum(lh_mask, lh_mask[mix_idx])
                rh_mask = torch.maximum(rh_mask, rh_mask[mix_idx])
                logits = model(fb, lh_mask, rh_mask)
                loss = lam * loss_fn(logits, yb) + (1.0 - lam) * loss_fn(logits, yb[mix_idx])
            else:
                loss = loss_fn(model(fb, lh_mask, rh_mask), yb)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            last_loss = loss.item()

        p = predict_probs(model, X_mmap, lengths, va_idx, mu_t, sd_t, dev).argmax(1)
        f1 = f1_score(yva, p, average="macro")
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save({
                "state": best_state,
                "mu": mu,
                "sd": sd,
                "labels": labels,
                "dim": DIM,
                "arch": "MultiBranchASLConformer",
            }, "conformer_model.pt")
        if ep % 5 == 0 or ep == 1:
            print(f"epoch {ep:2d}  loss {last_loss:.3f}  val acc {accuracy_score(yva, p):.3f}  "
                  f"val macro-F1 {f1:.3f}  ({(time.time()-t0)/60:.1f}m)", flush=True)

    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    # 3-view Test-Time Augmentation: original + center crop + slight left/right temporal shift
    idx_center = np.linspace(1, 30, 32).round().astype(int)
    idx_shift = np.linspace(0, 29, 32).round().astype(int)
    prob_orig = predict_probs(model, X_mmap, lengths, te_idx, mu_t, sd_t, dev)
    prob_center = predict_probs(model, X_mmap, lengths, te_idx, mu_t, sd_t, dev, time_idx=idx_center, len_scale=30.0 / 32.0)
    prob_shift = predict_probs(model, X_mmap, lengths, te_idx, mu_t, sd_t, dev, time_idx=idx_shift, len_scale=30.0 / 32.0)
    prob = (0.50 * prob_orig) + (0.30 * prob_center) + (0.20 * prob_shift)
    pred = prob.argmax(1)

    top3 = np.mean([yte[i] in np.argsort(prob[i])[-3:] for i in range(len(yte))])
    top5 = np.mean([yte[i] in np.argsort(prob[i])[-5:] for i in range(len(yte))])

    present = sorted(set(yte) | set(pred))
    names = [labels[i] for i in present]
    print(f"\nTEST (250 classes)  top-1 acc {accuracy_score(yte, pred):.3f}   top-3 acc {top3:.3f}   "
          f"top-5 acc {top5:.3f}   macro-F1 {f1_score(yte, pred, average='macro'):.3f}   "
          f"(best val macro-F1 {best_f1:.3f})\n", flush=True)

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
    print("Top 20 confused sign pairs (true -> predicted):")
    for cnt, t_name, p_name in pairs[:20]:
        print(f"  {t_name:14s} -> {p_name:14s} ({cnt})")

    print(f"\nsaved conformer_model.pt (250 classes), conformer_classification_report.txt, "
          f"and conformer_confusion_matrix.csv in {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
