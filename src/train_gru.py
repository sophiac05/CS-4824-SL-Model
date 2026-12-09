"""
train_gru.py  -  50-Class 2D Bidirectional GRU for Direct Comparison with 3D Conformer

Matches train_conformer.py 1-to-1 on:
  1. Exact same 50 classes (reads label order directly from conformer_50_model.pt if present).
  2. Exact same signer-disjoint split (SEED=0 -> 12,524 train / 2,875 val / 3,718 test clips).
  3. 2D 48-landmark biomechanical feature pipeline (362 dims/frame) + 3-layer BiGRU (512 dims)
     + Tri-Modal Temporal Pooling (Mean + Max + Attention = 1,536 dims) + EMA weight averaging.
  4. Saves gru_50_model.pt, gru_50_classification_report.txt, gru_50_confusion_matrix.csv,
     and gru_50_history.json, then evaluates a BiGRU + Conformer ensemble if conformer_50_model.pt exists.

Run from src/:
    python train_gru.py
"""
import os

MAX_THREADS = "4"
os.environ["OMP_NUM_THREADS"] = MAX_THREADS
os.environ["MKL_NUM_THREADS"] = MAX_THREADS
os.environ["OPENBLAS_NUM_THREADS"] = MAX_THREADS

import copy
import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

torch.set_num_threads(int(MAX_THREADS))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 0
T_FRAMES = 32
N_LM_TOTAL = 124
N_LM_2D = 48                # 21 LH + 21 RH + 6 upper-arm joints

BATCH_SIZE = 64
EPOCHS = 65
MAX_LR = 2e-3
WEIGHT_DECAY = 2e-2
LABEL_SMOOTHING = 0.08
EMA_START_EPOCH = 35
EMA_DECAY = 0.995

CONFORMER_CKPT = "conformer_50_model.pt"
OUT_MODEL = "gru_50_model.pt"
OUT_REPORT = "gru_50_classification_report.txt"
OUT_CM = "gru_50_confusion_matrix.csv"
OUT_HISTORY = "gru_50_history.json"

TARGET_WORDS = [
    "hello", "bye", "please", "thankyou", "yes", "no", "wait", "finish",
    "go", "eat", "drink", "sleep", "wake", "hear", "see", "read", "jump",
    "dance", "open", "close", "give", "find", "make", "think", "talk", "smile",
    "who", "where", "why",
    "mom", "dad", "grandma", "grandpa", "boy", "girl", "dog", "cat", "bird", "fish",
    "home", "book", "water", "milk", "pizza", "apple", "car",
    "happy", "sad", "hot", "cold",
]


# ---------------------------------------------------------------------------
# Data Loading, Gap Repair & Signer-Disjoint Splitting
# ---------------------------------------------------------------------------
def split_signers(pid, seed=0, test_frac=0.2, val_frac=0.15):
    rng = np.random.default_rng(seed)
    signers = rng.permutation(np.unique(pid))
    n_test = max(1, int(round(len(signers) * test_frac)))
    n_val = max(1, int(round(len(signers) * val_frac)))
    test_mask = np.isin(pid, signers[:n_test])
    val_mask = np.isin(pid, signers[n_test:n_test + n_val])
    train_mask = ~(test_mask | val_mask)
    return train_mask, val_mask, test_mask


def repair_short_gaps_batch(X, max_gap=3):
    """Linearly interpolate short 1..max_gap frame dropouts per landmark in RAM once."""
    N, T, L, C = X.shape
    out = X.copy()
    t_idx = np.arange(T)

    for i in range(N):
        clip = out[i]
        valid = np.abs(clip).sum(axis=-1) > 0
        for lm in range(L):
            v = valid[:, lm]
            if v.all() or not v.any():
                continue
            v_indices = np.where(v)[0]
            if len(v_indices) < 2:
                continue
            gaps = np.diff(v_indices) - 1
            if np.any((gaps > 0) & (gaps <= max_gap)):
                interp_vals = np.empty((T, C), dtype=np.float32)
                for c in range(C):
                    interp_vals[:, c] = np.interp(t_idx, v_indices, clip[v_indices, lm, c])
                for g_idx, g_len in enumerate(gaps):
                    if 0 < g_len <= max_gap:
                        start = v_indices[g_idx] + 1
                        end = v_indices[g_idx + 1]
                        clip[start:end, lm] = interp_vals[start:end]
    return out


# ---------------------------------------------------------------------------
# 2D Data Augmentation (Training Only)
# ---------------------------------------------------------------------------
def mirror_2d(x):
    """Horizontally flip x-coordinates and swap left/right hands and arms."""
    x = x.clone()
    x[..., 0] = -x[..., 0]

    # Swap Left Hand (0..20) <-> Right Hand (21..41)
    lh = x[:, 0:21].clone()
    x[:, 0:21] = x[:, 21:42]
    x[:, 21:42] = lh

    # Swap Left/Right Shoulders (42<->43), Elbows (44<->45), Wrists (46<->47)
    for l_idx, r_idx in [(42, 43), (44, 45), (46, 47)]:
        tmp = x[:, l_idx].clone()
        x[:, l_idx] = x[:, r_idx]
        x[:, r_idx] = tmp
    return x


def augment_clip_2d(x):
    """Apply random 2D spatial and temporal augmentations to one (32, 48, 2) clip."""
    # 1. 50% anatomical left-right mirror
    if torch.rand(1).item() < 0.5:
        x = mirror_2d(x)

    # 2. Temporal crop & resample (70%..100% of clip)
    if torch.rand(1).item() < 0.85:
        frac = 0.70 + 0.30 * torch.rand(1).item()
        sub_len = max(8, int(round(T_FRAMES * frac)))
        start = torch.randint(0, T_FRAMES - sub_len + 1, (1,)).item()
        idx = torch.linspace(start, start + sub_len - 1, T_FRAMES).round().long()
        x = x[idx]

    valid = (x.abs().sum(dim=-1, keepdim=True) > 0).float()

    # 3. Random 2D rotation (+-12 deg)
    if torch.rand(1).item() < 0.75:
        theta = (torch.rand(1).item() * 2.0 - 1.0) * math.radians(12.0)
        c, s = math.cos(theta), math.sin(theta)
        rx = c * x[..., 0] - s * x[..., 1]
        ry = s * x[..., 0] + c * x[..., 1]
        x = torch.stack([rx, ry], dim=-1)

    # 4. Random scale, translation shift, and Gaussian jitter
    scale = 0.90 + 0.20 * torch.rand(1).item()
    shift = torch.randn(1, 1, 2) * 0.03
    noise = torch.randn_like(x) * 0.008
    x = (x * scale + shift + noise) * valid
    return x


# ---------------------------------------------------------------------------
# 2D Biomechanical Feature Extraction (362 Features / Frame)
# ---------------------------------------------------------------------------
def features_2d_torch(x):
    """
    Compute 362 biomechanical features per frame for (B, 32, 48, 2):
      - 96 shoulder-normalized 2D coordinates (48 * 2)
      - 84 wrist-relative 2D coordinates (21 LH * 2 + 21 RH * 2)
      - 84 palm-normalized handshape coordinates (21 LH * 2 + 21 RH * 2)
      - 96 masked frame-to-frame velocities (48 * 2)
      -  2 wrist visibility flags (LH wrist, RH wrist)
    """
    B, T, _, _ = x.shape
    valid = (x.abs().sum(dim=-1) > 0).float()               # (B, T, 48)

    lh = x[:, :, 0:21, :]
    rh = x[:, :, 21:42, :]
    lh_valid = valid[:, :, 0:21]
    rh_valid = valid[:, :, 21:42]
    lw_valid = valid[:, :, 0:1]                             # (B, T, 1)
    rw_valid = valid[:, :, 21:22]                           # (B, T, 1)

    # Wrist-relative & palm-normalized hand shapes
    lh_rel = (lh - lh[:, :, 0:1, :]) * lh_valid.unsqueeze(-1)
    lh_palm = torch.norm(lh_rel[:, :, 9, :], dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-4)
    lh_norm = (lh_rel / lh_palm) * lh_valid.unsqueeze(-1)

    rh_rel = (rh - rh[:, :, 0:1, :]) * rh_valid.unsqueeze(-1)
    rh_palm = torch.norm(rh_rel[:, :, 9, :], dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-4)
    rh_norm = (rh_rel / rh_palm) * rh_valid.unsqueeze(-1)

    # Masked frame-to-frame velocity
    pair_v = valid[:, 1:] * valid[:, :-1]
    vel = torch.zeros_like(x)
    vel[:, 1:] = (x[:, 1:] - x[:, :-1]) * pair_v.unsqueeze(-1)

    return torch.cat([
        x.reshape(B, T, 96),
        lh_rel.reshape(B, T, 42),
        rh_rel.reshape(B, T, 42),
        lh_norm.reshape(B, T, 42),
        rh_norm.reshape(B, T, 42),
        vel.reshape(B, T, 96),
        lw_valid,
        rw_valid,
    ], dim=-1)  # (B, T, 362)


# ---------------------------------------------------------------------------
# 3-Layer Bidirectional GRU Architecture
# ---------------------------------------------------------------------------
class ASLBiGRU(nn.Module):
    def __init__(self, n_classes, in_dim=362, hid=256, num_layers=3):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.gru = nn.GRU(
            input_size=hid,
            hidden_size=hid,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.35 if num_layers > 1 else 0.0,
        )
        bi_dim = hid * 2  # 512
        self.attn_pool = nn.Sequential(
            nn.Linear(bi_dim, hid),
            nn.Tanh(),
            nn.Linear(hid, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(bi_dim * 3),
            nn.Dropout(0.45),
            nn.Linear(bi_dim * 3, n_classes),
        )

    def forward(self, x):
        h = self.inp(x)                         # (B, 32, 256)
        h, _ = self.gru(h)                      # (B, 32, 512)

        # Tri-modal temporal pooling: Mean + Max + Learned Attention
        mean_p = h.mean(dim=1)
        max_p = h.max(dim=1).values
        weights = torch.softmax(self.attn_pool(h), dim=1)
        attn_p = (h * weights).sum(dim=1)

        pooled = torch.cat([mean_p, max_p, attn_p], dim=-1)  # (B, 1536)
        return self.head(pooled)


# ---------------------------------------------------------------------------
# Exponential Moving Average (EMA) Helper
# ---------------------------------------------------------------------------
class ModelEMA:
    def __init__(self, model, decay=0.995):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for ema_p, p in zip(self.ema.parameters(), model.parameters()):
            ema_p.mul_(self.decay).add_(p, alpha=1.0 - self.decay)


# ---------------------------------------------------------------------------
# Training & Evaluation Utilities
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_feature_stats(X_tr, batch_size=256):
    n = len(X_tr)
    f_sum = None
    f_sq = None
    count = 0

    for i in range(0, n, batch_size):
        xb = torch.from_numpy(X_tr[i:i + batch_size])
        f = features_2d_torch(xb).double()
        s = f.sum(dim=(0, 1))
        sq = (f * f).sum(dim=(0, 1))
        f_sum = s if f_sum is None else f_sum + s
        f_sq = sq if f_sq is None else f_sq + sq
        count += xb.shape[0] * T_FRAMES

    mu = (f_sum / count).float()
    sd = (f_sq / count - mu.double() ** 2).clamp(min=1e-6).sqrt().float()
    return mu, sd


@torch.no_grad()
def evaluate(model, X_eval, mu, sd, batch_size=128):
    model.eval()
    probs_list = []
    for i in range(0, len(X_eval), batch_size):
        xb = torch.from_numpy(X_eval[i:i + batch_size])
        feat = (features_2d_torch(xb) - mu) / sd
        logits = model(feat)
        probs_list.append(torch.softmax(logits, dim=-1).numpy())
    return np.concatenate(probs_list, axis=0)


def topk_acc(probs, y_true, k):
    topk = np.argsort(probs, axis=-1)[:, -k:]
    return float(np.mean([y_true[i] in topk[i] for i in range(len(y_true))]))


def try_evaluate_conformer_and_ensemble(gru_test_probs, y_te, labels, te_mask, mask_50, X_mmap, lengths_all):
    """If conformer_50_model.pt is present, evaluate it on the exact same test split and print comparison."""
    if not os.path.exists(CONFORMER_CKPT):
        return
    try:
        import train_conformer as tc
        ckpt = torch.load(CONFORMER_CKPT, map_location="cpu", weights_only=False)
        if ckpt.get("labels") != labels:
            print("\n[Note] conformer_50_model.pt label order differs; skipping ensemble check.")
            return

        cfg = ckpt["config"]
        conf_model = tc.MultiBranchASLConformer(
            n_classes=cfg["n_classes"],
            lh_dim=cfg["lh_dim"],
            rh_dim=cfg["rh_dim"],
            pf_dim=cfg["pf_dim"],
            dim=cfg["dim"],
            num_blocks=cfg["num_blocks"],
            num_heads=cfg["num_heads"],
            ffn_dim=cfg["ffn_dim"],
            conv_kernel=cfg["conv_kernel"],
        )
        conf_model.load_state_dict(ckpt["model_state"])

        X_3d_sub = np.array(X_mmap[mask_50], dtype=np.float32).reshape(-1, T_FRAMES, N_LM_TOTAL, 3)
        X_3d_sub = tc.repair_short_gaps_batch(X_3d_sub, max_gap=3)
        X_te_3d = X_3d_sub[te_mask]
        L_te = lengths_all[mask_50][te_mask]

        conf_probs = tc.evaluate(conf_model, X_te_3d, L_te, ckpt["means"], ckpt["stds"])
        ens_probs = 0.55 * conf_probs + 0.45 * gru_test_probs

        print("\n" + "=" * 76)
        print("SIDE-BY-SIDE 50-CLASS COMPARISON (SAME UNSEEN TEST SIGNERS, N = 3,718)")
        print("=" * 76)
        for name, p in [
            ("2D BiGRU (48-lm)", gru_test_probs),
            ("3D Conformer (124-lm)", conf_probs),
            ("Ensemble (0.55 Conf + 0.45 BiGRU)", ens_probs),
        ]:
            preds = p.argmax(axis=-1)
            print(f"  {name:34s} | Top-1: {topk_acc(p, y_te, 1):.3f} | "
                  f"Top-3: {topk_acc(p, y_te, 3):.3f} | Top-5: {topk_acc(p, y_te, 5):.3f} | "
                  f"Macro-F1: {f1_score(y_te, preds, average='macro'):.3f}")
        print("=" * 76)
    except Exception as exc:
        print(f"\n[Note] Could not run Conformer ensemble comparison: {exc}")


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    all_labels = json.load(open("processed/labels.json"))
    y_all = np.load("processed/y.npy")
    pid_all = np.load("processed/participants.npy")
    lengths_all = np.load("processed/lengths.npy").astype(np.float32)
    X_mmap = np.load("processed/X.npy", mmap_mode="r")

    # Match the exact 50-class vocabulary & class ordering from conformer_50_model.pt
    if os.path.exists(CONFORMER_CKPT):
        ckpt_meta = torch.load(CONFORMER_CKPT, map_location="cpu", weights_only=False)
        labels = ckpt_meta["labels"]
        keep_ids = [all_labels.index(w) for w in labels]
        print(f"Loaded exact 50-class label order from {CONFORMER_CKPT}.")
    else:
        keep_ids = [all_labels.index(w) for w in TARGET_WORDS if w in all_labels]
        if len(keep_ids) < 50:
            counts_full = np.bincount(y_all, minlength=len(all_labels))
            for cid in np.argsort(counts_full)[::-1]:
                if int(cid) not in keep_ids:
                    keep_ids.append(int(cid))
                if len(keep_ids) == 50:
                    break
        labels = [all_labels[i] for i in keep_ids]

    id_map = {old_id: new_id for new_id, old_id in enumerate(keep_ids)}
    mask = np.isin(y_all, keep_ids)

    n_cls = len(labels)
    y = np.array([id_map[int(v)] for v in y_all[mask]], dtype=np.int64)
    pid = pid_all[mask]

    print(f"Loading {mask.sum()} clips ({n_cls} classes, 48 2D landmarks) into RAM and repairing gaps...")
    X_sub = np.array(X_mmap[mask], dtype=np.float32).reshape(-1, T_FRAMES, N_LM_TOTAL, 3)
    X_sub = X_sub[:, :, :N_LM_2D, :2].copy()    # (N, 32, 48, 2)
    X_sub = repair_short_gaps_batch(X_sub, max_gap=3)

    tr_mask, va_mask, te_mask = split_signers(pid, seed=SEED)
    X_tr, y_tr = X_sub[tr_mask], y[tr_mask]
    X_va, y_va = X_sub[va_mask], y[va_mask]
    X_te, y_te = X_sub[te_mask], y[te_mask]

    print(f"device: cpu | threads: {MAX_THREADS} | classes: {n_cls} | "
          f"train {len(y_tr)} | val {len(y_va)} | test {len(y_te)}")

    mu, sd = compute_feature_stats(X_tr)
    model = ASLBiGRU(n_classes=n_cls, in_dim=len(mu), hid=256, num_layers=3)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"BiGRU initialized: {n_params:,} params | input {len(mu)} -> bi-hid 512 -> pool 1536")

    cls_counts = np.bincount(y_tr, minlength=n_cls).astype(np.float32)
    cls_weights = (cls_counts.max() / np.maximum(cls_counts, 1.0)) ** 0.5
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cls_weights), label_smoothing=LABEL_SMOOTHING)

    optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(y_tr) / BATCH_SIZE)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=MAX_LR,
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.10,
    )

    ema_helper = None
    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0
    history = []
    t0 = time.time()

    print("Starting BiGRU training...")
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = np.random.permutation(len(y_tr))
        total_loss = 0.0
        n_batches = 0

        for start in range(0, len(y_tr), BATCH_SIZE):
            b_idx = perm[start:start + BATCH_SIZE]
            xb_np = X_tr[b_idx]
            yb = torch.from_numpy(y_tr[b_idx])

            aug_x = torch.empty((len(b_idx), T_FRAMES, N_LM_2D, 2), dtype=torch.float32)
            for j in range(len(b_idx)):
                aug_x[j] = augment_clip_2d(torch.from_numpy(xb_np[j]))

            feat = (features_2d_torch(aug_x) - mu) / sd
            logits = model(feat)
            loss = loss_fn(logits, yb)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if ema_helper is not None:
                ema_helper.update(model)

            total_loss += float(loss.item())
            n_batches += 1

        if ep == EMA_START_EPOCH:
            ema_helper = ModelEMA(model, decay=EMA_DECAY)

        avg_loss = total_loss / max(1, n_batches)

        eval_net = ema_helper.ema if ema_helper is not None else model
        val_probs = evaluate(eval_net, X_va, mu, sd)
        val_preds = val_probs.argmax(axis=-1)
        val_acc = float(accuracy_score(y_va, val_preds))
        val_f1 = float(f1_score(y_va, val_preds, average="macro"))

        history.append({
            "epoch": ep,
            "loss": round(avg_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_f1": round(val_f1, 4),
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = ep
            best_state = copy.deepcopy(eval_net.state_dict())

        if ep == 1 or ep % 5 == 0 or ep == EPOCHS:
            elapsed = (time.time() - t0) / 60.0
            tag = " [EMA]" if ema_helper is not None else ""
            print(f"epoch {ep:2d}  loss {avg_loss:.3f}  val acc {val_acc:.3f}  "
                  f"val macro-F1 {val_f1:.3f}{tag}  ({elapsed:.1f}m)")

    # Final evaluation on unseen test signers
    model.load_state_dict(best_state)
    test_probs = evaluate(model, X_te, mu, sd)
    test_preds = test_probs.argmax(axis=-1)

    t1 = topk_acc(test_probs, y_te, 1)
    t3 = topk_acc(test_probs, y_te, 3)
    t5 = topk_acc(test_probs, y_te, 5)
    test_f1 = float(f1_score(y_te, test_preds, average="macro"))

    print(f"\nTEST BiGRU ({n_cls} classes)  top-1 acc {t1:.3f}   top-3 acc {t3:.3f}   "
          f"top-5 acc {t5:.3f}   macro-F1 {test_f1:.3f}   "
          f"(best val macro-F1 {best_val_f1:.3f} @ ep {best_epoch})")

    report_str = classification_report(y_te, test_preds, target_names=labels, digits=3, zero_division=0)
    with open(OUT_REPORT, "w") as fh:
        fh.write(report_str)

    cm = confusion_matrix(y_te, test_preds, labels=list(range(n_cls)))
    with open(OUT_CM, "w") as fh:
        fh.write(",".join(labels) + "\n")
        np.savetxt(fh, cm, fmt="%d", delimiter=",")

    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    flat_top = np.argsort(cm_off.ravel())[::-1][:15]
    print("\nTop 15 BiGRU confused sign pairs (true -> predicted):")
    for idx in flat_top:
        r, c = divmod(int(idx), n_cls)
        if cm_off[r, c] > 0:
            print(f"  {labels[r]:14s} -> {labels[c]:14s} ({cm_off[r, c]})")

    with open(OUT_HISTORY, "w") as fh:
        json.dump(history, fh, indent=2)

    torch.save({
        "model_state": best_state,
        "labels": labels,
        "mu": mu.cpu(),
        "sd": sd.cpu(),
        "test_probs": test_probs,
    }, OUT_MODEL)

    total_min = (time.time() - t0) / 60.0
    print(f"\nSaved {OUT_MODEL}, {OUT_REPORT}, {OUT_CM}, and {OUT_HISTORY} in {total_min:.1f} min")

    # Automatically compare against conformer_50_model.pt and test a weighted ensemble
    try_evaluate_conformer_and_ensemble(test_probs, y_te, labels, te_mask, mask, X_mmap, lengths_all)


if __name__ == "__main__":
    main()