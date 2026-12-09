"""
train_conformer_10.py  -  11-Class (10 Target Signs + 1 "other") 3D Multi-Branch Conformer

Matches the initial 10+1 BiGRU setup 1-to-1 for an apples-to-apples comparison:
  - 10 target signs: hello, thankyou, please, yes, no, drink, look, wait, cat, pizza
    (capped at 400 clips per target sign)
  - 11th class ("other"): up to 5 clips per sign from the remaining 240 background signs
  - Signer-disjoint split (SEED=0)
  - 124 3D landmarks -> 1,492 biomechanical features (379 LH + 379 RH + 734 Pose/Face)
  - 75-epoch schedule (MAX_LR=1.5e-3, Phase-2 Mixup + Cutout @ Ep 21, EMA @ Ep 40)

Saves:
  - conformer_10_model.pt
  - conformer_10_classification_report.txt
  - conformer_10_confusion_matrix.csv
  - conformer_10_history.json
  - conformer_10_confusion_matrix.png  (11x11 300-DPI heatmap)
  - conformer_10_epoch_plot.png        (300-DPI training/validation curves)

Run from src/:
    python -u train_conformer_10.py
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
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

torch.set_num_threads(int(MAX_THREADS))

# ---------------------------------------------------------------------------
# Configuration (Matched to Initial 10 + 1 "other" BiGRU Setup)
# ---------------------------------------------------------------------------
SEED = 0
T_FRAMES = 32
N_LM_TOTAL = 124

MAX_PER_TARGET = 400
MAX_PER_OTHER = 5

BATCH_SIZE = 64
EPOCHS = 75
MAX_LR = 1.5e-3
WEIGHT_DECAY = 2e-2
LABEL_SMOOTHING = 0.08
WARMUP_EPOCHS = 20          # Enables Phase-2 Mixup + temporal cutout from Epoch 21
EMA_START_EPOCH = 40
EMA_DECAY = 0.995

OUT_MODEL = "conformer_10_model.pt"
OUT_REPORT = "conformer_10_classification_report.txt"
OUT_CM = "conformer_10_confusion_matrix.csv"
OUT_HISTORY = "conformer_10_history.json"
OUT_CM_PNG = "conformer_10_confusion_matrix.png"
OUT_EPOCH_PNG = "conformer_10_epoch_plot.png"

TARGET_WORDS_10 = [
    "hello", "thankyou", "please", "yes", "no",
    "drink", "look", "wait", "cat", "pizza",
]


# ---------------------------------------------------------------------------
# Dataset Construction (10 Targets + 1 "other") & Signer-Disjoint Splitting
# ---------------------------------------------------------------------------
def build_10_plus_other_indices(all_labels, y_all, seed=0):
    rng = np.random.default_rng(seed)
    target_ids = [all_labels.index(w) for w in TARGET_WORDS_10]
    target_set = set(target_ids)

    selected_indices = []
    mapped_labels = []

    # 1. Sample up to MAX_PER_TARGET clips for each of the 10 target signs (labels 0..9)
    for new_cls, orig_id in enumerate(target_ids):
        pool = np.where(y_all == orig_id)[0]
        if len(pool) > MAX_PER_TARGET:
            pool = rng.choice(pool, size=MAX_PER_TARGET, replace=False)
        selected_indices.append(pool)
        mapped_labels.append(np.full(len(pool), new_cls, dtype=np.int64))

    # 2. Sample up to MAX_PER_OTHER clips per background sign for class 10 ("other")
    other_cls = len(target_ids)
    for orig_id in range(len(all_labels)):
        if orig_id in target_set:
            continue
        pool = np.where(y_all == orig_id)[0]
        if len(pool) == 0:
            continue
        if len(pool) > MAX_PER_OTHER:
            pool = rng.choice(pool, size=MAX_PER_OTHER, replace=False)
        selected_indices.append(pool)
        mapped_labels.append(np.full(len(pool), other_cls, dtype=np.int64))

    idx_all = np.concatenate(selected_indices)
    y_sub = np.concatenate(mapped_labels)
    labels = TARGET_WORDS_10 + ["other"]
    return idx_all, y_sub, labels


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
# 3D Spatial & Temporal Augmentation (Training Only)
# ---------------------------------------------------------------------------
def mirror_3d(x):
    """Horizontally flip x-axis and swap left/right hands and upper-arm joints."""
    x = x.clone()
    x[..., 0] = -x[..., 0]

    lh = x[:, 0:21].clone()
    x[:, 0:21] = x[:, 21:42]
    x[:, 21:42] = lh

    for l_idx, r_idx in [(42, 43), (44, 45), (46, 47)]:
        tmp = x[:, l_idx].clone()
        x[:, l_idx] = x[:, r_idx]
        x[:, r_idx] = tmp
    return x


def augment_clip_3d(x, apply_cutout=False):
    """Apply random 3D spatial and temporal augmentations to one (32, 124, 3) clip."""
    if torch.rand(1).item() < 0.5:
        x = mirror_3d(x)

    if torch.rand(1).item() < 0.85:
        frac = 0.70 + 0.30 * torch.rand(1).item()
        sub_len = max(8, int(round(T_FRAMES * frac)))
        start = torch.randint(0, T_FRAMES - sub_len + 1, (1,)).item()
        idx = torch.linspace(start, start + sub_len - 1, T_FRAMES).round().long()
        x = x[idx]

    valid = (x.abs().sum(dim=-1, keepdim=True) > 0).float()

    if torch.rand(1).item() < 0.75:
        theta_z = (torch.rand(1).item() * 2.0 - 1.0) * math.radians(12.0)
        cz, sz = math.cos(theta_z), math.sin(theta_z)
        rx = cz * x[..., 0] - sz * x[..., 1]
        ry = sz * x[..., 0] + cz * x[..., 1]

        theta_y = (torch.rand(1).item() * 2.0 - 1.0) * math.radians(10.0)
        cy, sy = math.cos(theta_y), math.sin(theta_y)
        rx2 = cy * rx + sy * x[..., 2]
        rz = -sy * rx + cy * x[..., 2]
        x = torch.stack([rx2, ry, rz], dim=-1)

    scale = 0.90 + 0.20 * torch.rand(1).item()
    shift = torch.randn(1, 1, 3) * 0.025
    noise = torch.randn_like(x) * 0.007
    x = (x * scale + shift + noise) * valid

    if apply_cutout and torch.rand(1).item() < 0.40:
        cut_len = torch.randint(2, 5, (1,)).item()
        cut_start = torch.randint(0, T_FRAMES - cut_len + 1, (1,)).item()
        x[cut_start:cut_start + cut_len] = 0.0

    return x


# ---------------------------------------------------------------------------
# 3D Biomechanical Feature Extraction (1,492 Dims: 379 LH + 379 RH + 734 PF)
# ---------------------------------------------------------------------------
def _bone_cos_3d(pa, pb, pc, va, vb, vc):
    u = pa - pb
    w = pc - pb
    dot = (u * w).sum(dim=-1)
    denom = (torch.norm(u, dim=-1) * torch.norm(w, dim=-1)).clamp(min=1e-6)
    mask = va * vb * vc
    return ((dot / denom) * mask).unsqueeze(-1)


def _hand_branch_3d(hand, hand_v, wrist_v, pf, pf_v):
    B, T, _, _ = hand.shape

    h_rel = (hand - hand[:, :, 0:1, :]) * hand_v.unsqueeze(-1)
    palm = torch.norm(h_rel[:, :, 9, :], dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-4)
    h_norm = (h_rel / palm) * hand_v.unsqueeze(-1)

    pair_v = hand_v[:, 1:] * hand_v[:, :-1]
    vel = torch.zeros_like(hand)
    vel[:, 1:] = (hand[:, 1:] - hand[:, :-1]) * pair_v.unsqueeze(-1)

    acc = torch.zeros_like(hand)
    acc[:, 2:] = (vel[:, 2:] - vel[:, 1:-1]) * (pair_v[:, 1:] * pair_v[:, :-1]).unsqueeze(-1)

    fingers = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
    angles = []
    for mcp, pip, dip, tip in fingers:
        angles.append(_bone_cos_3d(hand[:, :, 0], hand[:, :, mcp], hand[:, :, pip],
                                   hand_v[:, :, 0], hand_v[:, :, mcp], hand_v[:, :, pip]))
        angles.append(_bone_cos_3d(hand[:, :, mcp], hand[:, :, pip], hand[:, :, dip],
                                   hand_v[:, :, mcp], hand_v[:, :, pip], hand_v[:, :, dip]))
        angles.append(_bone_cos_3d(hand[:, :, pip], hand[:, :, dip], hand[:, :, tip],
                                   hand_v[:, :, pip], hand_v[:, :, dip], hand_v[:, :, tip]))
    angles_cat = torch.cat(angles, dim=-1)

    tips = [4, 8, 12, 16, 20]
    tip_wrist = [torch.norm(h_norm[:, :, t], dim=-1, keepdim=True) * hand_v[:, :, t:t + 1] for t in tips]
    tip_pairs = [(4, 8), (4, 12), (4, 16), (4, 20), (8, 12)]
    inter_tip = [
        torch.norm(h_norm[:, :, a] - h_norm[:, :, b], dim=-1, keepdim=True)
        * hand_v[:, :, a:a + 1] * hand_v[:, :, b:b + 1]
        for a, b in tip_pairs
    ]
    dists_cat = torch.cat(tip_wrist + inter_tip, dim=-1)

    anchor_idx = [0, 1, 2, 3, 4, 5, 6, 10, 15, 20, 30, 45, 60]
    anchors = pf[:, :, anchor_idx, :]
    a_valid = (pf_v[:, :, anchor_idx] * wrist_v).unsqueeze(-1)
    offsets = ((hand[:, :, 0:1, :] - anchors) * a_valid).reshape(B, T, 39)

    return torch.cat([
        hand.reshape(B, T, 63),
        h_rel.reshape(B, T, 63),
        h_norm.reshape(B, T, 63),
        vel.reshape(B, T, 63),
        acc.reshape(B, T, 63),
        angles_cat,
        dists_cat,
        offsets,
    ], dim=-1)  # (B, T, 379)


def features_3d_torch(x, lengths):
    B, T, _, _ = x.shape
    valid = (x.abs().sum(dim=-1) > 0).float()

    lh = x[:, :, 0:21, :]
    rh = x[:, :, 21:42, :]
    pf = x[:, :, 42:, :]

    lh_v = valid[:, :, 0:21]
    rh_v = valid[:, :, 21:42]
    pf_v = valid[:, :, 42:]
    lw_v = valid[:, :, 0:1]
    rw_v = valid[:, :, 21:22]

    lh_feat = _hand_branch_3d(lh, lh_v, lw_v, pf, pf_v)
    rh_feat = _hand_branch_3d(rh, rh_v, rw_v, pf, pf_v)

    pair_pf_v = pf_v[:, 1:] * pf_v[:, :-1]
    pf_vel = torch.zeros_like(pf)
    pf_vel[:, 1:] = (pf[:, 1:] - pf[:, :-1]) * pair_pf_v.unsqueeze(-1)

    face = pf[:, :, 6:, :]
    face_v = pf_v[:, :, 6:]
    nose = face[:, :, 0:1, :]
    nose_v = face_v[:, :, 0:1]
    face_rel = ((face - nose) * (face_v * nose_v).unsqueeze(-1)).reshape(B, T, 228)

    l_elbow_cos = _bone_cos_3d(x[:, :, 42], x[:, :, 44], x[:, :, 46],
                               valid[:, :, 42], valid[:, :, 44], valid[:, :, 46])
    r_elbow_cos = _bone_cos_3d(x[:, :, 43], x[:, :, 45], x[:, :, 47],
                               valid[:, :, 43], valid[:, :, 45], valid[:, :, 47])
    inter_wrist_dist = torch.norm(lh[:, :, 0] - rh[:, :, 0], dim=-1, keepdim=True) * lw_v * rw_v
    shoulder_vec = (x[:, :, 43] - x[:, :, 42]) * (valid[:, :, 42] * valid[:, :, 43]).unsqueeze(-1)
    wrist_vec = (rh[:, :, 0] - lh[:, :, 0]) * (lw_v * rw_v)
    face_vis = face_v.mean(dim=-1, keepdim=True)
    log_len = (torch.log(lengths.clamp(min=1.0)) / 5.0)[:, None, None].expand(B, T, 1)
    t_pos = torch.linspace(0.0, 1.0, T, device=x.device)[None, :, None].expand(B, T, 1)

    pf_feat = torch.cat([
        pf.reshape(B, T, 246),
        pf_vel.reshape(B, T, 246),
        face_rel,
        l_elbow_cos,
        r_elbow_cos,
        inter_wrist_dist,
        shoulder_vec,
        wrist_vec,
        lw_v,
        rw_v,
        face_vis,
        log_len,
        t_pos,
    ], dim=-1)  # (B, T, 734)

    return torch.cat([lh_feat, rh_feat, pf_feat], dim=-1)  # (B, T, 1492)


# ---------------------------------------------------------------------------
# 3D Multi-Branch Conformer Architecture
# ---------------------------------------------------------------------------
class FeedForwardModule(nn.Module):
    def __init__(self, dim, ffn_dim, dropout=0.20):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, ffn_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class ConformerConvModule(nn.Module):
    def __init__(self, dim, kernel_size=7, dropout=0.20):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.pw1 = nn.Conv1d(dim, dim * 2, kernel_size=1)
        self.dw = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.bn = nn.BatchNorm1d(dim)
        self.act = nn.SiLU()
        self.pw2 = nn.Conv1d(dim, dim, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.ln(x).transpose(1, 2)
        h = F.glu(self.pw1(h), dim=1)
        h = self.act(self.bn(self.dw(h)))
        h = self.drop(self.pw2(h)).transpose(1, 2)
        return h


class ConformerBlock(nn.Module):
    def __init__(self, dim=320, num_heads=4, ffn_dim=640, conv_kernel=7, dropout=0.20):
        super().__init__()
        self.ffn1 = FeedForwardModule(dim, ffn_dim, dropout)
        self.attn_ln = nn.LayerNorm(dim)
        self.mhsa = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.attn_drop = nn.Dropout(dropout)
        self.conv = ConformerConvModule(dim, kernel_size=conv_kernel, dropout=dropout)
        self.ffn2 = FeedForwardModule(dim, ffn_dim, dropout)
        self.final_ln = nn.LayerNorm(dim)

    def forward(self, x):
        x = x + 0.5 * self.ffn1(x)
        h = self.attn_ln(x)
        attn_out, _ = self.mhsa(h, h, h, need_weights=False)
        x = x + self.attn_drop(attn_out)
        x = x + self.conv(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_ln(x)


class MultiBranchASLConformer(nn.Module):
    def __init__(
        self,
        n_classes,
        lh_dim=379,
        rh_dim=379,
        pf_dim=734,
        dim=320,
        num_blocks=4,
        num_heads=4,
        ffn_dim=640,
        conv_kernel=7,
    ):
        super().__init__()
        self.lh_dim = lh_dim
        self.rh_dim = rh_dim
        self.pf_dim = pf_dim

        self.lh_stem = nn.Sequential(
            nn.Linear(lh_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.rh_stem = nn.Sequential(
            nn.Linear(rh_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.pf_stem = nn.Sequential(
            nn.Linear(pf_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(384, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.merge = nn.Sequential(
            nn.Linear(128 + 128 + 192, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, T_FRAMES, dim) * 0.02)

        self.blocks = nn.ModuleList([
            ConformerBlock(dim=dim, num_heads=num_heads, ffn_dim=ffn_dim, conv_kernel=conv_kernel)
            for _ in range(num_blocks)
        ])

        self.attn_pool = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Dropout(0.45),
            nn.Linear(dim * 3, n_classes),
        )

    def forward(self, x):
        lh = self.lh_stem(x[..., :self.lh_dim])
        rh = self.rh_stem(x[..., self.lh_dim:self.lh_dim + self.rh_dim])
        pf = self.pf_stem(x[..., self.lh_dim + self.rh_dim:])

        h = self.merge(torch.cat([lh, rh, pf], dim=-1)) + self.pos_emb
        for blk in self.blocks:
            h = blk(h)

        mean_p = h.mean(dim=1)
        max_p = h.max(dim=1).values
        weights = torch.softmax(self.attn_pool(h), dim=1)
        attn_p = (h * weights).sum(dim=1)

        return self.head(torch.cat([mean_p, max_p, attn_p], dim=-1))


# ---------------------------------------------------------------------------
# EMA, Loss, Evaluation & Plotting Helpers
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


def weighted_soft_ce(logits, target_probs, cls_weights):
    log_p = F.log_softmax(logits, dim=-1)
    sample_weights = (target_probs * cls_weights.unsqueeze(0)).sum(dim=-1)
    return (-(target_probs * log_p).sum(dim=-1) * sample_weights).mean()


@torch.no_grad()
def compute_feature_stats(X_tr, L_tr, batch_size=256):
    n = len(X_tr)
    f_sum = None
    f_sq = None
    count = 0

    for i in range(0, n, batch_size):
        xb = torch.from_numpy(X_tr[i:i + batch_size])
        lb = torch.from_numpy(L_tr[i:i + batch_size])
        f = features_3d_torch(xb, lb).double()
        s = f.sum(dim=(0, 1))
        sq = (f * f).sum(dim=(0, 1))
        f_sum = s if f_sum is None else f_sum + s
        f_sq = sq if f_sq is None else f_sq + sq
        count += xb.shape[0] * T_FRAMES

    mu = (f_sum / count).float()
    sd = (f_sq / count - mu.double() ** 2).clamp(min=1e-6).sqrt().float()
    return mu, sd


@torch.no_grad()
def evaluate(model, X_eval, L_eval, mu, sd, batch_size=128):
    model.eval()
    probs_list = []
    for i in range(0, len(X_eval), batch_size):
        xb = torch.from_numpy(X_eval[i:i + batch_size])
        lb = torch.from_numpy(L_eval[i:i + batch_size])
        feat = (features_3d_torch(xb, lb) - mu) / sd
        probs_list.append(torch.softmax(model(feat), dim=-1).numpy())
    return np.concatenate(probs_list, axis=0)


def topk_acc(probs, y_true, k):
    topk = np.argsort(probs, axis=-1)[:, -k:]
    return float(np.mean([y_true[i] in topk[i] for i in range(len(y_true))]))


def save_presentation_plots(labels, cm, history, test_acc):
    # 1. 11x11 Confusion Matrix PNG (300 DPI)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    norm = cm / row_sums
    n = len(labels)

    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Predicted Sign", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("True Sign", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(
        f"3D Multi-Branch Conformer — 10 Signs + 'other' (Top-1 Acc: {test_acc * 100:.1f}%)",
        fontsize=12.5, fontweight="bold", pad=12,
    )

    for r in range(n):
        for c in range(n):
            cnt = cm[r, c]
            pct = norm[r, c]
            if cnt > 0 or r == c:
                ax.text(c, r, f"{cnt}\n({pct * 100:.0f}%)",
                        ha="center", va="center", fontsize=8,
                        color="white" if pct > 0.48 else "black",
                        fontweight="bold" if r == c else "normal")

    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Share of True Class Clips")
    plt.tight_layout()
    plt.savefig(OUT_CM_PNG, dpi=300)
    plt.close(fig)

    # 2. Training & Validation Epoch Plot PNG (300 DPI, clean without EMA lines)
    epochs = [row["epoch"] for row in history]
    losses = [row["loss"] for row in history]
    val_accs = [row["val_acc"] * 100.0 for row in history]
    val_f1s = [row["val_f1"] * 100.0 for row in history]

    best_idx = int(np.argmax(val_f1s))
    best_ep = epochs[best_idx]
    best_f1 = val_f1s[best_idx]
    best_acc = val_accs[best_idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    fig.suptitle(f"3D Multi-Branch Conformer — 10 Signs + 'other' ({max(epochs)} Epochs)",
                 fontsize=13, fontweight="bold", y=0.98)

    ax1.plot(epochs, losses, color="#1f77b4", linewidth=2.2, label="Train Loss")
    ax1.set_title("Training Loss vs. Epoch", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Loss", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=9)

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
    plt.savefig(OUT_EPOCH_PNG, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    all_labels = json.load(open("processed/labels.json"))
    y_all = np.load("processed/y.npy")
    pid_all = np.load("processed/participants.npy")
    lengths_all = np.load("processed/lengths.npy").astype(np.float32)
    X_mmap = np.load("processed/X.npy", mmap_mode="r")

    idx_sub, y, labels = build_10_plus_other_indices(all_labels, y_all, seed=SEED)
    n_cls = len(labels)
    pid = pid_all[idx_sub]
    lengths = lengths_all[idx_sub]

    n_target_clips = int((y < 10).sum())
    n_other_clips = int((y == 10).sum())
    print(f"Classes ({n_cls}): {labels}")
    print(f"Sampled {len(idx_sub)} clips ({n_target_clips} target + {n_other_clips} 'other') — repairing short gaps...")

    X_sub = np.array(X_mmap[idx_sub], dtype=np.float32).reshape(-1, T_FRAMES, N_LM_TOTAL, 3)
    X_sub = repair_short_gaps_batch(X_sub, max_gap=3)

    tr_mask, va_mask, te_mask = split_signers(pid, seed=SEED)
    X_tr, y_tr, L_tr = X_sub[tr_mask], y[tr_mask], lengths[tr_mask]
    X_va, y_va, L_va = X_sub[va_mask], y[va_mask], lengths[va_mask]
    X_te, y_te, L_te = X_sub[te_mask], y[te_mask], lengths[te_mask]

    print(f"device: cpu | threads: {MAX_THREADS} | classes: {n_cls} | "
          f"train {len(y_tr)} | val {len(y_va)} | test {len(y_te)}")
    print("Computing 3D training feature mean/std...")
    mu, sd = compute_feature_stats(X_tr, L_tr)

    cfg = {
        "n_classes": n_cls,
        "lh_dim": 379,
        "rh_dim": 379,
        "pf_dim": 734,
        "dim": 320,
        "num_blocks": 4,
        "num_heads": 4,
        "ffn_dim": 640,
        "conv_kernel": 7,
    }
    model = MultiBranchASLConformer(**cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"3D Conformer initialized: {n_params:,} params | {n_cls} classes (10 signs + 'other')")

    cls_counts = np.bincount(y_tr, minlength=n_cls).astype(np.float32)
    cls_weights = torch.tensor((cls_counts.max() / np.maximum(cls_counts, 1.0)) ** 0.5)

    optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(y_tr) / BATCH_SIZE)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=MAX_LR,
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.12,
    )

    ema_helper = None
    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0
    history = []
    t0 = time.time()

    print("Starting 11-class (10 + 'other') 3D Multi-Branch Conformer training...")
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = np.random.permutation(len(y_tr))
        total_loss = 0.0
        n_batches = 0
        phase2 = ep > WARMUP_EPOCHS

        for start in range(0, len(y_tr), BATCH_SIZE):
            b_idx = perm[start:start + BATCH_SIZE]
            xb_np = X_tr[b_idx]
            yb = torch.from_numpy(y_tr[b_idx])
            lb = torch.from_numpy(L_tr[b_idx])

            aug_x = torch.empty((len(b_idx), T_FRAMES, N_LM_TOTAL, 3), dtype=torch.float32)
            for j in range(len(b_idx)):
                aug_x[j] = augment_clip_3d(torch.from_numpy(xb_np[j]), apply_cutout=phase2)

            feat = (features_3d_torch(aug_x, lb) - mu) / sd

            off = LABEL_SMOOTHING / n_cls
            target_probs = torch.full((len(b_idx), n_cls), off, dtype=torch.float32)
            target_probs.scatter_(1, yb.unsqueeze(1), 1.0 - LABEL_SMOOTHING + off)

            if phase2 and torch.rand(1).item() < 0.45:
                lam = float(np.random.beta(0.35, 0.35))
                m_perm = torch.randperm(len(b_idx))
                feat = lam * feat + (1.0 - lam) * feat[m_perm]
                target_probs = lam * target_probs + (1.0 - lam) * target_probs[m_perm]

            logits = model(feat)
            loss = weighted_soft_ce(logits, target_probs, cls_weights)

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
        val_probs = evaluate(eval_net, X_va, L_va, mu, sd)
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
    test_probs = evaluate(model, X_te, L_te, mu, sd)
    test_preds = test_probs.argmax(axis=-1)

    t1 = topk_acc(test_probs, y_te, 1)
    t3 = topk_acc(test_probs, y_te, 3)
    t5 = topk_acc(test_probs, y_te, 5)
    test_f1 = float(f1_score(y_te, test_preds, average="macro"))

    target_only = y_te < 10
    target_acc = float(accuracy_score(y_te[target_only], test_preds[target_only]))

    print(f"\nTEST 3D Conformer (10 + 'other')  top-1 acc {t1:.3f}   top-3 acc {t3:.3f}   "
          f"top-5 acc {t5:.3f}   macro-F1 {test_f1:.3f}   target-10 acc {target_acc:.3f}   "
          f"(best val macro-F1 {best_val_f1:.3f} @ ep {best_epoch})")

    report_str = classification_report(y_te, test_preds, target_names=labels, digits=3, zero_division=0)
    print("\nPer-class test breakdown:\n" + report_str)
    with open(OUT_REPORT, "w") as fh:
        fh.write(report_str)

    cm = confusion_matrix(y_te, test_preds, labels=list(range(n_cls)))
    with open(OUT_CM, "w") as fh:
        fh.write(",".join(labels) + "\n")
        np.savetxt(fh, cm, fmt="%d", delimiter=",")

    with open(OUT_HISTORY, "w") as fh:
        json.dump(history, fh, indent=2)

    torch.save({
        "model_state": best_state,
        "labels": labels,
        "config": cfg,
        "means": mu.cpu(),
        "stds": sd.cpu(),
        "test_probs": test_probs,
    }, OUT_MODEL)

    save_presentation_plots(labels, cm, history, t1)

    total_min = (time.time() - t0) / 60.0
    print(f"Saved {OUT_MODEL}, {OUT_REPORT}, {OUT_CM}, {OUT_HISTORY}, "
          f"{OUT_CM_PNG}, and {OUT_EPOCH_PNG} in {total_min:.1f} min")


if __name__ == "__main__":
    main()