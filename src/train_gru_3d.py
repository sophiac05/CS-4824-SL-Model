"""
train_gru_3d.py  -  Controlled 50-Class 3D Multi-Branch BiGRU for Apples-to-Apples Comparison

Matches train_conformer.py 1-to-1 on every input & training variable:
  1. Exact same 50-word vocabulary & class order (loaded from conformer_50_model.pt).
  2. Exact same signer-disjoint split (SEED=0 -> 12,524 train / 2,875 val / 3,718 test clips).
  3. Exact same 124 3D landmarks -> 1,492 biomechanical features (379 LH, 379 RH, 734 Pose/Face).
  4. Same Multi-Branch anatomical stems (379->128, 379->128, 734->384->192 -> merge 320),
     followed by a 3-layer Bidirectional GRU (512 dims) + Tri-Modal Pooling (1,536 dims).
  5. Same 75-epoch schedule (MAX_LR=1.5e-3, Phase-2 Mixup + Cutout @ Ep 21, EMA @ Ep 40).
  6. Saves gru_3d_50_model.pt, gru_3d_50_classification_report.txt, gru_3d_50_confusion_matrix.csv,
     and gru_3d_50_history.json, then prints a 3-way ablation + ensemble table at the end.

Run from src/:
    python -u train_gru_3d.py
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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

torch.set_num_threads(int(MAX_THREADS))

# ---------------------------------------------------------------------------
# Configuration (Matched 1-to-1 with train_conformer.py)
# ---------------------------------------------------------------------------
SEED = 0
T_FRAMES = 32
N_LM_TOTAL = 124

BATCH_SIZE = 64
EPOCHS = 75
MAX_LR = 1.5e-3
WEIGHT_DECAY = 2e-2
LABEL_SMOOTHING = 0.08
WARMUP_EPOCHS = 20          # Enables Mixup + temporal cutout from Epoch 21 onward
EMA_START_EPOCH = 40
EMA_DECAY = 0.995

CONFORMER_CKPT = "conformer_50_model.pt"
GRU_2D_CKPT = "gru_50_model.pt"

OUT_MODEL = "gru_3d_50_model.pt"
OUT_REPORT = "gru_3d_50_classification_report.txt"
OUT_CM = "gru_3d_50_confusion_matrix.csv"
OUT_HISTORY = "gru_3d_50_history.json"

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
# 3D Spatial & Temporal Augmentation (Training Only)
# ---------------------------------------------------------------------------
def mirror_3d(x):
    """Horizontally flip x-axis and swap left/right hands and upper-arm joints."""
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


def augment_clip_3d(x, apply_cutout=False):
    """Apply random 3D spatial and temporal augmentations to one (32, 124, 3) clip."""
    # 1. 50% anatomical left-right mirror
    if torch.rand(1).item() < 0.5:
        x = mirror_3d(x)

    # 2. Temporal crop & resample (70%..100% of clip)
    if torch.rand(1).item() < 0.85:
        frac = 0.70 + 0.30 * torch.rand(1).item()
        sub_len = max(8, int(round(T_FRAMES * frac)))
        start = torch.randint(0, T_FRAMES - sub_len + 1, (1,)).item()
        idx = torch.linspace(start, start + sub_len - 1, T_FRAMES).round().long()
        x = x[idx]

    valid = (x.abs().sum(dim=-1, keepdim=True) > 0).float()

    # 3. Random 3D Y-axis (yaw) and Z-axis (roll) rotation (+-12 deg)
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

    # 4. Random scale, 3D shift, and Gaussian landmark jitter
    scale = 0.90 + 0.20 * torch.rand(1).item()
    shift = torch.randn(1, 1, 3) * 0.025
    noise = torch.randn_like(x) * 0.007
    x = (x * scale + shift + noise) * valid

    # 5. Phase-2 temporal frame cutout (drops 2..4 contiguous frames)
    if apply_cutout and torch.rand(1).item() < 0.40:
        cut_len = torch.randint(2, 5, (1,)).item()
        cut_start = torch.randint(0, T_FRAMES - cut_len + 1, (1,)).item()
        x[cut_start:cut_start + cut_len] = 0.0

    return x


# ---------------------------------------------------------------------------
# 3D Biomechanical Feature Extraction (1,492 Dims: 379 LH + 379 RH + 734 PF)
# ---------------------------------------------------------------------------
def _bone_cos_3d(pa, pb, pc, va, vb, vc):
    """Cosine of angle at joint pb formed by segments (pa - pb) and (pc - pb)."""
    u = pa - pb
    w = pc - pb
    dot = (u * w).sum(dim=-1)
    denom = (torch.norm(u, dim=-1) * torch.norm(w, dim=-1)).clamp(min=1e-6)
    mask = va * vb * vc
    return ((dot / denom) * mask).unsqueeze(-1)


def _hand_branch_3d(hand, hand_v, wrist_v, pf, pf_v):
    """Compute 379 3D biomechanical features for one 21-landmark hand."""
    B, T, _, _ = hand.shape

    h_rel = (hand - hand[:, :, 0:1, :]) * hand_v.unsqueeze(-1)
    palm = torch.norm(h_rel[:, :, 9, :], dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-4)
    h_norm = (h_rel / palm) * hand_v.unsqueeze(-1)

    pair_v = hand_v[:, 1:] * hand_v[:, :-1]
    vel = torch.zeros_like(hand)
    vel[:, 1:] = (hand[:, 1:] - hand[:, :-1]) * pair_v.unsqueeze(-1)

    acc = torch.zeros_like(hand)
    acc[:, 2:] = (vel[:, 2:] - vel[:, 1:-1]) * (pair_v[:, 1:] * pair_v[:, :-1]).unsqueeze(-1)

    # 15 finger joint flexion cosine angles (3 joints x 5 fingers)
    fingers = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
    angles = []
    for mcp, pip, dip, tip in fingers:
        angles.append(_bone_cos_3d(hand[:, :, 0], hand[:, :, mcp], hand[:, :, pip],
                                   hand_v[:, :, 0], hand_v[:, :, mcp], hand_v[:, :, pip]))
        angles.append(_bone_cos_3d(hand[:, :, mcp], hand[:, :, pip], hand[:, :, dip],
                                   hand_v[:, :, mcp], hand_v[:, :, pip], hand_v[:, :, dip]))
        angles.append(_bone_cos_3d(hand[:, :, pip], hand[:, :, dip], hand[:, :, tip],
                                   hand_v[:, :, pip], hand_v[:, :, dip], hand_v[:, :, tip]))
    angles_cat = torch.cat(angles, dim=-1)  # (B, T, 15)

    # 10 palm-normalized fingertip-to-wrist & fingertip-to-fingertip distances
    tips = [4, 8, 12, 16, 20]
    tip_wrist = [torch.norm(h_norm[:, :, t], dim=-1, keepdim=True) * hand_v[:, :, t:t + 1] for t in tips]
    tip_pairs = [(4, 8), (4, 12), (4, 16), (4, 20), (8, 12)]
    inter_tip = [
        torch.norm(h_norm[:, :, a] - h_norm[:, :, b], dim=-1, keepdim=True)
        * hand_v[:, :, a:a + 1] * hand_v[:, :, b:b + 1]
        for a, b in tip_pairs
    ]
    dists_cat = torch.cat(tip_wrist + inter_tip, dim=-1)  # (B, T, 10)

    # 39 3D wrist-to-pose/face spatial anchor offsets (13 anchors x 3 coords)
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
    """
    Extract 1,492 3D biomechanical features per frame from (B, 32, 124, 3):
      - lh_feat: (B, 32, 379)
      - rh_feat: (B, 32, 379)
      - pf_feat: (B, 32, 734)
    """
    B, T, _, _ = x.shape
    valid = (x.abs().sum(dim=-1) > 0).float()

    lh = x[:, :, 0:21, :]
    rh = x[:, :, 21:42, :]
    pf = x[:, :, 42:, :]        # 82 landmarks (6 arm joints + 76 face landmarks)

    lh_v = valid[:, :, 0:21]
    rh_v = valid[:, :, 21:42]
    pf_v = valid[:, :, 42:]
    lw_v = valid[:, :, 0:1]
    rw_v = valid[:, :, 21:22]

    lh_feat = _hand_branch_3d(lh, lh_v, lw_v, pf, pf_v)
    rh_feat = _hand_branch_3d(rh, rh_v, rw_v, pf, pf_v)

    # Pose + Face 3D coordinates, velocities, and nose-centered facial geometry (720 dims)
    pair_pf_v = pf_v[:, 1:] * pf_v[:, :-1]
    pf_vel = torch.zeros_like(pf)
    pf_vel[:, 1:] = (pf[:, 1:] - pf[:, :-1]) * pair_pf_v.unsqueeze(-1)

    face = pf[:, :, 6:, :]      # 76 face landmarks
    face_v = pf_v[:, :, 6:]
    nose = face[:, :, 0:1, :]
    nose_v = face_v[:, :, 0:1]
    face_rel = ((face - nose) * (face_v * nose_v).unsqueeze(-1)).reshape(B, T, 228)

    # 14 geometric & temporal descriptors (720 + 14 = 734 dims)
    l_elbow_cos = _bone_cos_3d(x[:, :, 42], x[:, :, 44], x[:, :, 46],
                               valid[:, :, 42], valid[:, :, 44], valid[:, :, 46])
    r_elbow_cos = _bone_cos_3d(x[:, :, 43], x[:, :, 45], x[:, :, 47],
                               valid[:, :, 43], valid[:, :, 45], valid[:, :, 47])
    inter_wrist_dist = (torch.norm(lh[:, :, 0] - rh[:, :, 0], dim=-1, keepdim=True) * lw_v * rw_v)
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
# Multi-Branch 3D Bidirectional GRU Architecture
# ---------------------------------------------------------------------------
class MultiBranchASLBiGRU(nn.Module):
    def __init__(self, n_classes, lh_dim=379, rh_dim=379, pf_dim=734, dim=320, hid=256, num_layers=3):
        super().__init__()
        self.lh_dim = lh_dim
        self.rh_dim = rh_dim
        self.pf_dim = pf_dim

        # Identical three-branch anatomical front end as MultiBranchASLConformer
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

        # 3-layer Bidirectional GRU sequence encoder
        self.gru = nn.GRU(
            input_size=dim,
            hidden_size=hid,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.35 if num_layers > 1 else 0.0,
        )
        bi_dim = hid * 2  # 512

        # Tri-modal temporal pooling: Mean + Max + Learned Attention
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
        lh = self.lh_stem(x[..., :self.lh_dim])
        rh = self.rh_stem(x[..., self.lh_dim:self.lh_dim + self.rh_dim])
        pf = self.pf_stem(x[..., self.lh_dim + self.rh_dim:])

        h = self.merge(torch.cat([lh, rh, pf], dim=-1))     # (B, 32, 320)
        h, _ = self.gru(h)                                  # (B, 32, 512)

        mean_p = h.mean(dim=1)
        max_p = h.max(dim=1).values
        weights = torch.softmax(self.attn_pool(h), dim=1)
        attn_p = (h * weights).sum(dim=1)

        pooled = torch.cat([mean_p, max_p, attn_p], dim=-1)  # (B, 1536)
        return self.head(pooled)


# ---------------------------------------------------------------------------
# Exponential Moving Average (EMA) & Weighted Soft Cross-Entropy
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
    per_sample = -(target_probs * log_p).sum(dim=-1) * sample_weights
    return per_sample.mean()


# ---------------------------------------------------------------------------
# Evaluation & 3-Way Model Comparison
# ---------------------------------------------------------------------------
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
        logits = model(feat)
        probs_list.append(torch.softmax(logits, dim=-1).numpy())
    return np.concatenate(probs_list, axis=0)


def topk_acc(probs, y_true, k):
    topk = np.argsort(probs, axis=-1)[:, -k:]
    return float(np.mean([y_true[i] in topk[i] for i in range(len(y_true))]))


def print_ablation_comparison(gru3d_probs, y_te, labels, X_te_3d, L_te):
    rows = []

    if os.path.exists(GRU_2D_CKPT):
        try:
            g2 = torch.load(GRU_2D_CKPT, map_location="cpu", weights_only=False)
            if g2.get("labels") == labels and "test_probs" in g2:
                rows.append(("1. 2D BiGRU (48-lm, 362-feat)", g2["test_probs"]))
        except Exception:
            pass

    rows.append(("2. 3D Multi-Branch BiGRU (124-lm)", gru3d_probs))

    conf_probs = None
    if os.path.exists(CONFORMER_CKPT):
        try:
            import train_conformer as tc
            ckpt = torch.load(CONFORMER_CKPT, map_location="cpu", weights_only=False)
            if ckpt.get("labels") == labels:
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
                conf_probs = tc.evaluate(conf_model, X_te_3d, L_te, ckpt["means"], ckpt["stds"])
                rows.append(("3. 3D Multi-Branch Conformer (124-lm)", conf_probs))
        except Exception as exc:
            print(f"\n[Note] Could not load Conformer checkpoint for comparison: {exc}")

    if conf_probs is not None:
        rows.append(("4. Ensemble (0.55 3D-Conf + 0.45 3D-GRU)", 0.55 * conf_probs + 0.45 * gru3d_probs))

    print("\n" + "=" * 82)
    print(f"CONTROLLED 50-CLASS ABLATION TABLE (SAME UNSEEN TEST SIGNERS, N = {len(y_te)})")
    print("=" * 82)
    for name, p in rows:
        preds = p.argmax(axis=-1)
        print(f"  {name:40s} | Top-1: {topk_acc(p, y_te, 1):.3f} | "
              f"Top-3: {topk_acc(p, y_te, 3):.3f} | Top-5: {topk_acc(p, y_te, 5):.3f} | "
              f"Macro-F1: {f1_score(y_te, preds, average='macro'):.3f}")
    print("=" * 82)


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
    lengths = lengths_all[mask]

    print(f"Loading {mask.sum()} clips ({n_cls} classes, 124 3D landmarks) into RAM and repairing short gaps...")
    X_sub = np.array(X_mmap[mask], dtype=np.float32).reshape(-1, T_FRAMES, N_LM_TOTAL, 3)
    X_sub = repair_short_gaps_batch(X_sub, max_gap=3)

    tr_mask, va_mask, te_mask = split_signers(pid, seed=SEED)
    X_tr, y_tr, L_tr = X_sub[tr_mask], y[tr_mask], lengths[tr_mask]
    X_va, y_va, L_va = X_sub[va_mask], y[va_mask], lengths[va_mask]
    X_te, y_te, L_te = X_sub[te_mask], y[te_mask], lengths[te_mask]

    print(f"device: cpu | threads: {MAX_THREADS} | classes: {n_cls} | "
          f"train {len(y_tr)} | val {len(y_va)} | test {len(y_te)}")
    print("Computing 3D training feature mean/std...")
    mu, sd = compute_feature_stats(X_tr, L_tr)

    model = MultiBranchASLBiGRU(n_classes=n_cls, lh_dim=379, rh_dim=379, pf_dim=734, dim=320, hid=256, num_layers=3)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"3D BiGRU initialized: {n_params:,} params | stems (379, 379, 734) -> dim 320 -> bi-hid 512")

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

    print("Starting 3D Multi-Branch BiGRU training...")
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

            # Label smoothing + Phase-2 Mixup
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

    print(f"\nTEST 3D BiGRU ({n_cls} classes)  top-1 acc {t1:.3f}   top-3 acc {t3:.3f}   "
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
    print("\nTop 15 3D BiGRU confused sign pairs (true -> predicted):")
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

    # Print controlled 3-way ablation + ensemble table
    print_ablation_comparison(test_probs, y_te, labels, X_te, L_te)


if __name__ == "__main__":
    main()