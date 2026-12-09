"""
train_conformer_handnorm.py  -  50-Class 3D Multi-Branch Conformer with Improved Hand & Spatial Normalization

Upgrades over train_conformer.py (all other hyperparameters, 8 heads, and SEED=0 split held identical):
1. Clip-median palm length normalization (eliminates single-frame monocular z-depth scale jitter).
2. Unit-normalized 3D bone direction vectors (60d/hand) + 15 intrinsic finger joint flexion cosines (15d/hand).
3. Torso-centered, shoulder-width-scaled global coordinates (replaces raw camera-frame coordinates).
4. Scale-normalized velocities, accelerations, and wrist-to-face spatial anchors.
5. Mask-aware Z-score standardization (computes mean/std on detected frames only and keeps missing frames at 0.0).

Saves:
  - conformer_50_handnorm_model.pt
  - conformer_50_handnorm_classification_report.txt
  - conformer_50_handnorm_confusion_matrix.csv
  - training_history_handnorm.json

Run from src/:
    python -u train_conformer_handnorm.py
"""
import ctypes
import os

# Dedicate all logical CPU cores before importing NumPy / PyTorch
N_CORES = os.cpu_count() or 8
MAX_THREADS = str(N_CORES)
os.environ["OMP_NUM_THREADS"] = MAX_THREADS
os.environ["MKL_NUM_THREADS"] = MAX_THREADS
os.environ["OPENBLAS_NUM_THREADS"] = MAX_THREADS
os.environ["NUMEXPR_NUM_THREADS"] = MAX_THREADS
os.environ["VECLIB_MAXIMUM_THREADS"] = MAX_THREADS

import copy
import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def boost_process_priority():
    """Set Windows process priority to High so OS background tasks do not steal CPU cycles."""
    if os.name == "nt":
        try:
            HIGH_PRIORITY_CLASS = 0x00000080
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, HIGH_PRIORITY_CLASS)
        except Exception:
            pass


boost_process_priority()
torch.set_num_threads(N_CORES)
try:
    torch.set_num_interop_threads(max(1, N_CORES // 2))
except RuntimeError:
    pass
torch.set_flush_denormal(True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Configuration (Identical to 8-Head Baseline for Controlled Comparison)
# ---------------------------------------------------------------------------
SEED = 0
T_FRAMES = 32
N_LM = 124

BATCH_SIZE = 64
EPOCHS = 75
WARMUP_EPOCHS = 20          # Phase 1: clean alignment; Phase 2 (21..75): Mixup + Cutout
MAX_LR = 1.5e-3
WEIGHT_DECAY = 2e-2
LABEL_SMOOTHING = 0.08
MIXUP_PROB = 0.30
MIXUP_ALPHA = 0.20
EMA_START_EPOCH = 40
EMA_DECAY = 0.995

OUT_MODEL = "conformer_50_handnorm_model.pt"
OUT_REPORT = "conformer_50_handnorm_classification_report.txt"
OUT_CM = "conformer_50_handnorm_confusion_matrix.csv"
OUT_HISTORY = "training_history_handnorm.json"

TARGET_WORDS = [
    # Greetings & social responses (8)
    "hello", "bye", "please", "thankyou", "yes", "no", "wait", "finish",
    # Core actions (18)
    "go", "eat", "drink", "sleep", "wake", "hear", "see", "read", "jump",
    "dance", "open", "close", "give", "find", "make", "think", "talk", "smile",
    # Questions (3)
    "who", "where", "why",
    # People & animals (10)
    "mom", "dad", "grandma", "grandpa", "boy", "girl", "dog", "cat", "bird", "fish",
    # Everyday objects, food & places (7)
    "home", "book", "water", "milk", "pizza", "apple", "car",
    # Descriptors (4)
    "happy", "sad", "hot", "cold",
]

# 21-point hand bone parent indices (index 0 is wrist)
HAND_PARENTS = [0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
FINGER_CHAINS = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]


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
    """Linearly interpolate short 1..max_gap frame MediaPipe dropouts per landmark in RAM once."""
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
# 3D Data Augmentation (Training Only)
# ---------------------------------------------------------------------------
def mirror_3d(x):
    """Horizontally flip x-coordinates and swap left/right hands, arms, and symmetric face points."""
    x = x.clone()
    x[..., 0] = -x[..., 0]

    lh = x[:, 0:21].clone()
    x[:, 0:21] = x[:, 21:42]
    x[:, 21:42] = lh

    for l_idx, r_idx in [(42, 43), (44, 45), (46, 47)]:
        tmp = x[:, l_idx].clone()
        x[:, l_idx] = x[:, r_idx]
        x[:, r_idx] = tmp

    rf = x[:, 56:90].clone()
    x[:, 56:90] = x[:, 90:124]
    x[:, 90:124] = rf
    return x


def augment_clip(x, log_len, use_cutout=False):
    """Apply random 3D spatial, temporal, and frame-cutout augmentations to one (32, 124, 3) clip."""
    if torch.rand(1).item() < 0.5:
        x = mirror_3d(x)

    if torch.rand(1).item() < 0.85:
        frac = 0.72 + 0.28 * torch.rand(1).item()
        sub_len = max(8, int(round(T_FRAMES * frac)))
        start = torch.randint(0, T_FRAMES - sub_len + 1, (1,)).item()
        idx = torch.linspace(start, start + sub_len - 1, T_FRAMES).round().long()
        x = x[idx]
        orig_len = torch.expm1(log_len) * frac
        log_len = torch.log1p(orig_len)

    valid = (x.abs().sum(dim=-1, keepdim=True) > 0).float()

    if torch.rand(1).item() < 0.75:
        theta = (torch.rand(1).item() * 2.0 - 1.0) * math.radians(12.0)
        c, s = math.cos(theta), math.sin(theta)
        rx = c * x[..., 0] - s * x[..., 1]
        ry = s * x[..., 0] + c * x[..., 1]
        x = torch.stack([rx, ry, x[..., 2]], dim=-1)

    scale = 0.90 + 0.20 * torch.rand(1).item()
    shift = (torch.randn(1, 1, 3) * 0.03)
    noise = torch.randn_like(x) * 0.008
    x = (x * scale + shift + noise) * valid

    if use_cutout and torch.rand(1).item() < 0.40:
        cut_len = torch.randint(2, 4, (1,)).item()
        cut_start = torch.randint(0, T_FRAMES - cut_len + 1, (1,)).item()
        x[cut_start:cut_start + cut_len] = 0.0

    return x, log_len


# ---------------------------------------------------------------------------
# Improved Hand & Torso-Normalized 3D Biomechanical Feature Extraction
# ---------------------------------------------------------------------------
def _bone_cos_3d(pa, pb, pc, va, vb, vc):
    """Cosine of angle at joint pb between segments (pa - pb) and (pc - pb)."""
    u = pa - pb
    w = pc - pb
    dot = (u * w).sum(dim=-1)
    denom = (torch.norm(u, dim=-1) * torch.norm(w, dim=-1)).clamp(min=1e-6)
    mask = va * vb * vc
    return ((dot / denom) * mask).unsqueeze(-1)


def _single_hand_features_norm(hand, nose_tip, mid_sh, clip_sh_w):
    """
    Compute 394 scale- and translation-invariant biomechanical features per frame for one 21-pt 3D hand:
      - 63 torso-centered, shoulder-width-scaled 3D coordinates (replaces raw camera coords)
      - 63 wrist-relative 3D coordinates
      - 63 clip-median palm-normalized 3D coordinates (eliminates single-frame z-scale jitter)
      - 60 unit-normalized 3D parent-child bone direction vectors
      - 15 intrinsic finger joint flexion cosines (MCP, PIP, DIP across all 5 digits)
      - 63 palm-scale-normalized masked 3D velocities
      - 63 palm-scale-normalized masked 3D accelerations
      -  3 shoulder-width-normalized wrist-to-nose 3D offset vector
      -  1 wrist presence flag
    """
    B, T, _, _ = hand.shape
    valid = (hand.abs().sum(dim=-1) > 0).float()           # (B, T, 21)
    wrist_valid = valid[:, :, 0:1]                          # (B, T, 1)

    # 1. Torso-centered, shoulder-width-normalized global hand position
    torso_hand = ((hand - mid_sh.unsqueeze(2)) / clip_sh_w.unsqueeze(-1)) * valid.unsqueeze(-1)

    # 2. Wrist-relative coordinates
    wrist = hand[:, :, 0:1, :]
    rel = (hand - wrist) * valid.unsqueeze(-1)              # (B, T, 21, 3)

    # 3. Clip-stabilized palm length (median across valid frames in each clip)
    frame_palm = torch.norm(rel[:, :, 9, :], dim=-1)        # (B, T)
    palm_valid = (valid[:, :, 0] > 0) & (valid[:, :, 9] > 0)
    clip_palm = torch.full((B, 1, 1, 1), 0.10, device=hand.device, dtype=hand.dtype)
    for b in range(B):
        vp = frame_palm[b][palm_valid[b]]
        if vp.numel() > 0:
            clip_palm[b, 0, 0, 0] = vp.median().clamp(min=1e-4)

    norm_hand = (rel / clip_palm) * valid.unsqueeze(-1)

    # 4. Unit-normalized 3D bone vectors (pure finger segment orientation)
    raw_bones = hand[:, :, 1:, :] - hand[:, :, HAND_PARENTS[1:], :]
    bone_valid = (valid[:, :, 1:] * valid[:, :, HAND_PARENTS[1:]]).unsqueeze(-1)
    bone_len = torch.norm(raw_bones, dim=-1, keepdim=True).clamp(min=1e-5)
    unit_bones = (raw_bones / bone_len) * bone_valid

    # 5. Intrinsic finger flexion angles (MCP, PIP, DIP cosines = 15 dims)
    angles = []
    for mcp, pip, dip, tip in FINGER_CHAINS:
        angles.append(_bone_cos_3d(hand[:, :, 0], hand[:, :, mcp], hand[:, :, pip],
                                   valid[:, :, 0], valid[:, :, mcp], valid[:, :, pip]))
        angles.append(_bone_cos_3d(hand[:, :, mcp], hand[:, :, pip], hand[:, :, dip],
                                   valid[:, :, mcp], valid[:, :, pip], valid[:, :, dip]))
        angles.append(_bone_cos_3d(hand[:, :, pip], hand[:, :, dip], hand[:, :, tip],
                                   valid[:, :, pip], valid[:, :, dip], valid[:, :, tip]))
    angles_cat = torch.cat(angles, dim=-1)                  # (B, T, 15)

    # 6. Palm-scale-normalized velocity & acceleration
    pair_v1 = valid[:, 1:] * valid[:, :-1]
    vel = torch.zeros_like(hand)
    vel[:, 1:] = ((hand[:, 1:] - hand[:, :-1]) / clip_palm) * pair_v1.unsqueeze(-1)

    pair_v2 = pair_v1[:, 1:] * pair_v1[:, :-1]
    acc = torch.zeros_like(hand)
    acc[:, 2:] = (vel[:, 2:] - vel[:, 1:-1]) * pair_v2.unsqueeze(-1)

    # 7. Shoulder-width-normalized wrist-to-nose offset
    nose_valid = (nose_tip.abs().sum(dim=-1, keepdim=True) > 0).float()
    to_nose = ((hand[:, :, 0, :] - nose_tip) / clip_sh_w) * (wrist_valid * nose_valid)

    return torch.cat([
        torso_hand.reshape(B, T, 63),
        rel.reshape(B, T, 63),
        norm_hand.reshape(B, T, 63),
        unit_bones.reshape(B, T, 60),
        angles_cat,
        vel.reshape(B, T, 63),
        acc.reshape(B, T, 63),
        to_nose,
        wrist_valid,
    ], dim=-1)  # (B, T, 394)


def features_3d_torch(x, log_len):
    """
    Extract normalized anatomical feature streams and per-branch valid frame masks:
      - lh_feat : (B, 32, 394), lh_frame_v : (B, 32, 1)
      - rh_feat : (B, 32, 394), rh_frame_v : (B, 32, 1)
      - pf_feat : (B, 32, 734), pf_frame_v : (B, 32, 1)
    """
    B, T, _, _ = x.shape
    lh = x[:, :, 0:21, :]
    rh = x[:, :, 21:42, :]
    pf = x[:, :, 42:124, :]
    nose_tip = x[:, :, 52, :]

    # Compute torso anchor (mid-shoulder) and clip-median shoulder width
    l_sh = x[:, :, 42, :]
    r_sh = x[:, :, 43, :]
    l_sh_v = (l_sh.abs().sum(dim=-1) > 0)
    r_sh_v = (r_sh.abs().sum(dim=-1) > 0)
    both_sh_v = l_sh_v & r_sh_v

    mid_sh = torch.where(
        both_sh_v.unsqueeze(-1),
        0.5 * (l_sh + r_sh),
        torch.where(l_sh_v.unsqueeze(-1), l_sh, torch.where(r_sh_v.unsqueeze(-1), r_sh, nose_tip)),
    )  # (B, T, 3)

    sh_dist = torch.norm(r_sh - l_sh, dim=-1)               # (B, T)
    clip_sh_w = torch.full((B, 1, 1), 0.35, device=x.device, dtype=x.dtype)
    for b in range(B):
        vs = sh_dist[b][both_sh_v[b]]
        if vs.numel() > 0:
            clip_sh_w[b, 0, 0] = vs.median().clamp(min=1e-3)

    lh_feat = _single_hand_features_norm(lh, nose_tip, mid_sh, clip_sh_w)
    rh_feat = _single_hand_features_norm(rh, nose_tip, mid_sh, clip_sh_w)

    # Torso- and shoulder-normalized Pose + Face stream (734 dims)
    pf_valid = (pf.abs().sum(dim=-1) > 0).float()
    pf_norm = ((pf - mid_sh.unsqueeze(2)) / clip_sh_w.unsqueeze(-1)) * pf_valid.unsqueeze(-1)

    face = x[:, :, 48:124, :]
    face_valid = (face.abs().sum(dim=-1) > 0).float()
    nose_valid = (nose_tip.abs().sum(dim=-1) > 0).float().unsqueeze(-1)
    face_rel = ((face - nose_tip.unsqueeze(2)) / clip_sh_w.unsqueeze(-1)) * (face_valid * nose_valid).unsqueeze(-1)

    pair_pf = pf_valid[:, 1:] * pf_valid[:, :-1]
    pf_vel = torch.zeros_like(pf)
    pf_vel[:, 1:] = ((pf[:, 1:] - pf[:, :-1]) / clip_sh_w.unsqueeze(-1)) * pair_pf.unsqueeze(-1)

    sh_scale_2d = clip_sh_w.squeeze(-1)                     # (B, 1)

    def safe_norm_dist(idx_a, idx_b):
        pa, pb = x[:, :, idx_a, :], x[:, :, idx_b, :]
        va = (pa.abs().sum(dim=-1) > 0).float()
        vb = (pb.abs().sum(dim=-1) > 0).float()
        return (torch.norm(pa - pb, dim=-1) / sh_scale_2d) * (va * vb)

    dists = torch.stack([
        safe_norm_dist(0, 21),    # left wrist <-> right wrist
        safe_norm_dist(0, 52),    # left wrist <-> nose
        safe_norm_dist(21, 52),   # right wrist <-> nose
        safe_norm_dist(0, 55),    # left wrist <-> chin
        safe_norm_dist(21, 55),   # right wrist <-> chin
        safe_norm_dist(0, 54),    # left wrist <-> forehead
        safe_norm_dist(21, 54),   # right wrist <-> forehead
        safe_norm_dist(0, 123),   # left wrist <-> left ear-side cheek
        safe_norm_dist(21, 89),   # right wrist <-> right ear-side cheek
        safe_norm_dist(49, 50),   # inner lip vertical aperture
        safe_norm_dist(48, 51),   # outer lip vertical aperture
        safe_norm_dist(75, 79),   # right eye vertical openness
        safe_norm_dist(109, 113), # left eye vertical openness
    ], dim=-1)  # (B, T, 13)

    dur = log_len.view(B, 1, 1).expand(B, T, 1)

    pf_feat = torch.cat([
        pf_norm.reshape(B, T, 246),
        face_rel.reshape(B, T, 228),
        pf_vel.reshape(B, T, 246),
        dists,
        dur,
    ], dim=-1)  # (B, T, 734)

    lh_frame_v = (lh.abs().sum(dim=(-2, -1)) > 0).float().unsqueeze(-1)
    rh_frame_v = (rh.abs().sum(dim=(-2, -1)) > 0).float().unsqueeze(-1)
    pf_frame_v = (pf.abs().sum(dim=(-2, -1)) > 0).float().unsqueeze(-1)

    return (lh_feat, rh_feat, pf_feat), (lh_frame_v, rh_frame_v, pf_frame_v)


# ---------------------------------------------------------------------------
# Asymmetric MultiBranch 3D Conformer Architecture (8 Attention Heads)
# ---------------------------------------------------------------------------
class FeedForwardModule(nn.Module):
    def __init__(self, dim, ffn_dim, drop):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, ffn_dim),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        return self.net(x)


class ConformerConvModule(nn.Module):
    def __init__(self, dim, kernel_size=15, drop=0.25):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Conv1d(dim, dim * 2, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.dw = nn.Conv1d(
            dim, dim, kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2, groups=dim
        )
        self.bn = nn.BatchNorm1d(dim)
        self.act = nn.SiLU()
        self.pw2 = nn.Conv1d(dim, dim, kernel_size=1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = self.norm(x).transpose(1, 2)
        h = self.glu(self.pw1(h))
        h = self.act(self.bn(self.dw(h)))
        h = self.drop(self.pw2(h)).transpose(1, 2)
        return h


class ConformerBlock(nn.Module):
    def __init__(self, dim=320, num_heads=8, ffn_dim=800, conv_kernel=15, drop=0.25, attn_drop=0.20):
        super().__init__()
        self.ffn1 = FeedForwardModule(dim, ffn_dim, drop)
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=attn_drop, batch_first=True)
        self.attn_drop = nn.Dropout(drop)
        self.conv = ConformerConvModule(dim, kernel_size=conv_kernel, drop=drop)
        self.ffn2 = FeedForwardModule(dim, ffn_dim, drop)
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = x + 0.5 * self.ffn1(x)
        h = self.attn_norm(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.attn_drop(attn_out)
        x = x + self.conv(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


class MultiBranchASLConformer(nn.Module):
    def __init__(self, n_classes, lh_dim=394, rh_dim=394, pf_dim=734,
                 dim=320, num_blocks=3, num_heads=8, ffn_dim=800, conv_kernel=15, drop=0.25):
        super().__init__()
        self.lh_stem = nn.Sequential(
            nn.Linear(lh_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.rh_stem = nn.Sequential(
            nn.Linear(rh_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.pf_stem = nn.Sequential(
            nn.Linear(pf_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(384, 192),
            nn.LayerNorm(192),
            nn.GELU(),
        )

        self.merge = nn.Sequential(
            nn.Linear(128 + 128 + 192, dim),
            nn.LayerNorm(dim),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, T_FRAMES, dim) * 0.02)

        self.blocks = nn.ModuleList([
            ConformerBlock(
                dim=dim,
                num_heads=num_heads,
                ffn_dim=ffn_dim,
                conv_kernel=conv_kernel,
                drop=drop,
                attn_drop=0.20,
            )
            for _ in range(num_blocks)
        ])

        self.attn_pool = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Dropout(0.40),
            nn.Linear(dim * 3, n_classes),
        )

    def forward(self, lh, rh, pf):
        h = torch.cat([self.lh_stem(lh), self.rh_stem(rh), self.pf_stem(pf)], dim=-1)
        h = self.merge(h) + self.pos_emb

        for blk in self.blocks:
            h = blk(h)

        mean_p = h.mean(dim=1)
        max_p = h.max(dim=1).values
        weights = torch.softmax(self.attn_pool(h), dim=1)
        attn_p = (h * weights).sum(dim=1)

        pooled = torch.cat([mean_p, max_p, attn_p], dim=-1)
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
        for ema_b, b in zip(self.ema.buffers(), model.buffers()):
            if ema_b.dtype.is_floating_point:
                ema_b.mul_(self.decay).add_(b, alpha=1.0 - self.decay)
            else:
                ema_b.copy_(b)


# ---------------------------------------------------------------------------
# Mask-Aware Feature Statistics & Evaluation Utilities
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_feature_stats(X_tr, L_tr, batch_size=256):
    """Compute per-feature mean and std strictly over valid (detected) frames."""
    n = len(X_tr)
    sums = [None, None, None]
    sq_sums = [None, None, None]
    counts = [0.0, 0.0, 0.0]

    for i in range(0, n, batch_size):
        xb = torch.from_numpy(X_tr[i:i + batch_size]).to(DEVICE)
        lb = torch.from_numpy(L_tr[i:i + batch_size]).to(DEVICE)
        feats, masks = features_3d_torch(xb, lb)
        for k, (f, m) in enumerate(zip(feats, masks)):
            f64 = f.double()
            m64 = m.double()
            s = (f64 * m64).sum(dim=(0, 1))
            sq = ((f64 * f64) * m64).sum(dim=(0, 1))
            sums[k] = s if sums[k] is None else sums[k] + s
            sq_sums[k] = sq if sq_sums[k] is None else sq_sums[k] + sq
            counts[k] += float(m64.sum().item())

    means, stds = [], []
    for s, sq, c in zip(sums, sq_sums, counts):
        denom = max(1.0, c)
        m = (s / denom).float()
        var = (sq / denom - m.double() ** 2).clamp(min=1e-6).sqrt().float()
        means.append(m)
        stds.append(var)
    return means, stds


def standardize_branches(feats, masks, means, stds):
    """Standardize valid frames and keep missing frames strictly at 0.0."""
    out = []
    for f, m, mu, sd in zip(feats, masks, means, stds):
        out.append(((f - mu) / sd) * m)
    return out


@torch.no_grad()
def evaluate(model, X_eval, L_eval, means, stds, batch_size=128):
    model.eval()
    probs_list = []
    for i in range(0, len(X_eval), batch_size):
        xb = torch.from_numpy(X_eval[i:i + batch_size]).to(DEVICE)
        lb = torch.from_numpy(L_eval[i:i + batch_size]).to(DEVICE)
        feats, masks = features_3d_torch(xb, lb)
        lh, rh, pf = standardize_branches(feats, masks, means, stds)
        logits = model(lh, rh, pf)
        probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(probs_list, axis=0)


def topk_acc(probs, y_true, k):
    topk = np.argsort(probs, axis=-1)[:, -k:]
    return float(np.mean([y_true[i] in topk[i] for i in range(len(y_true))]))


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    all_labels = json.load(open("processed/labels.json"))
    y_all = np.load("processed/y.npy")
    pid_all = np.load("processed/participants.npy")
    lengths_all = np.load("processed/lengths.npy").astype(np.float32)
    X_mmap = np.load("processed/X.npy", mmap_mode="r")

    keep_ids = [all_labels.index(w) for w in TARGET_WORDS if w in all_labels]
    if len(keep_ids) < 50:
        counts_full = np.bincount(y_all, minlength=len(all_labels))
        for cid in np.argsort(counts_full)[::-1]:
            if int(cid) not in keep_ids:
                keep_ids.append(int(cid))
            if len(keep_ids) == 50:
                break

    id_map = {old_id: new_id for new_id, old_id in enumerate(keep_ids)}
    mask = np.isin(y_all, keep_ids)

    labels = [all_labels[i] for i in keep_ids]
    n_cls = len(labels)
    y = np.array([id_map[int(v)] for v in y_all[mask]], dtype=np.int64)
    pid = pid_all[mask]
    lengths = lengths_all[mask]

    print(f"Loading {mask.sum()} clips ({n_cls} classes) into RAM and repairing short gaps...")
    X_sub = np.array(X_mmap[mask], dtype=np.float32).reshape(-1, T_FRAMES, N_LM, 3)
    X_sub = repair_short_gaps_batch(X_sub, max_gap=3)

    tr_mask, va_mask, te_mask = split_signers(pid, seed=SEED)
    X_tr, L_tr, y_tr = X_sub[tr_mask], lengths[tr_mask], y[tr_mask]
    X_va, L_va, y_va = X_sub[va_mask], lengths[va_mask], y[va_mask]
    X_te, L_te, y_te = X_sub[te_mask], lengths[te_mask], y[te_mask]

    print(f"device: {DEVICE.type} | cpu_threads: {N_CORES}/{os.cpu_count()} | priority: HIGH | "
          f"classes: {n_cls} | train {len(y_tr)} | val {len(y_va)} | test {len(y_te)}")

    print("Computing valid-frame training feature mean/std (clip-palm & torso-normalized)...")
    means, stds = compute_feature_stats(X_tr, L_tr)
    lh_dim, rh_dim, pf_dim = len(means[0]), len(means[1]), len(means[2])

    model = MultiBranchASLConformer(
        n_classes=n_cls,
        lh_dim=lh_dim,
        rh_dim=rh_dim,
        pf_dim=pf_dim,
        dim=320,
        num_blocks=3,
        num_heads=8,
        ffn_dim=800,
        conv_kernel=15,
        drop=0.25,
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model initialized: {n_params:,} params | stems ({lh_dim}, {rh_dim}, {pf_dim}) -> dim 320 (8 heads)")

    cls_counts = np.bincount(y_tr, minlength=n_cls).astype(np.float32)
    cls_weights = (cls_counts.max() / np.maximum(cls_counts, 1.0)) ** 0.5
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(cls_weights, device=DEVICE),
        label_smoothing=LABEL_SMOOTHING,
    )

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

    print("Starting training with improved hand & torso normalization...")
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = np.random.permutation(len(y_tr))
        total_loss = 0.0
        n_batches = 0
        phase2 = ep > WARMUP_EPOCHS

        for start in range(0, len(y_tr), BATCH_SIZE):
            b_idx = perm[start:start + BATCH_SIZE]
            xb_np = X_tr[b_idx]
            lb_np = L_tr[b_idx]
            yb = torch.from_numpy(y_tr[b_idx]).to(DEVICE)

            aug_x = torch.empty((len(b_idx), T_FRAMES, N_LM, 3), dtype=torch.float32)
            aug_l = torch.empty((len(b_idx),), dtype=torch.float32)
            for j in range(len(b_idx)):
                ax, al = augment_clip(
                    torch.from_numpy(xb_np[j]),
                    torch.tensor(lb_np[j]),
                    use_cutout=phase2,
                )
                aug_x[j] = ax
                aug_l[j] = al

            aug_x = aug_x.to(DEVICE, non_blocking=True)
            aug_l = aug_l.to(DEVICE, non_blocking=True)

            feats, masks = features_3d_torch(aug_x, aug_l)
            lh, rh, pf = standardize_branches(feats, masks, means, stds)

            if phase2 and np.random.rand() < MIXUP_PROB and len(b_idx) > 1:
                lam = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
                shuf = torch.randperm(len(b_idx), device=DEVICE)
                logits = model(
                    lam * lh + (1.0 - lam) * lh[shuf],
                    lam * rh + (1.0 - lam) * rh[shuf],
                    lam * pf + (1.0 - lam) * pf[shuf],
                )
                loss = lam * loss_fn(logits, yb) + (1.0 - lam) * loss_fn(logits, yb[shuf])
            else:
                logits = model(lh, rh, pf)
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
        val_probs = evaluate(eval_net, X_va, L_va, means, stds)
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
            best_state = copy.deepcopy({k: v.cpu() for k, v in eval_net.state_dict().items()})

        if ep == 1 or ep % 5 == 0 or ep == EPOCHS:
            elapsed = (time.time() - t0) / 60.0
            tag = " [EMA]" if ema_helper is not None else ""
            print(f"epoch {ep:2d}  loss {avg_loss:.3f}  val acc {val_acc:.3f}  "
                  f"val macro-F1 {val_f1:.3f}{tag}  ({elapsed:.1f}m)")

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    test_probs = evaluate(model, X_te, L_te, means, stds)
    test_preds = test_probs.argmax(axis=-1)

    t1 = topk_acc(test_probs, y_te, 1)
    t3 = topk_acc(test_probs, y_te, 3)
    t5 = topk_acc(test_probs, y_te, 5)
    test_f1 = float(f1_score(y_te, test_preds, average="macro"))

    print(f"\nTEST Hand-Norm Conformer ({n_cls} classes)  top-1 acc {t1:.3f}   top-3 acc {t3:.3f}   "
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
    print("\nTop 15 confused sign pairs (true -> predicted):")
    for idx in flat_top:
        r, c = divmod(int(idx), n_cls)
        if cm_off[r, c] > 0:
            print(f"  {labels[r]:14s} -> {labels[c]:14s} ({cm_off[r, c]})")

    with open(OUT_HISTORY, "w") as fh:
        json.dump(history, fh, indent=2)

    torch.save({
        "model_state": best_state,
        "labels": labels,
        "means": [m.cpu() for m in means],
        "stds": [s.cpu() for s in stds],
        "test_probs": test_probs,
        "config": {
            "n_classes": n_cls,
            "lh_dim": lh_dim,
            "rh_dim": rh_dim,
            "pf_dim": pf_dim,
            "dim": 320,
            "num_blocks": 3,
            "num_heads": 8,
            "ffn_dim": 800,
            "conv_kernel": 15,
        },
    }, OUT_MODEL)

    total_min = (time.time() - t0) / 60.0
    print(f"\nSaved {OUT_MODEL}, {OUT_REPORT}, {OUT_CM}, and {OUT_HISTORY} in {total_min:.1f} min")


if __name__ == "__main__":
    main()