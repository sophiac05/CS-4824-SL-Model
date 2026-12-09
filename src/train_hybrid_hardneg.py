"""
train_hybrid_hardneg.py  -  50-Class Hybrid Conformer + BiGRU with Hard-Pair Placement Training

Combines:
1. Parallel Temporal Encoders: 8-Head Conformer (local conv + global attention) fused via
   a learned gate with a 2-layer Bidirectional GRU (sequential trajectory memory).
2. Minimal-Pair Placement & Orientation Features (399 dims/hand + 734 dims Pose/Face):
   - 3D palm-normal orientation vector (distinguishes cupped-ear 'listen' vs. pointing 'hear')
   - Index-fingertip & wrist offsets to 5 facial anchors (forehead, nose, chin, left/right cheeks)
   - Clip start-to-end net displacement (separates 'open' vs. 'close' and 'see' vs. 'look')
3. Hard-Pair Margin Loss + 1.35x difficulty weighting on minimal-pair signs
   (listen/hear, look/see, grandma/mom, grandpa/dad, open/close, read/look).

Saves:
  - hybrid_50_model.pt
  - hybrid_50_classification_report.txt
  - hybrid_50_confusion_matrix.csv
  - training_history_hybrid.json

Run from src/:
    python -u train_hybrid_hardneg.py
"""
import ctypes
import os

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
# Configuration
# ---------------------------------------------------------------------------
SEED = 0
T_FRAMES = 32
N_LM = 124

BATCH_SIZE = 64
EPOCHS = 75
WARMUP_EPOCHS = 20
MAX_LR = 1.5e-3
WEIGHT_DECAY = 2e-2
LABEL_SMOOTHING = 0.08
MIXUP_PROB = 0.20           # Reduced slightly so minimal pairs are not over-blended
MIXUP_ALPHA = 0.20
EMA_START_EPOCH = 40
EMA_DECAY = 0.995

OUT_MODEL = "hybrid_50_model.pt"
OUT_REPORT = "hybrid_50_classification_report.txt"
OUT_CM = "hybrid_50_confusion_matrix.csv"
OUT_HISTORY = "training_history_hybrid.json"

TARGET_WORDS = [
    "hello", "bye", "please", "thankyou", "yes", "no", "wait", "finish",
    "go", "eat", "drink", "sleep", "wake", "hear", "see", "read", "jump",
    "dance", "open", "close", "give", "find", "make", "think", "talk", "smile",
    "who", "where", "why",
    "mom", "dad", "grandma", "grandpa", "boy", "girl", "dog", "cat", "bird", "fish",
    "home", "book", "water", "milk", "pizza", "apple", "car",
    "happy", "sad", "hot", "cold",
]

# Known minimal-pair confusions that require explicit placement/trajectory separation
HARD_PAIRS = [
    ("listen", "hear"),
    ("look", "see"),
    ("read", "look"),
    ("grandma", "mom"),
    ("grandpa", "dad"),
    ("open", "close"),
]

HAND_PARENTS = [0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]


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
# Minimal-Pair Placement & Orientation Feature Extraction
# ---------------------------------------------------------------------------
def _single_hand_features(hand, x):
    """
    399 biomechanical + facial-placement features per frame for one 21-pt 3D hand:
      - 63 raw 3D coordinates
      - 63 wrist-relative 3D coordinates
      - 63 palm-normalized 3D coordinates
      - 60 parent-child 3D bone vectors
      -  3 unit 3D palm normal vector (captures palm facing direction for listen vs. hear)
      - 63 masked 3D velocities
      - 63 masked 3D accelerations
      - 15 wrist-to-5-facial-anchor 3D vectors (nose, forehead, chin, R/L ear-cheeks)
      -  5 index-fingertip-to-5-facial-anchor distances
      -  1 wrist presence flag
    """
    B, T, _, _ = hand.shape
    valid = (hand.abs().sum(dim=-1) > 0).float()           # (B, T, 21)
    wrist_valid = valid[:, :, 0:1]                          # (B, T, 1)

    wrist = hand[:, :, 0:1, :]
    rel = (hand - wrist) * valid.unsqueeze(-1)

    palm_len = torch.norm(rel[:, :, 9, :], dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-4)
    norm_hand = (rel / palm_len) * valid.unsqueeze(-1)

    bones = (hand[:, :, 1:, :] - hand[:, :, HAND_PARENTS[1:], :]) * valid[:, :, 1:].unsqueeze(-1)

    # 3D palm normal orientation (index MCP lm 5 x pinky MCP lm 17)
    palm_cross = torch.cross(rel[:, :, 5, :], rel[:, :, 17, :], dim=-1)
    palm_n_v = (valid[:, :, 0] * valid[:, :, 5] * valid[:, :, 17]).unsqueeze(-1)
    palm_normal = (palm_cross / torch.norm(palm_cross, dim=-1, keepdim=True).clamp(min=1e-5)) * palm_n_v

    pair_v1 = valid[:, 1:] * valid[:, :-1]
    vel = torch.zeros_like(hand)
    vel[:, 1:] = (hand[:, 1:] - hand[:, :-1]) * pair_v1.unsqueeze(-1)

    pair_v2 = pair_v1[:, 1:] * pair_v1[:, :-1]
    acc = torch.zeros_like(hand)
    acc[:, 2:] = (vel[:, 2:] - vel[:, 1:-1]) * pair_v2.unsqueeze(-1)

    # 5 key ASL facial placement anchors: nose (52), forehead (54), chin (55), R-cheek (89), L-cheek (123)
    anchors = x[:, :, [52, 54, 55, 89, 123], :]             # (B, T, 5, 3)
    anc_v = (anchors.abs().sum(dim=-1) > 0).float()         # (B, T, 5)
    wrist_to_anc = ((hand[:, :, 0:1, :] - anchors) * (wrist_valid.unsqueeze(-1) * anc_v.unsqueeze(-1))).reshape(B, T, 15)

    tip_v = valid[:, :, 8:9]                                # index fingertip (lm 8)
    tip_to_anc_dist = torch.norm(hand[:, :, 8:9, :] - anchors, dim=-1) * (tip_v * anc_v)

    return torch.cat([
        hand.reshape(B, T, 63),
        rel.reshape(B, T, 63),
        norm_hand.reshape(B, T, 63),
        bones.reshape(B, T, 60),
        palm_normal,
        vel.reshape(B, T, 63),
        acc.reshape(B, T, 63),
        wrist_to_anc,
        tip_to_anc_dist,
        wrist_valid,
    ], dim=-1)  # (B, T, 399)


def features_3d_torch(x, log_len):
    B, T, _, _ = x.shape
    lh = x[:, :, 0:21, :]
    rh = x[:, :, 21:42, :]
    pf = x[:, :, 42:124, :]
    nose_tip = x[:, :, 52, :]

    lh_feat = _single_hand_features(lh, x)
    rh_feat = _single_hand_features(rh, x)

    pf_valid = (pf.abs().sum(dim=-1) > 0).float()
    face = x[:, :, 48:124, :]
    face_valid = (face.abs().sum(dim=-1) > 0).float()
    nose_valid = (nose_tip.abs().sum(dim=-1) > 0).float().unsqueeze(-1)

    face_rel = (face - nose_tip.unsqueeze(2)) * (face_valid * nose_valid).unsqueeze(-1)

    pair_pf = pf_valid[:, 1:] * pf_valid[:, :-1]
    pf_vel = torch.zeros_like(pf)
    pf_vel[:, 1:] = (pf[:, 1:] - pf[:, :-1]) * pair_pf.unsqueeze(-1)

    def safe_dist(idx_a, idx_b):
        pa, pb = x[:, :, idx_a, :], x[:, :, idx_b, :]
        va = (pa.abs().sum(dim=-1) > 0).float()
        vb = (pb.abs().sum(dim=-1) > 0).float()
        return torch.norm(pa - pb, dim=-1) * (va * vb)

    dists = torch.stack([
        safe_dist(0, 21),
        safe_dist(0, 52),
        safe_dist(21, 52),
        safe_dist(0, 55),
        safe_dist(21, 55),
        safe_dist(0, 54),
        safe_dist(21, 54),
        safe_dist(0, 123),
        safe_dist(21, 89),
        safe_dist(49, 50),
        safe_dist(48, 51),
        safe_dist(75, 79),
        safe_dist(109, 113),
    ], dim=-1)

    dur = log_len.view(B, 1, 1).expand(B, T, 1)

    pf_feat = torch.cat([
        pf.reshape(B, T, 246),
        face_rel.reshape(B, T, 228),
        pf_vel.reshape(B, T, 246),
        dists,
        dur,
    ], dim=-1)  # (B, T, 734)

    return lh_feat, rh_feat, pf_feat


# ---------------------------------------------------------------------------
# Hybrid Conformer + Bidirectional GRU Architecture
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


class MultiBranchHybridASLNet(nn.Module):
    """Fuses parallel 8-head Conformer blocks and a 2-layer Bidirectional GRU."""

    def __init__(self, n_classes, lh_dim=399, rh_dim=399, pf_dim=734,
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

        # Parallel Branch A: Conformer (local conv + global self-attention)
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

        # Parallel Branch B: 2-layer Bidirectional GRU (sequential state transitions)
        self.bigru = nn.GRU(
            input_size=dim,
            hidden_size=dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=drop,
        )
        self.gru_norm = nn.LayerNorm(dim)

        # Gated fusion of Conformer + BiGRU representations
        self.fusion_gate = nn.Linear(dim * 2, dim)
        self.fused_norm = nn.LayerNorm(dim)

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
        stem_out = self.merge(torch.cat([self.lh_stem(lh), self.rh_stem(rh), self.pf_stem(pf)], dim=-1))

        h_conf = stem_out + self.pos_emb
        for blk in self.blocks:
            h_conf = blk(h_conf)

        h_gru, _ = self.bigru(stem_out)
        h_gru = self.gru_norm(h_gru)

        gate = torch.sigmoid(self.fusion_gate(torch.cat([h_conf, h_gru], dim=-1)))
        h = self.fused_norm(gate * h_conf + (1.0 - gate) * h_gru)

        mean_p = h.mean(dim=1)
        max_p = h.max(dim=1).values
        weights = torch.softmax(self.attn_pool(h), dim=1)
        attn_p = (h * weights).sum(dim=1)

        return self.head(torch.cat([mean_p, max_p, attn_p], dim=-1))


# ---------------------------------------------------------------------------
# Hard-Pair Margin Loss & EMA Helper
# ---------------------------------------------------------------------------
def build_rival_map(labels):
    """Map class index -> list of hard-negative minimal-pair class indices."""
    rivals = {i: [] for i in range(len(labels))}
    for w1, w2 in HARD_PAIRS:
        if w1 in labels and w2 in labels:
            i1, i2 = labels.index(w1), labels.index(w2)
            rivals[i1].append(i2)
            rivals[i2].append(i1)
    return rivals


def hard_pair_margin_loss(logits, yb, rival_map, margin=0.75, weight=0.25):
    """Penalizes minimal-pair rival logits that get within `margin` of the true sign's logit."""
    penalty = logits.new_zeros(())
    count = 0
    for idx in range(len(yb)):
        y_true = int(yb[idx].item())
        r_list = rival_map.get(y_true, [])
        if r_list:
            true_logit = logits[idx, y_true]
            for r_cls in r_list:
                penalty = penalty + F.relu(logits[idx, r_cls] - true_logit + margin)
                count += 1
    if count == 0:
        return penalty
    return weight * (penalty / count)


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
# Feature Stats & Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_feature_stats(X_tr, L_tr, batch_size=256):
    n = len(X_tr)
    sums = [None, None, None]
    sq_sums = [None, None, None]
    count = 0

    for i in range(0, n, batch_size):
        xb = torch.from_numpy(X_tr[i:i + batch_size]).to(DEVICE)
        lb = torch.from_numpy(L_tr[i:i + batch_size]).to(DEVICE)
        feats = features_3d_torch(xb, lb)
        for k, f in enumerate(feats):
            f64 = f.double()
            s = f64.sum(dim=(0, 1))
            sq = (f64 * f64).sum(dim=(0, 1))
            sums[k] = s if sums[k] is None else sums[k] + s
            sq_sums[k] = sq if sq_sums[k] is None else sq_sums[k] + sq
        count += xb.shape[0] * T_FRAMES

    means, stds = [], []
    for s, sq in zip(sums, sq_sums):
        m = (s / count).float()
        var = (sq / count - m.double() ** 2).clamp(min=1e-6).sqrt().float()
        means.append(m)
        stds.append(var)
    return means, stds


@torch.no_grad()
def evaluate(model, X_eval, L_eval, means, stds, batch_size=128):
    model.eval()
    probs_list = []
    for i in range(0, len(X_eval), batch_size):
        xb = torch.from_numpy(X_eval[i:i + batch_size]).to(DEVICE)
        lb = torch.from_numpy(L_eval[i:i + batch_size]).to(DEVICE)
        lh, rh, pf = features_3d_torch(xb, lb)
        lh = (lh - means[0]) / stds[0]
        rh = (rh - means[1]) / stds[1]
        pf = (pf - means[2]) / stds[2]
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

    rival_map = build_rival_map(labels)

    print(f"Loading {mask.sum()} clips ({n_cls} classes) into RAM and repairing short gaps...")
    X_sub = np.array(X_mmap[mask], dtype=np.float32).reshape(-1, T_FRAMES, N_LM, 3)
    X_sub = repair_short_gaps_batch(X_sub, max_gap=3)

    tr_mask, va_mask, te_mask = split_signers(pid, seed=SEED)
    X_tr, L_tr, y_tr = X_sub[tr_mask], lengths[tr_mask], y[tr_mask]
    X_va, L_va, y_va = X_sub[va_mask], lengths[va_mask], y[va_mask]
    X_te, L_te, y_te = X_sub[te_mask], lengths[te_mask], y[te_mask]

    print(f"device: {DEVICE.type} | cpu_threads: {N_CORES}/{os.cpu_count()} | priority: HIGH | "
          f"classes: {n_cls} | train {len(y_tr)} | val {len(y_va)} | test {len(y_te)}")

    print("Computing training feature mean/std (with palm-normal & 5-anchor facial placement)...")
    means, stds = compute_feature_stats(X_tr, L_tr)
    lh_dim, rh_dim, pf_dim = len(means[0]), len(means[1]), len(means[2])

    model = MultiBranchHybridASLNet(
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
    print(f"Hybrid Conformer+BiGRU initialized: {n_params:,} params | stems ({lh_dim}, {rh_dim}, {pf_dim}) -> dim 320")

    # Upweight minimal-pair classes by 1.35x on top of smoothed inverse-frequency weights
    cls_counts = np.bincount(y_tr, minlength=n_cls).astype(np.float32)
    cls_weights = (cls_counts.max() / np.maximum(cls_counts, 1.0)) ** 0.5
    for idx, r_list in rival_map.items():
        if r_list:
            cls_weights[idx] *= 1.35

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

    print("Starting Hybrid Conformer+BiGRU training with Hard-Pair Margin Loss...")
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

            lh, rh, pf = features_3d_torch(aug_x, aug_l)
            lh = (lh - means[0]) / stds[0]
            rh = (rh - means[1]) / stds[1]
            pf = (pf - means[2]) / stds[2]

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
                loss = loss_fn(logits, yb) + hard_pair_margin_loss(logits, yb, rival_map)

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

    print(f"\nTEST Hybrid Conformer+BiGRU ({n_cls} classes)  top-1 acc {t1:.3f}   top-3 acc {t3:.3f}   "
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