"""
eval_feature_importance.py  -  Zero-Retraining Feature Group Ablation on Test Set

Loads conformer_50_model.pt and measures the Top-1 accuracy and Macro-F1 drop
on unseen test signers when each anatomical feature group is ablated (zeroed after
standardization), giving quantitative feature-importance numbers for presentation slides.

Run from src/:
    python -u eval_feature_importance.py
"""
import json
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
import train_conformer as tc

CKPT_PATH = "conformer_50_model.pt"


@torch.no_grad()
def eval_with_ablation(model, X_te, L_te, means, stds, ablate_fn=None, batch_size=128):
    model.eval()
    preds_all = []
    for i in range(0, len(X_te), batch_size):
        xb = torch.from_numpy(X_te[i:i + batch_size]).to(tc.DEVICE)
        lb = torch.from_numpy(L_te[i:i + batch_size]).to(tc.DEVICE)
        lh, rh, pf = tc.features_3d_torch(xb, lb)
        lh = (lh - means[0]) / stds[0]
        rh = (rh - means[1]) / stds[1]
        pf = (pf - means[2]) / stds[2]

        if ablate_fn is not None:
            lh, rh, pf = ablate_fn(lh, rh, pf)

        logits = model(lh, rh, pf)
        preds_all.append(logits.argmax(dim=-1).cpu().numpy())
    return np.concatenate(preds_all, axis=0)


def main():
    ckpt = torch.load(CKPT_PATH, map_location=tc.DEVICE, weights_only=False)
    labels = ckpt["labels"]
    cfg = ckpt["config"]
    means = [m.to(tc.DEVICE) for m in ckpt["means"]]
    stds = [s.to(tc.DEVICE) for s in ckpt["stds"]]

    all_labels = json.load(open("processed/labels.json"))
    y_all = np.load("processed/y.npy")
    pid_all = np.load("processed/participants.npy")
    lengths_all = np.load("processed/lengths.npy").astype(np.float32)
    X_mmap = np.load("processed/X.npy", mmap_mode="r")

    keep_ids = [all_labels.index(w) for w in labels]
    id_map = {old_id: new_id for new_id, old_id in enumerate(keep_ids)}
    mask = np.isin(y_all, keep_ids)

    y = np.array([id_map[int(v)] for v in y_all[mask]], dtype=np.int64)
    pid = pid_all[mask]
    lengths = lengths_all[mask]

    X_sub = np.array(X_mmap[mask], dtype=np.float32).reshape(-1, tc.T_FRAMES, tc.N_LM, 3)
    X_sub = tc.repair_short_gaps_batch(X_sub, max_gap=3)
    _, _, te_mask = tc.split_signers(pid, seed=tc.SEED)
    X_te, L_te, y_te = X_sub[te_mask], lengths[te_mask], y[te_mask]

    model = tc.MultiBranchASLConformer(
        n_classes=cfg["n_classes"],
        lh_dim=cfg["lh_dim"],
        rh_dim=cfg["rh_dim"],
        pf_dim=cfg["pf_dim"],
        dim=cfg["dim"],
        num_blocks=cfg["num_blocks"],
        num_heads=cfg["num_heads"],
        ffn_dim=cfg["ffn_dim"],
        conv_kernel=cfg["conv_kernel"],
    ).to(tc.DEVICE)
    model.load_state_dict({k: v.to(tc.DEVICE) for k, v in ckpt["model_state"].items()})

    base_preds = eval_with_ablation(model, X_te, L_te, means, stds)
    base_acc = accuracy_score(y_te, base_preds)
    base_f1 = f1_score(y_te, base_preds, average="macro")

    # Feature slice definitions matching train_conformer.py:
    # Hand (379): 0:63 raw | 63:126 wrist-rel | 126:189 palm-norm | 189:249 bones | 249:312 vel | 312:375 acc | 375:378 to_nose | 378 flag
    # PF   (734): 0:246 raw | 246:474 face_rel | 474:720 pf_vel | 720:733 13 dists/apertures | 733 dur
    groups = [
        ("Full Model (All 1,492 features)", None),
        ("Ablate Right Hand Branch (379 dims)", lambda lh, rh, pf: (lh, torch.zeros_like(rh), pf)),
        ("Ablate Left Hand Branch (379 dims)", lambda lh, rh, pf: (torch.zeros_like(lh), rh, pf)),
        ("Ablate Pose + Face Branch (734 dims)", lambda lh, rh, pf: (lh, rh, torch.zeros_like(pf))),
        ("Ablate Unnormalized Raw Coords (372 dims)", lambda lh, rh, pf: (
            lh.index_fill(-1, torch.arange(0, 63, device=lh.device), 0.0),
            rh.index_fill(-1, torch.arange(0, 63, device=rh.device), 0.0),
            pf.index_fill(-1, torch.arange(0, 246, device=pf.device), 0.0),
        )),
        ("Ablate Palm-Norm + Bones (246 dims)", lambda lh, rh, pf: (
            lh.index_fill(-1, torch.arange(126, 249, device=lh.device), 0.0),
            rh.index_fill(-1, torch.arange(126, 249, device=rh.device), 0.0),
            pf,
        )),
        ("Ablate Velocity & Acceleration (498 dims)", lambda lh, rh, pf: (
            lh.index_fill(-1, torch.arange(249, 375, device=lh.device), 0.0),
            rh.index_fill(-1, torch.arange(249, 375, device=rh.device), 0.0),
            pf.index_fill(-1, torch.arange(474, 720, device=pf.device), 0.0),
        )),
        ("Ablate Wrist-Face Anchors & Apertures (19 dims)", lambda lh, rh, pf: (
            lh.index_fill(-1, torch.arange(375, 378, device=lh.device), 0.0),
            rh.index_fill(-1, torch.arange(375, 378, device=rh.device), 0.0),
            pf.index_fill(-1, torch.arange(720, 733, device=pf.device), 0.0),
        )),
    ]

    print("\n" + "=" * 86)
    print(f"FEATURE GROUP ABLATION IMPORTANCE (UNSEEN TEST SET, N = {len(y_te)})")
    print("=" * 86)
    for name, fn in groups:
        preds = eval_with_ablation(model, X_te, L_te, means, stds, ablate_fn=fn)
        acc = accuracy_score(y_te, preds)
        f1 = f1_score(y_te, preds, average="macro")
        print(f"  {name:49s} | Top-1: {acc:.3f} ({acc - base_acc:+.3f}) | Macro-F1: {f1:.3f} ({f1 - base_f1:+.3f})")
    print("=" * 86)


if __name__ == "__main__":
    main()