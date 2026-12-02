# Trains the same 1D-CNN as train_cnn.py, but on a configurable landmark set
# (depth z, more pose points, face points) from preprocess_more.py.
# train_cnn.py is unchanged and still trains the original 48-landmark model.
#
# Run after `python preprocess_more.py`, from the src/ folder:
#     python train_cnn_more.py --variant face_pose_xyz --seed 0
#     python train_cnn_more.py --list            # show variants
# Everything except the landmark set (model, augmentation, schedule, TTA, signer split)
# is identical to train_cnn.py; variant "base" reproduces train_cnn.py's input exactly.

import os, json, argparse
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, recall_score

from train_cnn import split_signers, build_model, EPOCHS, BATCH, LR

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "processed_more")

# ------------------------------------------------------------------ superset layout
# (see preprocess_more.py)  index in X -> landmark
LH = list(range(0, 21))
RH = list(range(21, 42))
POSE = lambda *ids: [42 + i for i in ids]                  # MediaPipe pose ids 0-24
FACE_MID = list(range(67, 75))                             # face 0,13,14,17,1,2,10,152
FACE_R = list(range(75, 109))
FACE_L = list(range(109, 143))

POSE_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
              (17, 18), (19, 20), (21, 22), (23, 24)]


def partner(i):
    """Superset index of the left/right mirror partner of superset landmark i."""
    if i < 21:
        return i + 21
    if i < 42:
        return i - 21
    if i < 67:
        p = i - 42
        for a, b in POSE_PAIRS:
            if p == a:
                return 42 + b
            if p == b:
                return 42 + a
        return i                                           # nose
    if i < 75:
        return i                                           # face midline
    if i < 109:
        return i + 34
    return i - 34


ARMS = POSE(11, 12, 13, 14, 15, 16)
HEAD = POSE(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
POSE_HANDS = POSE(17, 18, 19, 20, 21, 22)
HIPS = POSE(23, 24)

# name -> (landmarks, coords, extra feature flags)
VARIANTS = {
    # A: same 48 landmarks as train_cnn.py, plus depth           -> isolates the effect of z
    "base_xyz":      (LH + RH + ARMS, 3, ()),
    # B: z + all 25 upper-body pose points + 76 face points (lips, eyes, brows, nose, cheeks)
    "face_pose_xyz": (LH + RH + ARMS + HEAD + POSE_HANDS + HIPS + FACE_MID + FACE_R + FACE_L, 3, ()),
    # reference: exactly train_cnn.py's input (48 landmarks, x/y), used for the multi-seed baseline
    "base":          (LH + RH + ARMS, 2, ()),
}


def make_layout(name):
    lms, C, flags = VARIANTS[name]
    assert lms[:42] == LH + RH, "hands must come first"
    pos = {s: j for j, s in enumerate(lms)}
    perm = np.array([pos[partner(s)] for s in lms])         # KeyError -> partner missing
    return dict(lms=lms, C=C, flags=flags, perm=perm)


# ------------------------------------------------------------------ generalised helpers
def mirror(x4, lay):
    """Flip left<->right for (..., L, C): negate x and swap every left/right partner."""
    out = x4[..., lay["perm"], :].copy()
    out[..., 0] *= -1
    return out


def augment_one(x4, rng, lay):
    """Same augmentation (and same random-number order) as train_cnn.augment_one.
    Rotation and shift act on x, y; scale and noise on every coordinate."""
    T, L, C = x4.shape
    if rng.random() < 0.5:
        x4 = mirror(x4, lay)
    n = int(rng.integers(int(0.7 * T), T + 1))
    start = int(rng.integers(0, T - n + 1))
    x4 = x4[np.linspace(start, start + n - 1, T).round().astype(int)]

    mask = (np.abs(x4).sum(-1, keepdims=True) > 0).astype(np.float32)
    ang = np.deg2rad(rng.uniform(-10, 10))
    R = np.eye(C, dtype=np.float32)
    R[:2, :2] = [[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]
    x4 = (x4 @ R.T) * rng.uniform(0.85, 1.15)
    shift = np.zeros((1, 1, C), dtype=np.float32)
    shift[..., :2] = rng.uniform(-0.1, 0.1, size=(1, 1, 2))
    x4 = x4 + shift
    x4 = x4 + rng.normal(0, 0.01, size=x4.shape).astype(np.float32)
    return (x4 * mask).astype(np.float32)


def features(x4, lay):
    """(N, T, L, C) -> positions, hand shape (rel. to wrist), velocity, hand presence."""
    N, T, L, C = x4.shape
    pos = x4.reshape(N, T, L * C)
    present = (np.abs(x4[:, :, [0, 21], :]).sum(-1) > 0)
    lh, rh = x4[:, :, 0:21, :], x4[:, :, 21:42, :]
    rel_l = (lh - lh[:, :, :1, :]) * present[:, :, 0, None, None]
    rel_r = (rh - rh[:, :, :1, :]) * present[:, :, 1, None, None]
    rel = np.concatenate([rel_l, rel_r], axis=2).reshape(N, T, 42 * C)
    vel = np.zeros_like(pos)
    vel[:, 1:] = pos[:, 1:] - pos[:, :-1]
    return np.concatenate([pos, rel, vel, present.astype(np.float32)], axis=2).astype(np.float32)


def run(variant, seed, epochs=EPOCHS, report_path=None, save_model=False):
    import torch
    import torch.nn as nn

    lay = make_layout(variant)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    Xall = np.load(os.path.join(DATA, "X.npy"), mmap_mode="r")
    X = np.ascontiguousarray(Xall[:, :, lay["lms"], :lay["C"]])
    y = np.load(os.path.join(DATA, "y.npy"))
    pid = np.load(os.path.join(DATA, "participants.npy"))
    labels = json.load(open(os.path.join(DATA, "labels.json")))
    n_cls = len(labels)

    tr, va, te = split_signers(pid, seed)
    print(f"variant {variant}: {len(lay['lms'])} landmarks x {lay['C']} coords | seed {seed} | device {dev}")
    print(f"train {tr.sum()} | val {va.sum()} | test {te.sum()} examples "
          f"(signers {len(np.unique(pid[tr]))}/{len(np.unique(pid[va]))}/{len(np.unique(pid[te]))})")

    Ftr_clean = features(X[tr], lay)
    mu = Ftr_clean.mean((0, 1), keepdims=True)
    sd = Ftr_clean.std((0, 1), keepdims=True) + 1e-6
    n_feat = Ftr_clean.shape[2]
    del Ftr_clean
    norm = lambda F: torch.tensor((F - mu) / sd, dtype=torch.float32)
    Fva = norm(features(X[va], lay))
    print("feature dim:", n_feat)

    counts = np.bincount(y[tr], minlength=n_cls).astype(np.float32)
    w = (counts.max() / np.maximum(counts, 1)) ** 0.5
    model = build_model(n_feat, n_cls).to(dev)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, device=dev), label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=epochs * int(np.ceil(tr.sum() / BATCH)))

    def predict(F):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(F), 256):
                out.append(torch.softmax(model(F[i:i + 256].to(dev)), 1).cpu())
        return torch.cat(out).numpy()

    def tta(Xs):
        prob = 0
        for a, b in [(0, 31), (2, 29), (0, 28), (3, 31)]:
            Xc = Xs[:, np.linspace(a, b, 32).round().astype(int)]
            prob = prob + 0.5 * (predict(norm(features(Xc, lay))) + predict(norm(features(mirror(Xc, lay), lay))))
        return prob / 4

    Xtr, ytr = X[tr], y[tr]
    best_f1, best_state = -1, None
    for ep in range(1, epochs + 1):
        model.train()
        Faug = norm(features(np.stack([augment_one(x, rng, lay) for x in Xtr]), lay))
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
        if ep % 10 == 0 or ep == 1:
            print(f"epoch {ep:3d}  loss {loss.item():.3f}  val acc {accuracy_score(y[va], p):.3f}  "
                  f"val macro-F1 {f1:.3f}", flush=True)

    model.load_state_dict(best_state)
    pva = tta(X[va]).argmax(1)
    pred = tta(X[te]).argmax(1)
    yte = y[te]
    present = sorted(set(yte) | set(pred))
    names = [labels[i] for i in present]
    acc, mf1 = accuracy_score(yte, pred), f1_score(yte, pred, average="macro")
    header = (f"TEST  accuracy {acc:.3f}   macro-F1 {mf1:.3f}   (best val macro-F1 {best_f1:.3f})\n"
              f"variant {variant}: {len(lay['lms'])} landmarks x {lay['C']} coords, "
              f"{n_feat} features, seed {seed}\n")
    report = classification_report(yte, pred, labels=present, target_names=names, zero_division=0)
    print("\n" + header)
    print(report)

    rec = recall_score(yte, pred, labels=list(range(n_cls)), average=None, zero_division=0)
    res = dict(variant=variant, seed=seed, n_landmarks=len(lay["lms"]), coords=lay["C"], n_feat=n_feat,
               test_acc=acc, test_f1=mf1, best_val_f1_noTTA=best_f1,
               val_acc_tta=accuracy_score(y[va], pva), val_f1_tta=f1_score(y[va], pva, average="macro"),
               recall={labels[i]: float(rec[i]) for i in range(n_cls)})
    os.makedirs(os.path.join(DATA, "results"), exist_ok=True)
    with open(os.path.join(DATA, "results", f"{variant}_s{seed}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    if report_path:
        with open(report_path, "w") as fh:
            fh.write(header + "\n" + report)
        cm = confusion_matrix(yte, pred, labels=present)
        np.savetxt("cnn_more_confusion_matrix.csv", cm, fmt="%d", delimiter=",", header=",".join(names), comments="")
    if save_model:
        torch.save({"state": best_state, "mu": mu, "sd": sd, "labels": labels, "variant": variant,
                    "landmarks": lay["lms"], "coords": lay["C"]}, "cnn_more_model.pt")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="face_pose_xyz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--report", default=None, help="write the classification report here")
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, (l, c, f) in VARIANTS.items():
            print(f"{k:16s} {len(l):4d} landmarks x {c}  {' '.join(f)}")
        return
    run(a.variant, a.seed, a.epochs, a.report, a.save_model)


if __name__ == "__main__":
    main()
