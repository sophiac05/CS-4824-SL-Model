"""
preprocess_more.py  -  like preprocess.py, but keeps a larger 3D landmark superset so
                       train_cnn_more.py can try different landmark sets without re-reading
                       the parquet files. preprocess.py and processed/ are left untouched.

Run from src/ (same folder as train.csv, subset.csv and data/):
    python preprocess_more.py

Outputs (in ./processed_more):
    X.npy              (N, 32, 143, 3) float32  x, y, z of the superset below
    y.npy, participants.npy, labels.json   identical to preprocess.py's outputs
    landmarks.json     Kaggle row index of each of the 143 kept landmarks

Superset layout (index in X -> what it is):
    0..20     left hand (21)                 Kaggle 468-488
    21..41    right hand (21)                Kaggle 522-542
    42..66    pose 0-24 (nose, eyes, ears, mouth, shoulders, elbows, wrists,
              hand points, hips)             Kaggle 489-513
    67..74    face midline (8)
    75..108   face, subject's right side (34): lips, eye, brow, nostril, cheek
    109..142  face, subject's left side (34): exact mirror partners of 75..108
(face choice is the same 76 points as origin/model/conformer-3d.)

Normalisation matches preprocess.py: x, y centred on the mid-shoulder point and divided by
shoulder width (x, y values are bit-identical to preprocess.py). z (depth) is treated the same
way: centred on the mid-shoulder z and divided by the same shoulder width. Undetected points
become 0.
"""
import os, json, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

# keep identical to preprocess.py
SIGNS = ["hello", "thankyou", "please", "yes", "no",
         "drink", "look", "wait", "cat", "pizza"]
T = 32
DATA_DIR = "data"
OUT_DIR = "processed_more"

POSE_START = 489
L_SH, R_SH = POSE_START + 11, POSE_START + 12
N_LM = 543

FACE_MIDLINE = [0, 13, 14, 17, 1, 2, 10, 152]
FACE_RIGHT = [
    61, 185, 40, 39, 37, 146, 91, 181, 84,          # outer lips
    78, 191, 80, 81, 82, 95, 88, 178, 87,           # inner lips
    33, 7, 163, 144, 145, 153, 154, 155, 133,       # eye
    70, 63, 105, 66, 107, 98, 234,                  # brow, nostril, cheek
]
FACE_LEFT = [
    291, 409, 270, 269, 267, 375, 321, 405, 314,
    308, 415, 310, 311, 312, 324, 318, 402, 317,
    263, 249, 390, 373, 374, 380, 381, 382, 362,
    300, 293, 334, 296, 336, 327, 454,
]
KEEP = (list(range(468, 489)) + list(range(522, 543))
        + [POSE_START + i for i in range(25)]
        + FACE_MIDLINE + FACE_RIGHT + FACE_LEFT)
assert len(KEEP) == 143


def load_xyz(path):
    df = pd.read_parquet(path, columns=["x", "y", "z"])
    n = len(df) // N_LM
    if n == 0:
        return None
    return df[["x", "y", "z"]].to_numpy(dtype=np.float32)[: n * N_LM].reshape(n, N_LM, 3)


def preprocess(xyz):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xy = xyz[..., :2]
        shoulders = xy[:, [L_SH, R_SH], :]
        center = np.nanmean(shoulders, axis=(0, 1))
        width = np.nanmean(np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1))
        zc = np.nanmean(xyz[:, [L_SH, R_SH], 2])           # mid-shoulder depth
    if not np.isfinite(zc):
        zc = 0.0
    if np.isnan(center).any():
        center = np.array([0.5, 0.5], dtype=np.float32)
    if not np.isfinite(width) or width < 1e-3:
        width = 0.3
    pts = xyz[:, KEEP, :].copy()
    pts[..., :2] = (pts[..., :2] - center) / width     # same arithmetic as preprocess.py
    pts[..., 2] = (pts[..., 2] - zc) / width
    idx = np.linspace(0, len(pts) - 1, T).round().astype(int)
    pts = np.nan_to_num(pts[idx], nan=0.0)
    return pts.astype(np.float32)


def _one(path):
    f = os.path.join(DATA_DIR, path)
    if not os.path.exists(f):
        return "missing", None
    try:
        xyz = load_xyz(f)
        if xyz is None:
            return "bad", None
        return "ok", preprocess(xyz)
    except Exception as e:
        return "bad", f"{path} {type(e).__name__}"


def main():
    train = pd.read_csv("train.csv")
    sub = pd.read_csv("subset.csv")[["path"]].drop_duplicates().merge(train, on="path")
    classes = SIGNS + ["other"]
    class_id = {c: i for i, c in enumerate(classes)}

    X, y, pid = [], [], []
    missing = bad = 0
    rows = list(sub.itertuples(index=False))
    with ProcessPoolExecutor() as ex:
        for k, (row, (status, out)) in enumerate(zip(rows, ex.map(_one, [r.path for r in rows], chunksize=32))):
            if status == "missing":
                missing += 1
                continue
            if status == "bad":
                bad += 1
                if out:
                    print("skipping", out)
                continue
            X.append(out)
            y.append(class_id[row.sign if row.sign in class_id else "other"])
            pid.append(row.participant_id)
            if k % 500 == 0:
                print(k, "/", len(rows))

    X = np.stack(X)
    y = np.array(y, dtype=np.int64)
    pid = np.array(pid, dtype=np.int64)
    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "X.npy"), X)
    np.save(os.path.join(OUT_DIR, "y.npy"), y)
    np.save(os.path.join(OUT_DIR, "participants.npy"), pid)
    with open(os.path.join(OUT_DIR, "labels.json"), "w") as fh:
        json.dump(classes, fh)
    with open(os.path.join(OUT_DIR, "landmarks.json"), "w") as fh:
        json.dump(KEEP, fh)
    print(f"\nsaved X {X.shape}, y {y.shape}")
    print(f"skipped: {missing} not downloaded, {bad} unreadable")
    for i, c in enumerate(classes):
        print(f"  {c:12s} {int((y == i).sum())}")
    print("signers:", len(np.unique(pid)))


if __name__ == "__main__":
    main()
