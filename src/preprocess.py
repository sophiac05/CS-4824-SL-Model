"""
preprocess.py  -  parallel 3D preprocessing (124 landmarks: hands, arms, lips, face)
                  for all 250 signs in Kaggle asl-signs.

Run from src/:
    python preprocess.py

Outputs (in ./processed):
    X.npy              (N, 32, 372) float32  3D landmark sequences (124 x [x, y, z])
    lengths.npy        (N,)         float32  log1p(original_frame_count)
    y.npy              (N,)         int64    class ids (0..249)
    participants.npy   (N,)         int64    signer id
    labels.json        list of 250 class names, index = class id
"""
import os
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

T = 32                      # frames per sequence after resampling
DATA_DIR = "data"
OUT_DIR = "processed"

# Row layout of every Kaggle frame (543 landmarks, fixed order):
#   face 0-467 | left_hand 468-488 | pose 489-521 | right_hand 522-542
POSE_START = 489
L_SH, R_SH = POSE_START + 11, POSE_START + 12
N_LM = 543

# Face landmarks organized for exact left-right mirroring in train_conformer.py:
#   - 8 midline points (indices 48..55 in KEEP)
#   - 34 right-side lip/eye/brow/cheek points (indices 56..89 in KEEP)
#   - 34 matching left-side points (indices 90..123 in KEEP)
FACE_MIDLINE = [0, 13, 14, 17, 1, 2, 10, 152]
FACE_RIGHT = [
    61, 185, 40, 39, 37, 146, 91, 181, 84,          # outer right lips
    78, 191, 80, 81, 82, 95, 88, 178, 87,           # inner right lips
    33, 7, 163, 144, 145, 153, 154, 155, 133,       # right eye
    70, 63, 105, 66, 107, 98, 234,                  # right brow, nostril, cheek
]
FACE_LEFT = [
    291, 409, 270, 269, 267, 375, 321, 405, 314,    # outer left lips
    308, 415, 310, 311, 312, 324, 318, 402, 317,    # inner left lips
    263, 249, 390, 373, 374, 380, 381, 382, 362,    # left eye
    300, 293, 334, 296, 336, 327, 454,              # left brow, nostril, cheek
]

KEEP = (
    list(range(468, 489))                           # 0..20:   left hand (21)
    + list(range(522, 543))                         # 21..41:  right hand (21)
    + [POSE_START + i for i in range(11, 17)]       # 42..47:  shoulders, elbows, wrists (6)
    + FACE_MIDLINE                                  # 48..55:  face midline (8)
    + FACE_RIGHT                                    # 56..89:  face right (34)
    + FACE_LEFT                                     # 90..123: face left (34)
)


def load_xyz(path):
    """Read one parquet file -> (frames, 543, 3) array of x, y, z (NaN = not detected)."""
    df = pd.read_parquet(path, columns=["x", "y", "z"])
    n = len(df) // N_LM
    if n == 0:
        return None
    return df[["x", "y", "z"]].to_numpy(dtype=np.float32)[: n * N_LM].reshape(n, N_LM, 3)


def preprocess(xyz):
    """Select 124 3D landmarks, normalise to shoulders, resample to T frames -> (T, 372)."""
    orig_len = len(xyz)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shoulders = xyz[:, [L_SH, R_SH], :]
        center = np.nanmean(shoulders, axis=(0, 1))
        width = np.nanmean(np.linalg.norm(shoulders[:, 0, :2] - shoulders[:, 1, :2], axis=1))
    if np.isnan(center).any():
        center = np.array([0.5, 0.5, 0.0], dtype=np.float32)
    if not np.isfinite(width) or width < 1e-3:
        width = 0.3

    pts = (xyz[:, KEEP, :] - center) / width
    idx = np.linspace(0, orig_len - 1, T).round().astype(int)
    pts = pts[idx]
    pts = np.nan_to_num(pts, nan=0.0)
    return pts.reshape(T, -1).astype(np.float32), np.float32(np.log1p(orig_len))


def _process_row(args):
    path, label_idx, pid_val = args
    f = os.path.join(DATA_DIR, path)
    if not os.path.exists(f):
        return ("missing", None)
    try:
        xyz = load_xyz(f)
        if xyz is None:
            return ("bad", None)
        seq, log_len = preprocess(xyz)
        return ("ok", (seq, log_len, label_idx, pid_val))
    except Exception:
        return ("bad", None)


def main():
    t0 = time.time()
    train = pd.read_csv("train.csv")
    classes = sorted(train["sign"].unique().tolist())
    class_id = {c: i for i, c in enumerate(classes)}

    tasks = [(r.path, class_id[r.sign], r.participant_id) for r in train.itertuples(index=False)]
    print(f"Processing {len(tasks)} sequences (124 landmarks x 3D) across {len(classes)} classes...")

    X, lengths, y, pid = [], [], [], []
    missing = bad = 0
    with ProcessPoolExecutor() as ex:
        for k, (status, payload) in enumerate(ex.map(_process_row, tasks, chunksize=128), 1):
            if status == "ok":
                x_item, len_item, y_item, p_item = payload
                X.append(x_item)
                lengths.append(len_item)
                y.append(y_item)
                pid.append(p_item)
            elif status == "missing":
                missing += 1
            else:
                bad += 1
            if k % 10000 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)} ({(time.time() - t0)/60:.1f}m)")

    X = np.stack(X)
    lengths = np.array(lengths, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    pid = np.array(pid, dtype=np.int64)

    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "X.npy"), X)
    np.save(os.path.join(OUT_DIR, "lengths.npy"), lengths)
    np.save(os.path.join(OUT_DIR, "y.npy"), y)
    np.save(os.path.join(OUT_DIR, "participants.npy"), pid)
    with open(os.path.join(OUT_DIR, "labels.json"), "w") as fh:
        json.dump(classes, fh)

    print(f"\nsaved X {X.shape}, lengths {lengths.shape}, y {y.shape} in {(time.time() - t0)/60:.1f} min")
    print(f"skipped: {missing} missing, {bad} unreadable | signers: {len(np.unique(pid))}")


if __name__ == "__main__":
    main()