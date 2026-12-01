"""
preprocess.py  -  parallel preprocessing for all 250 signs in Kaggle asl-signs.

Run from src/:
    python preprocess.py

Outputs (in ./processed):
    X.npy              (N, 32, 96)  float32  landmark sequences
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
KEEP = (list(range(468, 489))                         # left hand  (21)
        + list(range(522, 543))                       # right hand (21)
        + [POSE_START + i for i in range(11, 17)])    # shoulders, elbows, wrists (6)
L_SH, R_SH = POSE_START + 11, POSE_START + 12         # shoulder landmarks
N_LM = 543


def load_xy(path):
    """Read one parquet file -> (frames, 543, 2) array of x, y (NaN = not detected)."""
    df = pd.read_parquet(path, columns=["x", "y"])
    n = len(df) // N_LM
    if n == 0:
        return None
    return df[["x", "y"]].to_numpy(dtype=np.float32)[: n * N_LM].reshape(n, N_LM, 2)


def preprocess(xy):
    """Select landmarks, normalise, resample to T frames -> (T, 96)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shoulders = xy[:, [L_SH, R_SH], :]
        center = np.nanmean(shoulders, axis=(0, 1))
        width = np.nanmean(np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1))
    if np.isnan(center).any():
        center = np.array([0.5, 0.5], dtype=np.float32)
    if not np.isfinite(width) or width < 1e-3:
        width = 0.3

    pts = (xy[:, KEEP, :] - center) / width
    idx = np.linspace(0, len(pts) - 1, T).round().astype(int)
    pts = pts[idx]
    pts = np.nan_to_num(pts, nan=0.0)
    return pts.reshape(T, -1).astype(np.float32)


def _process_row(args):
    path, label_idx, pid_val = args
    f = os.path.join(DATA_DIR, path)
    if not os.path.exists(f):
        return ("missing", None)
    try:
        xy = load_xy(f)
        if xy is None:
            return ("bad", None)
        return ("ok", (preprocess(xy), label_idx, pid_val))
    except Exception:
        return ("bad", None)


def main():
    t0 = time.time()
    train = pd.read_csv("train.csv")
    classes = sorted(train["sign"].unique().tolist())
    class_id = {c: i for i, c in enumerate(classes)}

    tasks = [(r.path, class_id[r.sign], r.participant_id) for r in train.itertuples(index=False)]
    print(f"Processing {len(tasks)} sequences across {len(classes)} classes...")

    X, y, pid = [], [], []
    missing = bad = 0
    with ProcessPoolExecutor() as ex:
        for k, (status, payload) in enumerate(ex.map(_process_row, tasks, chunksize=128), 1):
            if status == "ok":
                x_item, y_item, p_item = payload
                X.append(x_item)
                y.append(y_item)
                pid.append(p_item)
            elif status == "missing":
                missing += 1
            else:
                bad += 1
            if k % 10000 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)} ({(time.time() - t0)/60:.1f}m)")

    X = np.stack(X)
    y = np.array(y, dtype=np.int64)
    pid = np.array(pid, dtype=np.int64)

    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "X.npy"), X)
    np.save(os.path.join(OUT_DIR, "y.npy"), y)
    np.save(os.path.join(OUT_DIR, "participants.npy"), pid)
    with open(os.path.join(OUT_DIR, "labels.json"), "w") as fh:
        json.dump(classes, fh)

    counts = np.bincount(y)
    print(f"\nsaved X {X.shape}, y {y.shape} in {(time.time() - t0)/60:.1f} min")
    print(f"skipped: {missing} missing, {bad} unreadable")
    print(f"classes: {len(classes)} (min {counts.min()}, median {int(np.median(counts))}, max {counts.max()} clips/class)")
    print(f"signers: {len(np.unique(pid))}")


if __name__ == "__main__":
    main()