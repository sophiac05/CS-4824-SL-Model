"""
inspect_data.py  -  animate a raw Kaggle ASL parquet file as a 2D skeleton.

Run from src/:
    python inspect_data.py           (random clip)
    python inspect_data.py pizza     (random clip of "pizza")
    python inspect_data.py hello 2   (3rd clip of "hello")
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

N_LM = 543
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # index
    (0, 9), (9, 10), (10, 11), (11, 12),    # middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (5, 9), (9, 13), (13, 17),              # palm
]
POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]  # shoulders -> elbows -> wrists


def main():
    tr = pd.read_csv("train.csv")
    if len(sys.argv) > 1:
        word = sys.argv[1]
        sub = tr[tr["sign"] == word]
        if sub.empty:
            raise SystemExit(f"Sign '{word}' not found in train.csv")
        idx = int(sys.argv[2]) if len(sys.argv) > 2 else np.random.randint(len(sub))
        row = sub.iloc[idx % len(sub)]
    else:
        row = tr.sample(1).iloc[0]

    df = pd.read_parquet("data/" + row["path"], columns=["x", "y"])
    n_frames = len(df) // N_LM
    xy = df[["x", "y"]].to_numpy(dtype=np.float32)[: n_frames * N_LM].reshape(n_frames, N_LM, 2)

    fig, ax = plt.subplots(figsize=(5, 6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.invert_yaxis()  # MediaPipe y=0 is at the top of the frame
    ax.set_aspect("equal")
    ax.set_title(f"Sign: '{row['sign']}' | Signer: {row['participant_id']} | Frames: {n_frames}")

    face_sc = ax.scatter([], [], s=4, c="gray", alpha=0.5, label="Face")
    lh_lines = [ax.plot([], [], c="tab:blue", lw=2)[0] for _ in HAND_EDGES]
    rh_lines = [ax.plot([], [], c="tab:orange", lw=2)[0] for _ in HAND_EDGES]
    pose_lines = [ax.plot([], [], c="tab:green", lw=2.5)[0] for _ in POSE_EDGES]
    frame_txt = ax.text(0.03, 0.96, "", transform=ax.transAxes)
    ax.legend(loc="upper right")

    def update(t):
        pts = xy[t]
        face_sc.set_offsets(pts[0:468])

        lh = pts[468:489]
        for line, (a, b) in zip(lh_lines, HAND_EDGES):
            line.set_data([lh[a, 0], lh[b, 0]], [lh[a, 1], lh[b, 1]])

        rh = pts[522:543]
        for line, (a, b) in zip(rh_lines, HAND_EDGES):
            line.set_data([rh[a, 0], rh[b, 0]], [rh[a, 1], rh[b, 1]])

        pose = pts[489:522]
        for line, (a, b) in zip(pose_lines, POSE_EDGES):
            line.set_data([pose[a, 0], pose[b, 0]], [pose[a, 1], pose[b, 1]])

        frame_txt.set_text(f"frame {t + 1}/{n_frames}")
        return [face_sc, frame_txt, *lh_lines, *rh_lines, *pose_lines]

    anim = FuncAnimation(fig, update, frames=n_frames, interval=50, blit=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
