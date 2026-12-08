# 1D-CNN: more landmarks / depth experiments (branch model/1d-cnn)

**Result: no variant beat the baseline.** Adding depth (z), more pose points and 76 face points did
not improve test accuracy or macro-F1 on signer-held-out splits. The baseline `train_cnn.py`
(48 landmarks, x/y) remains the best 1D-CNN.

## Setup

- Data: 5029 recordings, 10 words + `other`, 21 signers (same files as `src/processed/`).
- Model, augmentation, schedule (120 epochs, OneCycle), class weights, temporal + mirror TTA and
  signer split are **identical** to `src/train_cnn.py`; only the input landmarks change.
  Variant `base` in `train_cnn_more.py` gives bit-identical input, features, mirror and augmentation
  to `train_cnn.py` (checked), so it is the baseline for the multi-seed comparison.
- Split by signer with `split_signers(pid, SEED)` (14 train / 3 val / 4 test signers). Each SEED gives
  a different signer split. Best epoch chosen on val macro-F1 only; the A-vs-B choice was made on
  validation macro-F1, not test.
- Normalization: x, y centred on mid-shoulder and divided by shoulder width (as before); z centred on
  the mid-shoulder z and divided by the same shoulder width. Mirroring negates x only (not z) and swaps
  left/right hands, left/right pose points (eyes, ears, mouth corners, shoulders, elbows, wrists, hand
  points, hips) and left/right face points (exact MediaPipe face-mesh partners, as on
  `origin/model/conformer-3d`).

## Variants and results

Test numbers are on the 4 held-out signers of each seed's split. "Val F1" is the best validation
macro-F1 during training (no TTA), which is what the selection used.

| Variant | Landmarks | Coords | Feature dim | Seeds | Val F1 (seed 0) | Test accuracy | Test macro-F1 |
|---|---|---|---|---|---|---|---|
| `base` (= train_cnn.py) | hands 42 + pose 6 (shoulders, elbows, wrists) = 48 | x, y | 278 | 0, 1, 2 | 0.864 | **0.785 ± 0.034** (0.822, 0.754, 0.779) | **0.807 ± 0.033** (0.843, 0.778, 0.800) |
| A `base_xyz` (depth only) | same 48 | x, y, z | 416 | 0 | 0.857 | 0.781 | 0.801 |
| B `face_pose_xyz` (everything) | hands 42 + pose 25 (all upper body incl. nose, eyes, ears, mouth, hand points, hips) + face 76 (40 lips, eyes, brows, nose, cheeks) = 143 | x, y, z | 986 | 0, 1, 2 | 0.875 | 0.772 ± 0.011 (0.783, 0.761, 0.771) | 0.789 ± 0.010 (0.800, 0.781, 0.786) |

Mean ± sample std over seeds. B won the seed-0 validation comparison (0.875 vs 0.857 for A), so B was
the one run on all three seeds, as planned.

Mean per-word test recall (seeds 0-2 for base and B, seed 0 for A):

| Word | base | A (z only, seed 0) | B (everything) |
|---|---|---|---|
| hello | 0.76 | 0.62 | 0.86 |
| thankyou | 0.83 | 0.91 | 0.81 |
| please | 0.91 | 0.93 | 0.90 |
| yes | 0.91 | 0.90 | 0.88 |
| no | 0.88 | 0.87 | 0.84 |
| drink | 0.74 | 0.79 | 0.76 |
| look | 0.64 | 0.55 | 0.58 |
| wait | 0.82 | 0.64 | 0.77 |
| cat | 0.82 | 0.90 | 0.87 |
| pizza | 0.68 | 0.85 | 0.62 |
| other | 0.75 | 0.74 | 0.73 |

## What helped, what didn't

- **Depth alone (A)** did not help: seed 0 test 0.781 / 0.801 vs 0.822 / 0.843 for the same split,
  and lower val F1 too. MediaPipe z is noisy (pose z especially) and the test signers are few.
- **Everything (B)** had the best seed-0 validation F1 but lower test scores on every seed except
  seed 1, where it was about equal (0.781 vs 0.778 F1). Mean test macro-F1 0.789 vs 0.807. The gap is inside the
  seed-to-seed spread (baseline std 0.033), so the fair reading is "no measurable gain", not "B is
  clearly worse". B was more stable across splits (std 0.010 vs 0.033).
- Face points helped words signed near the face in recall (hello +0.10, cat +0.05) but hurt
  `look`, `pizza` and `wait`. With only 14 training signers the 3.5x larger input seems to overfit
  signer-specific face/pose detail.
- Seed variance is large: the same baseline ranges 0.778-0.843 macro-F1 across splits. The single
  committed 82.5% / 84.4% number is the most favourable split (seed 0); the 3-split mean is
  78.5% / 80.7%.
- Not tried because of the time limit: x/y-only face or pose sets (no z), face points relative to the
  nose, per-group dropout, wider models for the larger input.

## Reproduce

From `src/` (needs `data/`, `train.csv`, `subset.csv`; CUDA torch optional, about 3.5 min per run on an RTX 3050 Ti):

```powershell
cd src
python preprocess.py                     # baseline arrays -> processed/ (unchanged)
python preprocess_more.py                # 143-landmark xyz superset -> processed_more/X.npy (N,32,143,3)
python train_cnn.py                      # original baseline, SEED 0
python train_cnn_more.py --list
foreach ($s in 0,1,2) {
  python train_cnn_more.py --variant base          --seed $s   # baseline input, any seed
  python train_cnn_more.py --variant face_pose_xyz --seed $s   # variant B
}
python train_cnn_more.py --variant base_xyz --seed 0           # variant A
```

Each run writes `processed_more/results/<variant>_s<seed>.json` (test acc, macro-F1, val F1, per-word
recall). Add `--report <file>` to write a classification report and `--save-model` to save
`cnn_more_model.pt`. GPU runs are not bit-reproducible; a rerun of seed 0 baseline gave 0.822 / 0.843
vs the committed 0.825 / 0.844.

The best model is still the baseline: `python train_cnn.py` (48 landmarks, x/y).
