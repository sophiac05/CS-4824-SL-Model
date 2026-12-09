# ASL Word Recognition (CS 4824 Machine Learning Project) 

Real-time American Sign Language (ASL) word recognition from a webcam. A webcam feed is turned
into hand and body landmarks with MediaPipe, and a machine learning model classifies the sign into
a word shown as text.

```
webcam video -> MediaPipe landmarks -> preprocessing -> classifier -> word on screen
```

## Team

| Name | Role |
|---|---|
| Daania Abbas | Research lead, model lead |
| Sophia Clark | Data collection, research lead |
| Giovanni Garcia | Model lead |
| Sid Gvalani | Project manager, data collection |
| Srikar Nagoti | Model lead |

## Timeline

| Date | Milestone |
|---|---|
| Nov 20 | Finalize model: test, tune and evaluate models, analyze errors |
| Dec 3 | Course project presentation and live demo |
| Dec 8 | Final report: problem, methods, results and quantitative analysis |

## Repository contents

| File | What it does |
|---|---|
| `download_data.py` | Downloads only the Kaggle files we need (not the full 57 GB) and writes `subset.csv` |
| `preprocess.py` | Turns the downloaded parquet files into fixed-size arrays in `processed/` |
| `train_baseline.py` | Random forest baseline (the number to beat) |
| `train_gru.py` | Bidirectional GRU with augmentation |
| `train_cnn.py` | 1D temporal CNN on the 48-landmark x/y input, with augmentation and test-time augmentation (our best model so far) |
| `preprocess_more.py` | Optional: writes a 143-landmark x/y/z version of the data to `processed_more/` for landmark experiments |
| `train_cnn_more.py` | The same 1D-CNN on a selectable landmark set (`--variant`, `--seed`, `--list`) |
| `EXPERIMENTS_SUMMARY.md` | Full write-up of the 1D-CNN depth and face/pose landmark experiments |
| `demo_webcam.py` | Real-time webcam demo (needs `preprocess.py`, `train_gru.py` and a trained `gru_model.pt`) |
| `best_words.py` | Picks the words a model is best at, for demos with many words |
| `.gitignore` | Keeps data, models and tokens out of git |

Not committed (created locally by the scripts): `train.csv`, `subset.csv`, `data/`, `processed/`,
`processed_more/`, `gru_model.pt`, `cnn_model.pt`, `*_confusion_matrix.csv`.

## Setup (Windows PowerShell)

Requires Python 3.10 or newer.

```powershell
python -m pip install pandas numpy pyarrow kaggle scikit-learn torch
```

`torch` is a large download. If it fails to install, run the training scripts in Google Colab instead.

### 1. Kaggle account and token (every teammate does this separately)

1. Create a Kaggle account and verify your phone number (Kaggle requires this for competition data).
2. Open <https://www.kaggle.com/competitions/asl-signs/rules> and accept the rules while logged in.
3. Go to <https://www.kaggle.com/settings/api>, click **Generate New Token**, and save it:

```powershell
mkdir $HOME\.kaggle -Force
Set-Content -Path $HOME\.kaggle\access_token -Value "PASTE_YOUR_TOKEN_HERE"
```

**Never commit a token, paste it in chat or a screenshot, or share it between teammates.** If one leaks,
revoke it on the same Kaggle page and generate a new one.

### 2. Get `train.csv`

On the competition's Data tab (<https://www.kaggle.com/competitions/asl-signs/data>), click the download
arrow on the `train.csv` card (6 MB). **Do not click "Download All"** (about 57 GB). Put `train.csv`
in the repo folder.

### 3. Download the data we use

```powershell
python download_data.py
```

With the default settings this fetches up to 400 files per target word (the dataset has roughly 300 to 415 per
word) plus 5 files from each of the other 240 signs for the `other` class (1,200 files), a few GB in total.
Lower `PER_SIGN` in `download_data.py` for a faster, smaller download (our webcam-demo model used about 50 per
word). It takes a while, retries on dropped connections, and is safe to re-run: it skips files it already
has. Check progress from a second window:

```powershell
python -c "import glob; print(len(glob.glob('data/train_landmark_files/*/*.parquet')), 'files')"
```

### 4. Preprocess

```powershell
python preprocess.py
```

Writes `processed/X.npy`, `y.npy`, `participants.npy` and `labels.json`. Check that the printed
"examples per class" looks right.

Optional, only needed for `train_cnn_more.py` (the landmark experiments):

```powershell
python preprocess_more.py
```

Writes `processed_more/X.npy` with shape `(N, 32, 143, 3)`: x, y and z for both hands, 25 pose points and 76
face points. Labels and signers are identical to `processed/`, and `processed/` is left untouched.

### 5. Train

```powershell
python train_baseline.py
python train_gru.py
python train_cnn.py
```

`train_cnn.py` takes about 3.5 minutes on a CUDA GPU (much longer on CPU). It writes
`cnn_classification_report.txt`, `cnn_confusion_matrix.csv` and `cnn_model.pt`.

## The data

We use the Kaggle competition **Google - Isolated Sign Language Recognition**
(<https://www.kaggle.com/competitions/asl-signs>): about 94,000 recordings of 250 single ASL signs from
21 signers, already converted to MediaPipe landmarks (no video). Check the competition's rules for the
license and allowed use.

- `train.csv` has one row per recording: `path`, `participant_id`, `sequence_id`, `sign`.
- The label is **not** in the file name. `train_landmark_files/<participant_id>/<sequence_id>.parquet`
  is looked up in `train.csv` to get the sign.
- Each parquet file has one row per landmark per frame (`frame`, `row_id`, `type`, `landmark_index`,
  `x`, `y`, `z`), 543 landmarks per frame. Undetected landmarks are NaN.
- Landmark order within a frame: face 0-467, left hand 468-488, pose 489-521, right hand 522-542.

### Our vocabulary

`hello, thankyou, please, yes, no, drink, look, wait, cat, pizza` plus `other`.

`other` is built from a small random sample of the remaining 240 signs and is one lumped class. The model
cannot say *which* other word was signed, only that it is not one of ours.

**To change the vocabulary,** edit `SIGNS` in **both** `download_data.py` and `preprocess.py` (they must be
identical), then re-run the download and preprocessing. Avoid near-identical pairs (for example
`listen`/`hear`, `wake`/`awake`) and watch the confusion matrix for look-alikes.

## What preprocessing does

For each recording, `preprocess.py`:

1. Keeps both hands (21 points each) and 6 upper-body pose points (shoulders, elbows, wrists), using x and y
   only. The 468 face points are dropped.
2. Centers on the mid-shoulder point and scales by shoulder width, so position and distance from the camera
   do not matter.
3. Resamples to a fixed 32 frames.
4. Replaces undetected points with zeros.

Output shapes: `X` is `(N, 32, 96)`, where 96 = 48 landmarks x 2 coordinates.

## Models

- **Baseline** (`train_baseline.py`): random forest on per-feature mean, std, min and max over time. It
  ignores frame order, so it is a floor, not the goal.
- **GRU** (`train_gru.py`): 2-layer bidirectional GRU on the full sequence. Adds hand-shape features
  (landmarks relative to each wrist) and motion features (frame differences). Each epoch applies
  augmentation: left/right mirroring, rotation, scale, shift, time stretch and noise. Also prints a
  confidence-threshold table (low-confidence predictions become `other`).
- **1D-CNN** (`train_cnn.py`): temporal convolutional network on the same 48 landmarks.
  - *Features (278 per frame):* positions (96), hand shape relative to each wrist (84), frame-to-frame
    motion (96) and a hand-present flag per hand (2).
  - *Architecture:* three Conv1d blocks over time (128, 256, 256 channels; kernel sizes 3, 3, 5; BatchNorm,
    ReLU, dropout), then mean and max pooling over time, then a linear classifier.
  - *Training:* 120 epochs, AdamW with a OneCycle learning-rate schedule, label smoothing 0.1 and class
    weights. Augmentation: left/right mirroring, time crop and stretch, rotation, scale, shift and noise.
    Best epoch chosen on validation macro-F1 only.
  - *Test-time augmentation:* averages predictions over 4 temporal crops, each with and without mirroring.
- **1D-CNN landmark experiments** (`train_cnn_more.py`): the same model, training and evaluation, with only
  the input landmarks changed: adding depth (z), more pose points and 76 face points. None beat the
  48-landmark x/y input (see Results). Details and commands to reproduce are in `EXPERIMENTS_SUMMARY.md`.

## Evaluation rules (please follow these so results are comparable)

- **Always split by signer** (`participants.npy`), never by random row. Random splits put the same person
  in train and test and make scores look better than they are. Both training scripts already do this
  with `SEED = 0`.
- **Report macro-F1 and per-word recall, not only accuracy.** `other` is a large class, so accuracy alone
  can look fine when the target words are weak.
- Test sets are small (a handful of signers). Rerun with a different `SEED` or use signer-grouped
  cross-validation before drawing conclusions from a difference of a few points.
- Do not tune on the test signers. The GRU picks its best epoch on the validation signers only.

## Results

Fill this table in as experiments finish. Keep the settings next to each number.

| Model | Data per word | Test accuracy | Test macro-F1 | Notes |
|---|---|---|---|---|
| Random forest baseline | 50 | 0.345 | 0.353 | 5 held-out signers; `other` recall was low |
| GRU (BiGRU, 278 features, augmentation) | 50 | TBD | TBD | Model used in the webcam demo; 4 held-out signers |
| GRU | ~400 | TBD | TBD | |
| 1D-CNN (`train_cnn.py`) | ~400 | 0.825 | 0.844 | `SEED = 0` split, 4 held-out signers (981 clips), with TTA |
| 1D-CNN, mean of 3 signer splits | ~400 | 0.785 ± 0.034 | 0.807 ± 0.033 | Seeds 0, 1, 2; the more realistic estimate |
| 1D-CNN + depth (z) | ~400 | 0.781 | 0.801 | Seed 0 only; no gain over x/y |
| 1D-CNN + depth + face/pose (143 landmarks) | ~400 | 0.772 ± 0.011 | 0.789 ± 0.010 | Seeds 0, 1, 2; no gain |

GRU recall by word on held-out signers (the webcam-demo words; the test set is small, so each value is rough):

| Word | Correct / test clips | Recall |
|---|---|---|
| yes | 8 / 9 | 89% |
| please | 7 / 8 | 88% |
| hello | 7 / 9 | 78% |
| thank you | 5 / 10 | 50% |
| wait | 3 / 11 | 27% |

Note: the random forest held out 5 signers and the GRU held out 4, so they are not scored on exactly the same
people. Use the same test fraction in both scripts for a strict comparison.

1D-CNN recall by word on held-out signers (`train_cnn.py`, about 400 clips per word):

| Word | Recall, seed 0 | Mean recall, seeds 0-2 |
|---|---|---|
| please | 0.93 | 0.91 |
| cat | 0.91 | 0.82 |
| yes | 0.90 | 0.91 |
| thankyou | 0.89 | 0.83 |
| no | 0.87 | 0.88 |
| drink | 0.84 | 0.74 |
| other | 0.83 | 0.75 |
| pizza | 0.79 | 0.68 |
| hello | 0.78 | 0.76 |
| wait | 0.76 | 0.82 |
| look | 0.61 | 0.64 |

Notes on the 1D-CNN numbers:

- **Seed matters more than the variants do.** The same model scores 0.778 to 0.843 macro-F1 depending on
  which signers are held out. The 0.825 / 0.844 headline is the most favourable split; the 3-split mean is
  the better estimate of how it will do on new people.
- **More landmarks did not help.** Depth alone lowered both validation and test scores (MediaPipe z is
  noisy). Adding face and more pose points helped signs made near the face (`hello`, `cat`) but hurt
  `look`, `pizza` and `wait`; with only 14 training signers the 3.5x larger input likely overfits.
- The 1D-CNN uses about 400 clips per word and holds out 4 signers, so it is not directly comparable to the
  50-per-word random forest and GRU rows above.

## Running the live demo

`demo_webcam.py` reads the webcam, extracts landmarks with MediaPipe, and prints recognized words on screen.
It needs `preprocess.py`, `train_gru.py` and a trained `gru_model.pt` in the same folder.

**MediaPipe has two constraints:** it does not publish packages for Python 3.13, and the
`mp.solutions.holistic` API we use was removed in MediaPipe 0.10.31. So the demo needs Python 3.12 or
older and an older MediaPipe, in its own virtual environment (the training scripts can stay on any Python):

```powershell
py -3.12 -m venv demo_env          # needs Python 3.12 installed from python.org
.\demo_env\Scripts\Activate.ps1
python -m pip install "mediapipe==0.10.21" opencv-python torch scikit-learn pandas pyarrow numpy
python demo_webcam.py
```

If pip complains about conflicting `numpy` versions, install `"numpy<2"`. If you cannot get Python 3.12, ask
the team: only one person needs a working demo environment.

Controls: `q` quit, `m` flip the camera image, `c` clear the transcript, `s` save a snapshot picture 4 seconds
later (time to raise your hands; saved as `snapshot_<number>.png`). Press `m` to try both orientations
and keep the one where the guesses look right (see "Live demo notes" below). Settings at the top of the file
(`CONF_THRESHOLD`, `WINDOW_FRAMES`, `COOLDOWN_S`) control how eager the demo is to print a word.

The demo recognizes one isolated word at a time. It does not translate sentences. A word is shown only when its
probability is at least 0.7 and it wins 3 of the last 5 predictions; the same word can repeat only after the
hands have been lowered.

**Large-vocabulary models (for example the 250-class model):** run `python best_words.py 40` in the folder with
`gru_classification_report.txt` to list the words the model is best at, paste the printed `ALLOWED_WORDS` list into
`demo_webcam.py`, and the demo will only choose from those words and reject signs that are off the list. Remove
one word from any pair that the training output lists as often confused. The demo must use the same
`train_gru.py` that trained the `gru_model.pt` it loads.

## Live demo notes

The model only works if live input matches the training format exactly:

- Build each frame as a 543-landmark array in the **same order** as above (face, left hand, pose, right hand),
  with NaN for anything MediaPipe does not detect, then apply the same steps as `preprocess.py`.
- Check left/right: webcams are often mirrored ("selfie view"). Verify on a few signs that left and right hands
  are not swapped relative to the training data.
- Keep a 32-frame rolling window and only show a word when the model's confidence is above a threshold.
- Public data rarely matches our own camera, lighting and background. Record some of our own examples of
  each word and test on them. That number tells us whether the demo will work.

## Troubleshooting

| Problem | Fix |
|---|---|
| `kaggle` is not recognized | Not needed. The scripts use the Python library, not the command. |
| Authentication required | Token not saved. Re-run the `Set-Content` step, or set `$env:KAGGLE_API_TOKEN` in the same window. |
| 403 / join competition | Accept the rules at the competition's Rules page, on the same account that made the token. |
| `SSLError` / `HTTPError` during download | Usually a dropped connection or rate limit. Just re-run `download_data.py`. Try a different network or turn off VPN. |
| Files nested as `...\16069\train_landmark_files\16069\...` | Old download scripts caused this. Use `download_data.py` from this repo. |
| `ImportError` while preprocessing | Run `python -m pip install pyarrow`. |
| `PermissionError` on `subset.csv` | Another program (Excel, OneDrive sync) has it open. Close it, or work outside OneDrive. |
| OneDrive slows or locks files | Keep the project outside OneDrive, for example `C:\asl`. |

## Working together

- Each person downloads their own copy of the data with their own Kaggle token, or one person zips
  `data/` and `subset.csv` and shares it on the team drive. The selection uses a fixed seed, so every
  machine gets the same files.
- Do not commit `data/`, `processed/`, model files or any token. `.gitignore` covers them, but check
  `git status` before you push.
- Use branches, one per experiment (for example `model/transformer`, `demo/webcam`), and put results in
  the table above with a short note on settings.
- If you change preprocessing, tell everyone: all saved arrays and models must be regenerated.

## References

- Google - Isolated Sign Language Recognition (Kaggle): <https://www.kaggle.com/competitions/asl-signs>
- MediaPipe Holistic: <https://github.com/google-ai-edge/mediapipe>
- Project proposal references, including WLASL (Li et al., WACV 2020) and Sign Language Transformers
  (Camgoz et al., CVPR 2020).
