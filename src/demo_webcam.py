"""
demo_webcam.py  -  live ASL word recognition from a webcam.

Needs (same folder): preprocess.py, train_gru.py, gru_model.pt
Run:   python demo_webcam.py
Keys:  q = quit    m = flip the camera image (try both if left/right look wrong)
       c = clear the transcript
       s = snapshot: saves a picture 4 seconds later (time to raise your hands)

How it works
  webcam frame -> MediaPipe Holistic -> 543 landmarks (same order as the Kaggle data)
  -> rolling window of the last ~40 frames -> the SAME preprocessing and features as
  training -> GRU -> smoothing + confidence threshold -> word on screen.

IMPORTANT: this needs Python 3.12 or older and an older MediaPipe (see README, "Live demo").
Everything that is NOT camera/MediaPipe/torch code is import-safe, so it can be tested alone.
"""
import time
from collections import deque, Counter

import numpy as np

import preprocess as pp               # identical preprocessing to training
from train_gru import features        # identical feature builder to training

# ---- settings you can tune ----
WINDOW_FRAMES = 40       # how many recent frames to look at (~1.5 s)
MIN_HAND_FRAC = 0.4      # need a hand visible in this share of the window, else "idle"
CONF_THRESHOLD = 0.7     # below this, show nothing (raise it to cut false alarms)
SMOOTH_N, SMOOTH_NEED = 5, 3    # a word must win 3 of the last 5 predictions
COOLDOWN_S = 2.0         # don't repeat the same word within this many seconds
PREDICT_EVERY = 3        # run the model every N frames (saves CPU)
RELEASE_FRAMES = 8       # a word can repeat only after no hand was seen for this many frames
MODEL_COMPLEXITY = 1     # MediaPipe: 0 is faster, 1 is more accurate
CAMERA_INDEX = 0
# Restrict the demo to words the model is good at (paste the list printed by best_words.py).
# None = allow every word the model knows.
ALLOWED_WORDS = None
MIN_ALLOWED_MASS = 0.4   # when ALLOWED_WORDS is set: reject if less than this share of the
                         # model's probability is on listed words (i.e. signing something off-list)
# --------------------------------


def results_to_array(res):
    """MediaPipe Holistic result -> (543, 2) array in training order:
    face 0-467 | left hand 468-488 | pose 489-521 | right hand 522-542. NaN = not detected."""
    arr = np.full((543, 2), np.nan, dtype=np.float32)

    def put(lms, start, n):
        if lms is None:
            return
        pts = lms.landmark
        for i in range(min(n, len(pts))):
            arr[start + i] = (pts[i].x, pts[i].y)

    put(res.face_landmarks, 0, 468)
    put(res.left_hand_landmarks, 468, 21)
    put(res.pose_landmarks, 489, 33)
    put(res.right_hand_landmarks, 522, 21)
    return arr


def hand_visible(arr):
    return (not np.isnan(arr[468, 0])) or (not np.isnan(arr[522, 0]))


def window_to_input(frames, mu, sd):
    """List of (543, 2) frames -> normalised model input (1, 32, n_features)."""
    xy = np.stack(frames)                          # (n, 543, 2)
    seq = pp.preprocess(xy)                        # (32, 96), same as training
    feats = features(seq.reshape(1, pp.T, 48, 2))  # same feature builder as training
    if feats.shape[2] != mu.shape[2]:
        raise SystemExit(
            f"Model expects {mu.shape[2]} features per frame but this train_gru.py makes "
            f"{feats.shape[2]}. Use the SAME train_gru.py that trained gru_model.pt.")
    return ((feats - mu) / sd).astype(np.float32)


def build_allowed(labels, allowed_words):
    """Indices of the classes the demo may choose from."""
    if not allowed_words:
        return np.arange(len(labels))
    unknown = [w for w in allowed_words if w not in labels]
    if unknown:
        raise SystemExit(f"These words are not in this model's vocabulary: {unknown}")
    idx = [labels.index(w) for w in allowed_words]
    if "other" in labels and "other" not in allowed_words:
        idx.append(labels.index("other"))        # keep the idle class so it can still reject
    return np.array(idx)


def choose_word(p, labels, allowed_idx, conf_thr, min_mass):
    """p = model probabilities. Returns (best name, confidence, listed-word mass, word or None)."""
    pa = p[allowed_idx]
    mass = float(pa.sum())
    q = pa / max(mass, 1e-9)                     # confidence among the allowed words
    j = int(q.argmax())
    name, conf = labels[int(allowed_idx[j])], float(q[j])
    ok = name != "other" and conf >= conf_thr and mass >= min_mass
    return name, conf, mass, (name if ok else None)


class Smoother:
    """Turns a stream of per-window predictions into stable, non-repeating words."""

    def __init__(self, n=SMOOTH_N, need=SMOOTH_NEED, cooldown=COOLDOWN_S):
        self.buf = deque(maxlen=n)
        self.need, self.cooldown = need, cooldown
        self.last_word, self.last_time = None, -1e9
        self.blocked = None      # word just printed; it cannot print again until hands go down

    def update(self, word, now, hands_down=False):
        """word = predicted word or None (idle/unsure). hands_down = no hand seen recently.
        Returns a word to print, or None."""
        if hands_down:
            self.blocked = None
        self.buf.append(word)
        if word is None or Counter(self.buf)[word] < self.need:
            return None
        if word == self.blocked:
            return None          # still the same sign that was already printed
        if word == self.last_word and now - self.last_time < self.cooldown:
            return None
        self.last_word, self.last_time = word, now
        self.blocked = word
        self.buf.clear()
        return word


def main():
    import cv2
    import torch
    import mediapipe as mp
    from train_gru import build_model

    ckpt = torch.load("gru_model.pt", map_location="cpu", weights_only=False)  # our own file
    labels, mu, sd = ckpt["labels"], ckpt["mu"], ckpt["sd"]
    if "hid" in ckpt:                     # newer train_gru.py builds the net from this global
        import train_gru
        train_gru.HID = ckpt["hid"]
    model = build_model(mu.shape[2], len(labels))
    model.load_state_dict(ckpt["state"])
    model.eval()
    allowed_idx = build_allowed(labels, ALLOWED_WORDS)
    print(f"model knows {len([l for l in labels if l != 'other'])} words; "
          f"demo will choose from {len([i for i in allowed_idx if labels[i] != 'other'])}")

    holistic = mp.solutions.holistic.Holistic(
        model_complexity=MODEL_COMPLEXITY,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)
    draw = mp.solutions.drawing_utils
    hol = mp.solutions.holistic

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam. Try CAMERA_INDEX = 1, and close other apps using it.")

    frames = deque(maxlen=WINDOW_FRAMES)
    smoother = Smoother()
    transcript, flip, n = [], True, 0
    snap_at = None
    shown_name, shown_conf, status = "", 0.0, "waiting"
    t_prev, fps = time.time(), 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if flip:
            frame = cv2.flip(frame, 1)
        res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frames.append(results_to_array(res))
        n += 1

        if len(frames) >= WINDOW_FRAMES // 2 and n % PREDICT_EVERY == 0:
            hand_frac = float(np.mean([hand_visible(a) for a in frames]))
            if hand_frac < MIN_HAND_FRAC:
                word, shown_name, shown_conf, status = None, "", 0.0, "no hands"
            else:
                x = torch.tensor(window_to_input(list(frames), mu, sd))
                with torch.no_grad():
                    p = torch.softmax(model(x), 1)[0].numpy()
                shown_name, shown_conf, mass, word = choose_word(
                    p, labels, allowed_idx, CONF_THRESHOLD, MIN_ALLOWED_MASS)
                status = "signing?" if mass >= MIN_ALLOWED_MASS else "not on word list"
            hands_down = not any(hand_visible(a) for a in list(frames)[-RELEASE_FRAMES:])
            out = smoother.update(word, time.time(), hands_down)
            if out:
                transcript.append(out)

        # ---- drawing ----
        draw.draw_landmarks(frame, res.left_hand_landmarks, hol.HAND_CONNECTIONS)
        draw.draw_landmarks(frame, res.right_hand_landmarks, hol.HAND_CONNECTIONS)
        draw.draw_landmarks(frame, res.pose_landmarks, hol.POSE_CONNECTIONS)
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 0), -1)
        cv2.putText(frame, f"guess: {shown_name or '-'}  ({shown_conf:.2f})   [{status}]",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"fps {fps:.0f} | flip {'on' if flip else 'off'} | q quit, m flip, c clear, s snapshot",
                    (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        cv2.rectangle(frame, (0, h - 50), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, " ".join(transcript[-8:]), (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        if snap_at is not None:
            left = snap_at - time.time()
            if left > 0:
                cv2.putText(frame, f"snapshot in {left:.0f}", (w // 2 - 90, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            else:
                cv2.imwrite(f"snapshot_{int(time.time())}.png", frame)
                print("saved snapshot")
                snap_at = None
        cv2.imshow("ASL demo", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s") and snap_at is None:
            snap_at = time.time() + 4        # press s, then get your hands up: saves in 4 seconds
        elif key == ord("q"):
            break
        elif key == ord("m"):
            flip = not flip
            frames.clear()
        elif key == ord("c"):
            transcript.clear()

    cap.release()
    cv2.destroyAllWindows()
    holistic.close()


if __name__ == "__main__":
    main()