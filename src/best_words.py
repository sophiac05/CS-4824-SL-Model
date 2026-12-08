"""
best_words.py  -  pick the words a model is best at, to use as ALLOWED_WORDS in demo_webcam.py.

Run in the folder that has gru_classification_report.txt (written by train_gru.py):
    python best_words.py          # best 40 words
    python best_words.py 30       # best 30 words
It ranks words by F1 on the held-out test signers and prints a list you can paste into
demo_webcam.py. If two words in the list are often confused (see the 'Top confused pairs'
printed at the end of training), remove one of them.
"""
import sys

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
SKIP = {"accuracy", "macro avg", "weighted avg", "micro avg", "other"}

rows = []
for line in open("gru_classification_report.txt"):
    parts = line.split()
    if len(parts) < 5:
        continue
    name = " ".join(parts[:-4])
    try:
        precision, recall, f1, support = (float(x) for x in parts[-4:])
    except ValueError:
        continue
    if name in SKIP:
        continue
    rows.append((name, f1, support))

if not rows:
    raise SystemExit("No per-word rows found. Is gru_classification_report.txt in this folder?")

rows.sort(key=lambda r: (-r[1], -r[2]))
best = rows[:N]
print(f"{len(rows)} words in the report; best {len(best)} by test F1:\n")
for name, f1, sup in best:
    print(f"  {name:14s} F1 {f1:.2f}   ({int(sup)} test clips)")
print("\nPaste into demo_webcam.py:\n")
print("ALLOWED_WORDS = [" + ", ".join(f'"{n}"' for n, _, _ in best) + "]")