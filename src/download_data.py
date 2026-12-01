"""
download_data.py  -  download and extract the entire Kaggle asl-signs dataset.

Run from src/:
    python download_data.py
"""
import os
import subprocess
import zipfile
import pandas as pd

DATA_DIR = "data"
ZIP_PATH = "asl-signs.zip"
DELETE_ZIP_AFTER = True


def main():
    df = pd.read_csv("train.csv")
    all_paths = df["path"].unique().tolist()
    needed = [p for p in all_paths if not os.path.exists(os.path.join(DATA_DIR, p))]

    print(f"Total sequences in train.csv: {len(all_paths)}")
    print(f"Already on disk: {len(all_paths) - len(needed)} | To extract: {len(needed)}")

    if needed:
        if not os.path.exists(ZIP_PATH):
            print("Downloading asl-signs.zip in a single API call...")
            subprocess.run(["kaggle", "competitions", "download", "-c", "asl-signs"], check=True)

        print("Extracting parquet files from asl-signs.zip (takes ~15-25 min on Windows)...")
        with zipfile.ZipFile(ZIP_PATH) as zf:
            for i, p in enumerate(needed, 1):
                zf.extract(p, DATA_DIR)
                if i % 10000 == 0 or i == len(needed):
                    print(f"  extracted {i}/{len(needed)}")

    have = sum(os.path.exists(os.path.join(DATA_DIR, p)) for p in all_paths)
    print(f"Verified: {have}/{len(all_paths)} files present")

    if DELETE_ZIP_AFTER and have == len(all_paths) and os.path.exists(ZIP_PATH):
        os.remove(ZIP_PATH)
        print("Removed asl-signs.zip to free disk space")


if __name__ == "__main__":
    main()