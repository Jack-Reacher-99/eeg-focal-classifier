"""
extract_features.py  (STEP 2)
===================
Computes 32 features for every EEG file and saves them in features.csv.

What it does, in simple words:
  1. Finds every EEG file.
  2. Opens ONE file, computes 16 features for channel X and 16 for
     channel Y, writes ONE row to features.csv, then forgets that file.
     -> Only one file is ever in memory, so 8 GB RAM is plenty.
  3. If you stop the script (or the laptop sleeps), just run it again:
     files already in features.csv are skipped.

Each row of features.csv = one recording:
    file, label, split, X_mean, ..., X_permutation_entropy, Y_mean, ..., Y_permutation_entropy

How to run:
    python extract_features.py --data "path/to/your/eeg/folder"
(Run make_split.py first, so the "split" column is filled in.)
"""

import argparse
import csv
import time
from pathlib import Path

import pandas as pd

from eeg_data import find_eeg_files, label_from_filename, load_eeg_file
from eeg_features import extract_channel_features


def main():
    parser = argparse.ArgumentParser(description="Extract EEG features to a CSV.")
    parser.add_argument("--data", required=True, help="Folder with the EEG .txt files")
    parser.add_argument("--out", default="features.csv", help="Output CSV file")
    parser.add_argument("--split", default="split.csv", help="Split file from make_split.py")
    parser.add_argument("--limit", type=int, default=None, help="Only do the first N files (for a quick test)")
    args = parser.parse_args()

    out_path = Path(args.out)
    files = find_eeg_files(args.data)
    if args.limit:
        files = files[: args.limit]

    # Look up each file's split (dev/test) if split.csv exists
    split_of = {}
    if Path(args.split).exists():
        split_of = dict(pd.read_csv(args.split)[["file", "split"]].values)
    else:
        print(f"Note: {args.split} not found, the 'split' column will be empty. Run make_split.py first.")

    # Resume: skip files that are already in the output CSV
    done = set()
    if out_path.exists():
        done = set(pd.read_csv(out_path, usecols=["file"])["file"])
        print(f"{len(done)} files already done, skipping them.")
    todo = [f for f in files if f.name not in done]
    print(f"{len(todo)} files to process.")

    writer = None
    start = time.time()
    with open(out_path, "a", newline="") as handle:
        for i, path in enumerate(todo, start=1):
            try:
                x, y = load_eeg_file(path)                     # read ONE file
                row = {
                    "file": path.name,
                    "label": label_from_filename(path),
                    "split": split_of.get(path.name, ""),
                }
                row.update(extract_channel_features(x, "X_"))  # 16 features from X
                row.update(extract_channel_features(y, "Y_"))  # 16 features from Y
            except Exception as error:
                # One bad file should not stop the whole run
                print(f"  Skipped {path.name}: {error}")
                continue

            # Write the header once (only if the file is new), then the row
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
                if handle.tell() == 0:
                    writer.writeheader()
            writer.writerow(row)
            handle.flush()  # save to disk now, so nothing is lost if stopped

            # Progress message every 25 files
            if i % 25 == 0 or i == len(todo):
                per_file = (time.time() - start) / i
                left_min = per_file * (len(todo) - i) / 60
                print(f"  {i}/{len(todo)} done  ({per_file:.2f} s per file, about {left_min:.0f} min left)")

    print(f"Finished. Features saved in {out_path}")


if __name__ == "__main__":
    main()
