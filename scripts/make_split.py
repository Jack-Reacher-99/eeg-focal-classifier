"""
make_split.py  (STEP 1 - run this once, BEFORE training anything)
=============
Makes the fixed 80:20 development/test split.

What it does, in simple words:
  1. Finds every EEG file and works out its label (focal=1, non-focal=0).
  2. Puts 20% of the files aside as the TEST set. "Stratified" means the
     test set keeps the same focal/non-focal mix as the full data (50/50).
  3. Saves the list to split.csv so the split is always the same.

The split is per recording (per file), so the X and Y channels of one
file always stay together, as the project plan says.

Do NOT look at the test files again until the final evaluation.

How to run (from a terminal, inside the scripts folder):
    python make_split.py --data "path/to/your/eeg/folder"
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from eeg_data import find_eeg_files, label_from_filename

RANDOM_STATE = 42   # fixed "seed" so you get the SAME split every time
TEST_SIZE = 0.20    # 20% test, 80% development


def main():
    parser = argparse.ArgumentParser(description="Make the fixed 80:20 split.")
    parser.add_argument("--data", required=True, help="Folder with the EEG .txt files")
    parser.add_argument("--out", default="split.csv", help="Where to save the split list")
    args = parser.parse_args()

    out_path = Path(args.out)
    if out_path.exists():
        # Safety: never overwrite the split by accident, it must stay fixed
        print(f"{out_path} already exists. Delete it yourself if you really want a new split.")
        return

    # 1. List the files and their labels
    files = find_eeg_files(args.data)
    table = pd.DataFrame({
        "file": [f.name for f in files],
        "label": [label_from_filename(f) for f in files],
    })
    print(f"Found {len(table)} files: {table['label'].sum()} focal, {(table['label'] == 0).sum()} non-focal")

    # 2. Stratified 80:20 split
    dev_files, test_files = train_test_split(
        table["file"],
        test_size=TEST_SIZE,
        stratify=table["label"],    # keep the same class balance in both parts
        random_state=RANDOM_STATE,
    )
    table["split"] = "dev"
    table.loc[table["file"].isin(test_files), "split"] = "test"

    # 3. Save and show a summary
    table.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    print(pd.crosstab(table["split"], table["label"].map({1: "focal", 0: "non-focal"})))


if __name__ == "__main__":
    main()
