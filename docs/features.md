# Feature extraction: how to run it

## The files
| File | What it does |
|---|---|
| `eeg_data.py` | Finds the EEG files, reads ONE file, and works out its label (focal = 1, non-focal = 0) from the file name. |
| `eeg_features.py` | The 16 feature functions for one channel (statistical, Hjorth, frequency band power, entropy). |
| `make_split.py` | Step 1. Makes the fixed 80:20 stratified split and saves `split.csv`. |
| `extract_features.py` | Step 2. Goes through the files one at a time and saves `features.csv` (one row per file, 32 features). |

## Steps (in a terminal, inside this `scripts` folder)
```bash
pip install -r requirements.txt
python make_split.py --data "C:/path/to/eeg/folder"
python extract_features.py --data "C:/path/to/eeg/folder" --limit 5   # quick test on 5 files
python extract_features.py --data "C:/path/to/eeg/folder"             # the full run
```
- Put all the `.txt` files under one folder (sub-folders are fine). Only files named like `Data_F_Ind0001.txt` / `Data_N_Ind0001.txt` are used.
- The finished full-dataset results are in `results/full/` (7,500 files, 32 features). You do not need to run this again unless a feature changes.
- If you stop the full run, run the same command again. It skips files already done.
- `make_split.py` will refuse to overwrite `split.csv`, so the test set stays fixed.

## What comes out
`features.csv` has columns: `file, label, split, X_mean ... X_permutation_entropy, Y_mean ... Y_permutation_entropy`.
Later, the model scripts use rows with `split == "dev"` for training and 5-fold CV, and rows with `split == "test"` only at the very end.

## Choices to check with your supervisor (my guesses)
- Gamma band = 30 to 100 Hz.
- Band power is absolute power (not relative to total power).
- No extra filtering (I assume the dataset is already filtered).
- Sample entropy m = 2, r = 0.2 x std. Permutation entropy order 3, delay 1.
- Random seed 42 for the split.
