# Step 1 and 2: the data split and the 32 features

## The data
- **Bern-Barcelona EEG database** (Universitat Pompeu Fabra): 3,750 focal + 3,750 non-focal recordings, all from 5 patients with drug-resistant focal epilepsy (intracranial EEG).
- Each file (`Data_F_IndNNNN.txt` = focal, `Data_N_IndNNNN.txt` = non-focal) has 10,240 rows and 2 comma-separated columns, **X** and **Y**: two neighbouring channels, 512 samples per second, 20 seconds.
- The label comes from the file name (F = 1, N = 0). There are no patient IDs.
- The raw files are not in this repository (see the main README for the download link).

## Step 1: the fixed split (`make_split.py`)
- 80% development (6,000 files), 20% test (1,500 files), stratified so both are 50% focal. Seed 42.
- The split is by recording. X and Y of one file always stay together.
- It is saved once in `results/full/split.csv`, and the script refuses to overwrite it, so the test set never changes.

## Step 2: the features (`eeg_features.py`, `extract_features.py`)
16 features are computed for **each** channel, then X and Y are put side by side: 32 columns (`X_...` and `Y_...`).

| Group | Feature | What it measures, in simple words |
|---|---|---|
| Statistical | `mean` | The average level of the signal |
| | `std` | How much the signal swings around its average |
| | `skewness` | Whether big swings are more often up or down |
| | `kurtosis` | How "spiky" the signal is (rare large peaks) |
| Hjorth | `hjorth_activity` | The signal's power (its variance) |
| | `hjorth_mobility` | Roughly, the average frequency |
| | `hjorth_complexity` | How much the shape differs from a pure sine wave |
| Band power | `power_delta` (0.5 to 4 Hz) | Amount of very slow activity |
| | `power_theta` (4 to 8 Hz) | Slow activity |
| | `power_alpha` (8 to 13 Hz) | Medium activity |
| | `power_beta` (13 to 30 Hz) | Fast activity |
| | `power_gamma` (30 to 100 Hz) | Very fast activity |
| Spectral shape | `dominant_freq` | The frequency with the most power |
| | `spectral_entropy` | How spread out the power is over frequencies (0 = one frequency, 1 = flat) |
| Nonlinear entropy | `sample_entropy` | How unpredictable the signal is: low = regular and repetitive |
| | `permutation_entropy` | How varied the up/down patterns of 3 samples in a row are |

`variance` and `rms` were tried and removed, because they are exact copies of `hjorth_activity` and `std`.

### Settings used
- Power spectrum: Welch's method, 1,024-sample windows (2 s, so 0.5 Hz resolution). Band power is absolute (area under the spectrum), not relative.
- Sample entropy: m = 2, r = 0.2 × standard deviation. Permutation entropy: order 3, delay 1.
- No extra filtering. We assume the providers' own filtering is enough (also to confirm with the supervisor).
- Still to confirm with the supervisor: the gamma upper limit (100 Hz) and absolute vs relative band power.

## How to run (in a terminal, inside the `scripts` folder)
```bash
pip install -r ../requirements.txt
python make_split.py --data "C:/path/to/eeg/folder"
python extract_features.py --data "C:/path/to/eeg/folder" --limit 5   # quick test on 5 files
python extract_features.py --data "C:/path/to/eeg/folder"             # the full run
```
- Put all the `.txt` files under one folder (sub-folders are fine). Only files named like `Data_F_Ind0001.txt` / `Data_N_Ind0001.txt` are used.
- It reads one file at a time (about 0.4 s each, about 50 minutes for all 7,500) and uses little memory.
- If you stop the full run, run the same command again. It skips files already done.
- The finished results are in `results/full/` (7,500 rows, 32 features, no missing values). You do not need to run this again unless a feature changes.

## What comes out
`features.csv` has columns: `file, label, split, X_mean ... X_permutation_entropy, Y_mean ... Y_permutation_entropy`.
The model scripts use rows with `split == "dev"` for training and 5-fold cross-validation, and rows with `split == "test"` only at the very end.
