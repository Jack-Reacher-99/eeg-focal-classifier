"""
predict.py  -  use the trained AI model on ONE EEG recording.

What it does, in simple words:
  1. Reads one Bern-Barcelona style file (10,240 rows, 2 columns: X and Y).
  2. Computes the same 32 features that the model was trained on
     (16 for channel X, 16 for channel Y).
  3. Loads the saved Gradient Boosting model and prints its guess:
     "focal" or "non-focal", with the model's probability of "focal".

How to run (inside the scripts folder):
    python predict.py "C:/path/to/Data_F_Ind0001.txt"
    python predict.py "C:/path/to/Data_F_Ind0001.txt" "C:/path/to/Data_N_Ind0001.txt"

IMPORTANT: this is a research prototype for a university project.
It is NOT a medical device and must not be used to diagnose anyone.
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from eeg_data import load_eeg_file
from eeg_features import extract_channel_features

# The saved model lives in results/models/, one folder up from scripts/
DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "results" / "models" / "best_model.joblib"


def features_for_file(path):
    """Return a one-row table with the 32 features of one EEG file."""
    x, y = load_eeg_file(path)                     # the two channels
    row = {}
    row.update(extract_channel_features(x, "X_"))  # 16 features from channel X
    row.update(extract_channel_features(y, "Y_"))  # 16 features from channel Y
    return pd.DataFrame([row])


def main():
    parser = argparse.ArgumentParser(description="Predict focal / non-focal for EEG files.")
    parser.add_argument("files", nargs="+", help="One or more EEG .txt files")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Path to best_model.joblib")
    args = parser.parse_args()

    # The saved file is a small dictionary: the model itself, its name,
    # and the list of feature names in the exact order the model expects.
    saved = joblib.load(args.model)
    model, feature_names = saved["model"], saved["features"]
    print(f"Model: {saved['name']}  (research prototype, not a diagnosis)\n")

    for path in args.files:
        table = features_for_file(path)[feature_names]      # same column order as in training
        prob_focal = model.predict_proba(table)[0, 1]       # column 1 = class 1 = focal
        guess = "focal" if prob_focal >= 0.5 else "non-focal"
        print(f"{Path(path).name}: {guess}  (probability of focal = {prob_focal:.2f})")


if __name__ == "__main__":
    main()
