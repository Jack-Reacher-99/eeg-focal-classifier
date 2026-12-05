"""
eeg_data.py
===========
Small helper functions to FIND and READ the Bern-Barcelona EEG files.

Other scripts import these:
    from eeg_data import find_eeg_files, label_from_filename, load_eeg_file

CONFIRMED on the real data (5 Dec 2026, the two 50-file sample archives):
    Data_F_Ind0001.txt   (focal)
    Data_N_Ind0001.txt   (non-focal)
Each file: 10,240 lines, no header, two numbers per line (X, Y) separated
by a comma, with extra spaces in front, e.g. "  -23.584467,   22.621477".
"""

import re
from pathlib import Path

import numpy as np

EXPECTED_SAMPLES = 10240  # 20 seconds x 512 Hz


def find_eeg_files(data_folder):
    """Return a sorted list of every EEG file inside data_folder (and its sub-folders).
    Only names like Data_F_Ind0001.txt / Data_N_Ind0001.txt are used, so other
    .txt files in the folder (notes, logs) are ignored."""
    files = sorted(Path(data_folder).rglob("Data_[FN]_Ind*.txt"))
    if not files:
        raise FileNotFoundError(f"No Data_F_/Data_N_ .txt files found in {data_folder}")
    return files


def label_from_filename(path):
    """
    Work out the class from the file name (or its folder name):
      focal     -> 1  (name contains "_F_" or starts with "F_")
      non-focal -> 0  (name contains "_N_" or starts with "N_")
    """
    path = Path(path)
    for text in (path.name, path.parent.name):
        if re.search(r"(^|_)F(_|\.|$)", text, flags=re.IGNORECASE) or "focal" == text.lower():
            return 1
        if re.search(r"(^|_)N(_|\.|$)", text, flags=re.IGNORECASE) or "nonfocal" in text.lower().replace("-", "").replace("_", ""):
            return 0
    raise ValueError(f"Cannot tell if this file is focal or non-focal: {path}")


def parse_eeg_text(text, source="file"):
    """
    Turn the TEXT of one EEG file into two 1-D arrays: x (channel X) and y (channel Y).
    Used by load_eeg_file() below and by the dashboard (for uploaded files and
    files read straight out of the downloaded .zip archives).
    `source` is only used in error messages (e.g. the file name).
    """
    # Replace commas/semicolons with spaces, so any of these separators work
    text = text.replace(",", " ").replace(";", " ")
    lines = [line for line in text.splitlines() if line.strip()]  # skip empty lines
    data = np.loadtxt(lines, dtype=float, ndmin=2)

    if data.shape[1] != 2:
        raise ValueError(f"{source}: expected 2 columns (X and Y), got {data.shape[1]}")
    if data.shape[0] != EXPECTED_SAMPLES:
        print(f"  Warning: {source} has {data.shape[0]} samples, expected {EXPECTED_SAMPLES}")
    return data[:, 0], data[:, 1]


def load_eeg_file(path):
    """
    Read ONE file and return two 1-D arrays: x (channel X) and y (channel Y).
    Only this one file is in memory, which keeps RAM use tiny (~160 KB).
    """
    return parse_eeg_text(Path(path).read_text(), source=Path(path).name)
