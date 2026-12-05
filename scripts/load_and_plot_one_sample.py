"""
load_and_plot_one_sample.py
---------------------------
Step 1 of the EEG project: open ONE Bern-Barcelona EEG file, check its size,
and draw a picture of its two signals (X and Y).

What this script does, in plain words:
  1. You tell it where the file is (FILE_PATH below).
  2. It reads the numbers from the file into a table (an "array").
  3. It prints how big the table is, so we can check it is 10,240 rows x 2 columns.
  4. It makes a time axis in seconds (0 to 20 s).
  5. It plots channel X and channel Y one above the other, and saves the picture.

How to run it (in a terminal, VS Code or Jupyter):
    pip install numpy matplotlib
    python load_and_plot_one_sample.py
or give the file directly (this overrides FILE_PATH below):
    python load_and_plot_one_sample.py "C:/Users/you/Downloads/EEG_data/focal/Data_F_Ind0001.txt"
"""

# ---------------------------------------------------------------------------
# Imports: bring in the tools (libraries) we need.
# ---------------------------------------------------------------------------
import sys                        # sys.argv = words typed after the script name.
from pathlib import Path          # Path makes file paths work on Windows, Mac and Linux.
import numpy as np                # numpy = fast tables of numbers ("arrays").
import matplotlib.pyplot as plt   # matplotlib = drawing graphs.

# ---------------------------------------------------------------------------
# SETTINGS: the only part you normally need to change.
# ---------------------------------------------------------------------------

# Where is the EEG file? Change this to the real file on your laptop.
# CONFIRMED: the files are called "Data_F_Ind0001.txt" (focal) and
# "Data_N_Ind0001.txt" (non-focal). Unzip Data_F_50.zip into a "focal"
# folder and Data_N_50.zip into a "nonfocal" folder.
FILE_PATH = Path("data/focal/Data_F_Ind0001.txt")

# If you typed a file path after the script name, use that instead.
if len(sys.argv) > 1:
    FILE_PATH = Path(sys.argv[1])

# Facts about the dataset (from the dataset description):
SAMPLING_RATE_HZ = 512      # 512 numbers are recorded every second.
EXPECTED_SECONDS = 20       # Each file is 20 seconds long.
EXPECTED_SAMPLES = SAMPLING_RATE_HZ * EXPECTED_SECONDS   # 512 x 20 = 10,240 rows.
CHANNEL_NAMES = ["X", "Y"]  # The two columns in each file.


# ---------------------------------------------------------------------------
# Step 1: a small helper that reads one file.
# ---------------------------------------------------------------------------
def load_eeg_file(file_path):
    """Read one EEG text file and return a numpy array with 2 columns (X, Y)."""

    # Stop early with a clear message if the file is not where we expect.
    if not file_path.exists():
        raise FileNotFoundError(
            f"Could not find '{file_path}'. Check FILE_PATH at the top of the script."
        )

    # CONFIRMED FILE FORMAT: plain text, no header, one row per sample,
    # two numbers per row separated by a comma (with some spaces in front,
    # which numpy ignores), e.g. "  -23.584467,   22.621477".
    data = np.loadtxt(file_path, delimiter=",")

    return data


# ---------------------------------------------------------------------------
# Step 2: read the file.
# ---------------------------------------------------------------------------
eeg = load_eeg_file(FILE_PATH)

# ---------------------------------------------------------------------------
# Step 3: look at what we loaded.
# ---------------------------------------------------------------------------
# .shape tells us (number of rows, number of columns).
print("File:", FILE_PATH.name)
print("Shape (rows, columns):", eeg.shape)
print("Expected shape:       ", (EXPECTED_SAMPLES, len(CHANNEL_NAMES)))

# A friendly warning if the size is not what the dataset description says.
if eeg.shape != (EXPECTED_SAMPLES, len(CHANNEL_NAMES)):
    print("WARNING: the shape is different from what we expected. "
          "The file format guess may be wrong. Open the file in a text editor and check.")

# Split the table into its two columns.
# eeg[:, 0] means "all rows, column 0" (the first column).
channel_x = eeg[:, 0]
channel_y = eeg[:, 1]

# Print a few simple numbers for each channel, as a quick sanity check.
for name, signal in zip(CHANNEL_NAMES, [channel_x, channel_y]):
    print(f"Channel {name}: min={signal.min():.2f}, max={signal.max():.2f}, "
          f"mean={signal.mean():.2f}")

# Show the first 5 rows so you can compare them with the text file.
print("First 5 rows:")
print(eeg[:5])

# ---------------------------------------------------------------------------
# Step 4: build a time axis in seconds.
# ---------------------------------------------------------------------------
# Row number 0, 1, 2, ... divided by 512 gives the time of each sample in seconds.
# So row 512 is at 1.0 s, row 10,239 is at about 20 s.
time_seconds = np.arange(len(eeg)) / SAMPLING_RATE_HZ

# ---------------------------------------------------------------------------
# Step 5: plot both channels, one above the other.
# ---------------------------------------------------------------------------
# subplots(2, 1) = 2 rows of plots, 1 column. sharex=True = same time axis.
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

axes[0].plot(time_seconds, channel_x, linewidth=0.5)
axes[0].set_ylabel("Channel X\n(amplitude)")   # units not stated in the files

axes[1].plot(time_seconds, channel_y, linewidth=0.5, color="tab:orange")
axes[1].set_ylabel("Channel Y\n(amplitude)")
axes[1].set_xlabel("Time (seconds)")

fig.suptitle(f"Bern-Barcelona EEG sample: {FILE_PATH.name}")
fig.tight_layout()   # stops labels from overlapping

# Save the picture next to the script, then show it on screen.
output_image = Path(f"{FILE_PATH.stem}_plot.png")
fig.savefig(output_image, dpi=120)
print("Saved plot to:", output_image)

plt.show()
