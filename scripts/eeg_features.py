"""
eeg_features.py
===============
All the feature (measurement) functions for ONE EEG signal (one channel).

Each function takes a 1-D numpy array (e.g. the X column of a file)
and returns numbers that describe the signal.

You do not run this file directly. The other scripts import it:
    from eeg_features import extract_channel_features

Feature groups (from the project plan in CLAUDE.md):
  1. Statistical : mean, std, skewness, kurtosis
                   (variance and RMS were dropped: they copied
                    Hjorth activity and std)
  2. Hjorth      : activity, mobility, complexity
  3. Frequency   : delta/theta/alpha/beta/gamma band power,
                   dominant frequency, spectral entropy
  4. Nonlinear   : sample entropy, permutation entropy

That gives 16 numbers per channel, so 32 per file (X + Y).
"""

import math

import numpy as np
from scipy import signal as sp_signal   # for Welch power spectrum
from scipy import stats                 # for skewness and kurtosis
from scipy.spatial import cKDTree       # fast neighbour counting for sample entropy

# ---------------------------------------------------------------------------
# Settings you might want to change later (all in one place)
# ---------------------------------------------------------------------------
FS = 512  # sampling frequency in Hz (Bern-Barcelona = 512 samples per second)

# Frequency bands in Hz: (low, high)
# GUESS: the gamma upper limit of 100 Hz is my choice. Ask your supervisor
# if they prefer another value (some papers use 30-45 Hz or 30-150 Hz).
BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 100),
}

# Welch window length: 1024 samples = 2 seconds -> 0.5 Hz frequency resolution
WELCH_NPERSEG = 1024

# Entropy settings (common textbook values, also a choice you can justify/tune)
SAMPEN_M = 2          # pattern length for sample entropy
SAMPEN_R_FACTOR = 0.2 # tolerance r = 0.2 * standard deviation of the signal
PERMEN_ORDER = 3      # pattern length for permutation entropy
PERMEN_DELAY = 1      # gap between samples in a pattern

# Area-under-curve function. Its name changed in numpy 2.0
# (trapz -> trapezoid), so use whichever your numpy has.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


# ---------------------------------------------------------------------------
# 1. Statistical features
# ---------------------------------------------------------------------------
def statistical_features(x):
    """Basic statistics that describe the shape and size of the signal."""
    return {
        "mean": np.mean(x),                    # average value
        "std": np.std(x),                      # how spread out the values are
        # REMOVED on purpose (they were copies of other features):
        #   variance = exactly the same number as Hjorth activity (below)
        #   RMS      = almost the same as std, because the mean is ~0
        "skewness": stats.skew(x),             # is the signal lopsided?
        "kurtosis": stats.kurtosis(x),         # are there sharp spikes? (0 = normal)
    }


# ---------------------------------------------------------------------------
# 2. Hjorth parameters
# ---------------------------------------------------------------------------
def hjorth_features(x):
    """
    Hjorth parameters (Hjorth, 1970):
      activity   = variance of the signal (its power)
      mobility   = sqrt(var(dx) / var(x))  -> roughly the "mean frequency"
      complexity = mobility(dx) / mobility(x) -> how much the shape changes
    dx = first difference (slope), ddx = second difference.
    """
    dx = np.diff(x)
    ddx = np.diff(dx)
    var_x, var_dx, var_ddx = np.var(x), np.var(dx), np.var(ddx)

    activity = var_x
    mobility = np.sqrt(var_dx / var_x)
    complexity = np.sqrt(var_ddx / var_dx) / mobility
    return {
        "hjorth_activity": activity,
        "hjorth_mobility": mobility,
        "hjorth_complexity": complexity,
    }


# ---------------------------------------------------------------------------
# 3. Frequency features (Welch power spectral density)
# ---------------------------------------------------------------------------
def frequency_features(x, fs=FS):
    """
    Welch's method splits the signal into overlapping windows, computes the
    spectrum of each one, and averages them. The result (PSD) tells us how
    much power the signal has at each frequency.
    """
    freqs, psd = sp_signal.welch(x, fs=fs, nperseg=WELCH_NPERSEG)

    feats = {}
    # Band power = area under the PSD curve between the band edges
    for name, (low, high) in BANDS.items():
        mask = (freqs >= low) & (freqs < high)
        feats[f"power_{name}"] = _trapezoid(psd[mask], freqs[mask])

    # Dominant frequency = the frequency with the highest power
    feats["dominant_freq"] = freqs[np.argmax(psd)]

    # Spectral entropy: treat the PSD like a probability distribution.
    # Low value = power is concentrated in a few frequencies (very regular).
    # High value = power is spread out (more noise-like).
    p = psd / np.sum(psd)
    p = p[p > 0]  # avoid log(0)
    feats["spectral_entropy"] = -np.sum(p * np.log2(p)) / np.log2(len(psd))  # 0..1
    return feats


# ---------------------------------------------------------------------------
# 4. Nonlinear (entropy) features
# ---------------------------------------------------------------------------
def _embed(x, m, delay=1):
    """Cut the signal into overlapping short patterns of length m.
    Returns a 2-D array: one row per pattern."""
    n = len(x) - (m - 1) * delay
    return np.array([x[i * delay: i * delay + n] for i in range(m)]).T


def sample_entropy(x, m=SAMPEN_M, r_factor=SAMPEN_R_FACTOR):
    """
    Sample entropy (Richman & Moorman, 2000).
    Idea: if two short patterns of length m look alike (within tolerance r),
    do they still look alike when we add one more point (length m+1)?
      - Low value  -> signal is regular / predictable
      - High value -> signal is irregular / complex
    We use a KD-tree to count similar pairs quickly, so it works on all
    10,240 samples without running out of memory.
    """
    x = np.asarray(x, dtype=float)
    r = r_factor * np.std(x)
    n_templates = len(x) - m  # same number of patterns for m and m+1

    def count_similar_pairs(length):
        patterns = _embed(x, length)[:n_templates]
        tree = cKDTree(patterns)
        # p=inf -> Chebyshev distance (largest single difference), the standard choice.
        # count_neighbors counts every pattern with itself too, so subtract those,
        # then divide by 2 because each pair is counted twice.
        total = tree.count_neighbors(tree, r, p=np.inf)
        return (total - n_templates) / 2

    B = count_similar_pairs(m)       # similar pairs of length m
    A = count_similar_pairs(m + 1)   # similar pairs of length m+1
    if A == 0 or B == 0:
        return np.nan  # not enough matches to compute a value
    return -np.log(A / B)


def permutation_entropy(x, order=PERMEN_ORDER, delay=PERMEN_DELAY):
    """
    Permutation entropy (Bandt & Pompe, 2002).
    Idea: look at every short pattern of `order` points and record only the
    ORDER of the values (e.g. up-up, up-down, ...). Then measure how evenly
    these ordinal patterns are used. Result is scaled to 0..1.
      - Near 0 -> very repetitive
      - Near 1 -> all patterns equally likely (random-looking)
    """
    patterns = _embed(np.asarray(x, dtype=float), order, delay)
    ranks = np.argsort(patterns, axis=1)            # ordinal pattern of each row
    # Turn each ordinal pattern into one integer so we can count them
    codes = np.sum(ranks * (order ** np.arange(order)), axis=1)
    _, counts = np.unique(codes, return_counts=True)
    p = counts / counts.sum()
    return -np.sum(p * np.log2(p)) / np.log2(math.factorial(order))


# ---------------------------------------------------------------------------
# Put it all together for ONE channel
# ---------------------------------------------------------------------------
def extract_channel_features(x, prefix):
    """
    Compute all 16 features for one channel.
    `prefix` is added to every name, e.g. "X_" -> "X_mean", "X_power_alpha".
    """
    x = np.asarray(x, dtype=float)
    feats = {}
    feats.update(statistical_features(x))
    feats.update(hjorth_features(x))
    feats.update(frequency_features(x))
    feats["sample_entropy"] = sample_entropy(x)
    feats["permutation_entropy"] = permutation_entropy(x)
    return {f"{prefix}{name}": float(value) for name, value in feats.items()}
