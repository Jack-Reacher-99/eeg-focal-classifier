"""
app.py  -  "EEG Insight": the Streamlit dashboard of the project (step 5).

What it does, in simple words:
  * You choose ONE EEG recording: either one of the 1,500 TEST recordings (the ones the
    model never saw while learning) or a Bern-Barcelona .txt file you upload yourself.
  * It draws both channels (X and Y) of the signal.
  * It shows the model's answer ("focal" or "non-focal") and its probability.
  * It explains WHY with SHAP: which measurements pushed the answer towards focal or
    towards non-focal, written as plain sentences.
  * Other tabs show how well the model did on the test set, what it relies on overall
    (global SHAP importance), and an About page with the limitations.

How to run it (from the main folder of the repository, the one with this file in it):
    pip install -r requirements.txt
    streamlit run app.py
Your web browser opens at http://localhost:8501. Stop it with Ctrl+C in the terminal.

The repository includes 5 example recordings (folder sample_data/), so the waveform of those
5 is always shown, also in the online version.

Optional: to see the WAVEFORM of any other test recording, the dashboard needs the raw EEG files.
Type the folder that holds them in the sidebar (default: Downloads/EEG_data). It finds the
files there as plain .txt files OR inside the 10 downloaded .zip archives, so you do NOT
have to unzip anything. Without the raw files you still get the prediction and SHAP
explanation, because the 32 features of every test recording are saved in features.csv.

Memory use is small (about 400 MB including Streamlit itself), so it is fine on an 8 GB laptop.

IMPORTANT: research prototype for a university project. NOT a medical device. NOT a diagnosis.
"""

import os
import sys
import zipfile
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")                # draw plots in memory, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

# ----------------------------------------------------------------------------
# 0. Paths and the project's own helper code
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent             # the repository folder
RESULTS = ROOT / "results"
SAMPLE_DIR = ROOT / "sample_data"                  # 5 small example recordings shipped with the app
sys.path.insert(0, str(ROOT / "scripts"))          # so we can import our own scripts
from eeg_data import parse_eeg_text                 # noqa: E402  (reads one EEG file)
from eeg_features import FS, extract_channel_features  # noqa: E402  (the 16 features per channel)

# Where the raw EEG files might be (only needed for the waveform of test recordings).
# You can set the environment variable EEG_DATA_DIR, or just type it in the sidebar.
DEFAULT_DATA_DIR = os.environ.get("EEG_DATA_DIR", str(Path.home() / "Downloads" / "EEG_data"))

UNSURE_ZONE = (0.40, 0.60)   # probabilities in this range are shown as "uncertain"

# Colours used everywhere: red-ish = towards focal, blue = towards non-focal
FOCAL_COLOUR = "#d6604d"
NONFOCAL_COLOUR = "#4393c3"

# Plain-language meaning of each of the 16 features (the same for channel X and Y)
FEATURE_TEXT = {
    "mean": "average voltage",
    "std": "size of the swings (standard deviation)",
    "skewness": "lopsidedness of the signal (skewness)",
    "kurtosis": "sharp spikes / heavy tails (kurtosis)",
    "hjorth_activity": "signal power (Hjorth activity)",
    "hjorth_mobility": "average speed of change (Hjorth mobility)",
    "hjorth_complexity": "how much the wave shape changes (Hjorth complexity)",
    "power_delta": "slow-wave power, 0.5-4 Hz (delta)",
    "power_theta": "theta power, 4-8 Hz",
    "power_alpha": "alpha power, 8-13 Hz",
    "power_beta": "beta power, 13-30 Hz",
    "power_gamma": "fast-wave power, 30-100 Hz (gamma)",
    "dominant_freq": "strongest frequency (dominant frequency)",
    "spectral_entropy": "how spread out the frequencies are (spectral entropy)",
    "sample_entropy": "how irregular / unpredictable the signal is (sample entropy)",
    "permutation_entropy": "variety of up-and-down patterns (permutation entropy)",
}

DISCLAIMER = (
    "**Research prototype, not a diagnostic tool.** This dashboard is part of a university "
    "project. It must not be used to diagnose, treat or make decisions about any person. "
    "*Non-focal* does **not** mean healthy: every recording comes from a person with epilepsy. "
    "The model learned from only **5 patients**, so it may not work on anyone else's EEG."
)


def plain_name(feature):
    """'X_sample_entropy' -> 'Channel X: how irregular / unpredictable the signal is (sample entropy)'."""
    channel, base = feature[0], feature[2:]
    return f"Channel {channel}: {FEATURE_TEXT.get(base, base)}"


def to_prob(log_odds):
    """Turn the model's raw score (log-odds) into a probability of 'focal' (0 to 1)."""
    return 1.0 / (1.0 + np.exp(-log_odds))


# ----------------------------------------------------------------------------
# 1. Loading things ONCE (Streamlit re-runs this file after every click, so we
#    cache the slow parts: they are loaded the first time and then reused)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    """The saved model file is a small dictionary: the model, its name and the feature order."""
    saved = joblib.load(RESULTS / "models" / "best_model.joblib")
    pipeline = saved["model"]
    tree_model = pipeline.named_steps["model"]          # the Gradient Boosting model inside
    explainer = shap.TreeExplainer(tree_model)          # exact, fast SHAP for tree models
    return pipeline, explainer, saved["features"], saved["name"]


@st.cache_data
def load_features():
    """32 features of all 7,500 recordings + whether each is in the dev (training) or test set."""
    return pd.read_csv(RESULTS / "full" / "features.csv")


@st.cache_data
def load_csv(relative_path):
    return pd.read_csv(RESULTS / relative_path)


@st.cache_data(show_spinner="Looking for raw EEG files in that folder...")
def index_raw_files(folder):
    """
    Build a small lookup table {file name: where to find it} for the raw EEG files in `folder`.
    It looks at loose Data_F_/Data_N_ .txt files AND inside .zip archives (it only reads the
    list of names inside each zip, which is fast and uses almost no memory).
    """
    folder = Path(folder).expanduser()
    where = {}
    if not folder.is_dir():
        return where
    for zip_path in folder.rglob("*.zip"):
        try:
            with zipfile.ZipFile(zip_path) as zf:
                for inner in zf.namelist():
                    name = Path(inner).name
                    if name.startswith(("Data_F_Ind", "Data_N_Ind")) and name.endswith(".txt"):
                        where.setdefault(name, ("zip", str(zip_path), inner))
        except zipfile.BadZipFile:
            continue                                   # skip broken / half-downloaded zips
    for txt in folder.rglob("Data_[FN]_Ind*.txt"):
        where[txt.name] = ("txt", str(txt), None)      # a loose file wins over a zipped one
    return where


def read_raw_text(location):
    """Return the text of one raw EEG file, from a loose .txt or from inside a .zip."""
    kind, path, inner = location
    if kind == "txt":
        return Path(path).read_text()
    with zipfile.ZipFile(path) as zf:
        return zf.read(inner).decode("utf-8", errors="replace")


@st.cache_data(show_spinner="Computing the 32 features (a few seconds)...")
def features_from_signal(x, y):
    """Same 32 features as in training: 16 for channel X + 16 for channel Y."""
    row = {}
    row.update(extract_channel_features(x, "X_"))
    row.update(extract_channel_features(y, "Y_"))
    return row


# ----------------------------------------------------------------------------
# 2. Small drawing helpers (matplotlib figures shown with st.pyplot)
# ----------------------------------------------------------------------------
def plot_signal(x, y, start_s, end_s):
    """Draw channel X and channel Y between start_s and end_s seconds."""
    t = np.arange(len(x)) / FS                          # time of each sample in seconds
    keep = (t >= start_s) & (t <= end_s)
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True)
    for ax, values, name in zip(axes, (x, y), ("Channel X", "Channel Y")):
        ax.plot(t[keep], values[keep], lw=0.6, color="#333333")
        ax.set_ylabel(f"{name}\n(µV)")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time (seconds)")
    fig.tight_layout()
    return fig


def plot_pushes(shap_row, feature_names, n=10):
    """Horizontal bars: the n strongest pushes. Right (red) = towards focal, left (blue) = towards non-focal."""
    order = np.argsort(-np.abs(shap_row))[:n][::-1]     # biggest at the top
    values = shap_row[order]
    labels = [feature_names[i].replace("_", " ", 1) for i in order]
    colours = [FOCAL_COLOUR if v > 0 else NONFOCAL_COLOUR for v in values]
    fig, ax = plt.subplots(figsize=(8, 0.42 * n + 1))
    ax.barh(labels, values, color=colours)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("← towards non-focal          push (log-odds)          towards focal →")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_group_shares(groups):
    fig, ax = plt.subplots(figsize=(7, 3))
    g = groups.sort_values("share_percent")
    ax.barh(g["group"], g["share_percent"], color="#5a7fa8")
    for i, v in enumerate(g["share_percent"]):
        ax.text(v + 0.5, i, f"{v:.0f}%", va="center")
    ax.set_xlabel("Share of the model's total reliance (%)")
    ax.set_xlim(0, g["share_percent"].max() * 1.2)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# 3. Turning SHAP numbers into sentences
# ----------------------------------------------------------------------------
def strength_word(value):
    size = abs(value)
    if size >= 1.0:
        return "strongly"
    if size >= 0.3:
        return "moderately"
    return "slightly"


def explain_in_words(features_row, shap_row, feature_names, reference, n=5):
    """
    One sentence for each of the n strongest pushes, e.g.
    "Channel X: how irregular the signal is = 0.40, LOWER than 82% of the training
     recordings. This strongly pushed the answer towards FOCAL."
    `reference` = the 6,000 training recordings, used to say whether a value is low or high.
    """
    sentences = []
    for i in np.argsort(-np.abs(shap_row))[:n]:
        name = feature_names[i]
        value = float(features_row[name])
        # Where does this value sit among the training recordings? (0 = lowest, 1 = highest)
        # Ties (many recordings with exactly the same value) count as half below, half above.
        ref = reference[name]
        position = float((ref < value).mean() + 0.5 * (ref == value).mean())
        if position >= 0.65:
            where = f"**higher** than about {position:.0%} of the training recordings"
        elif position <= 0.35:
            where = f"**lower** than about {1 - position:.0%} of the training recordings"
        else:
            where = "a **typical** value (near the middle of the training recordings)"
        towards = "**focal**" if shap_row[i] > 0 else "**non-focal**"
        sentences.append(
            f"- {plain_name(name)} = {value:.3g}, {where}. "
            f"This {strength_word(shap_row[i])} pushed the answer towards {towards} "
            f"({shap_row[i]:+.2f})."
        )
    return "\n".join(sentences)


# ----------------------------------------------------------------------------
# 4. The page
# ----------------------------------------------------------------------------
st.set_page_config(page_title="EEG Insight", page_icon="🧠", layout="wide")

pipeline, explainer, FEATURES, MODEL_NAME = load_model()
all_rows = load_features()
dev_rows = all_rows[all_rows["split"] == "dev"]
test_rows = all_rows[all_rows["split"] == "test"].reset_index(drop=True)
BASE_LOG_ODDS = float(np.ravel(explainer.expected_value)[0])   # the model's "average" starting score

st.title("🧠 EEG Insight")
st.caption("Explainable AI for focal vs non-focal intracranial EEG (Bern-Barcelona database) · "
           "final year project prototype")
st.warning(DISCLAIMER, icon="⚠️")

# ---- Sidebar -----------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    data_dir = st.text_input(
        "Folder with the raw EEG files (optional)",
        value=DEFAULT_DATA_DIR,
        help="Only used to draw the waveform of a TEST recording. Loose .txt files and the "
             "downloaded .zip archives both work. Uploaded files never need this.",
    )
    user_files = index_raw_files(data_dir)
    # The 5 bundled examples are always available; files in your own folder are added on top.
    raw_index = {**index_raw_files(str(SAMPLE_DIR)), **user_files}
    if user_files:
        st.success(f"Found {len(user_files):,} raw EEG files.")
    else:
        st.info("No raw EEG files found there, so waveforms are shown only for the 5 "
                "example recordings. Predictions and explanations work for all of them.")
    st.divider()
    st.markdown(f"**Model:** {MODEL_NAME}  \n**Trained on:** {len(dev_rows):,} recordings  \n"
                f"**Tested on:** {len(test_rows):,} unseen recordings")

tab_analyse, tab_results, tab_global, tab_about = st.tabs(
    ["🔍 Analyse a recording", "📊 Model results", "🧩 What the model relies on", "ℹ️ About"]
)

# ============================================================================
# TAB 1: analyse ONE recording
# ============================================================================
with tab_analyse:
    source = st.radio("Which recording?", ["Pick a test recording", "Upload a .txt file"],
                      horizontal=True)

    x = y = None              # the raw signal (if we have it)
    features_row = None       # the 32 features (pandas Series)
    true_label = None         # known for Bern-Barcelona files
    file_name = None
    note = None               # extra warning shown next to the result

    if source == "Pick a test recording":
        # Some interesting examples first (chosen in explain_shap.py), then filters for the rest
        # The 5 example recordings in sample_data/ (their raw files are included, so
        # their waveform is always shown)
        examples = pd.read_csv(SAMPLE_DIR / "examples.csv")
        col1, col2 = st.columns([1, 2])
        with col1:
            show = st.selectbox("Show", ["Interesting examples", "All test recordings",
                                         "Only focal", "Only non-focal"])
        if show == "Interesting examples":
            options = list(examples["file"])
            labels = {f: f"{f} — {d}" for f, d in zip(examples["file"], examples["description"])}
        else:
            subset = test_rows
            if show == "Only focal":
                subset = test_rows[test_rows["label"] == 1]
            elif show == "Only non-focal":
                subset = test_rows[test_rows["label"] == 0]
            options = list(subset["file"])
            labels = {f: f for f in options}
        with col2:
            file_name = st.selectbox(f"Recording ({len(options):,} to choose from, type to search)",
                                     options, format_func=lambda f: labels[f])

        row = test_rows[test_rows["file"] == file_name].iloc[0]
        features_row = row[FEATURES]
        true_label = int(row["label"])
        if file_name in raw_index:
            x, y = parse_eeg_text(read_raw_text(raw_index[file_name]), source=file_name)

    else:
        uploaded = st.file_uploader(
            "Upload ONE Bern-Barcelona style file: 10,240 lines, two numbers per line (X, Y), "
            "sampled at 512 Hz.", type=["txt"])
        if uploaded is None:
            st.info("Waiting for a file. Tip: any Data_F_IndNNNN.txt or Data_N_IndNNNN.txt "
                    "from the database works. No file at hand? Download an example below, "
                    "then upload it.")
            for example in sorted(SAMPLE_DIR.glob("Data_*.txt")):
                st.download_button(f"Download {example.name}", example.read_bytes(),
                                   file_name=example.name, mime="text/plain")
        else:
            file_name = uploaded.name
            try:
                x, y = parse_eeg_text(uploaded.getvalue().decode("utf-8", errors="replace"),
                                      source=file_name)
            except ValueError as error:
                st.error(f"Could not read this file: {error}")
                x = y = None
            if x is not None:
                if len(x) != 10240:
                    st.warning(f"This file has {len(x):,} samples instead of 10,240 (20 s at 512 Hz). "
                               "The model was only trained on 20-second recordings, so treat the "
                               "result with extra caution.")
                features_row = pd.Series(features_from_signal(x, y))[FEATURES]
                # Is this a known Bern-Barcelona file? Then we know its true class and its split.
                known = all_rows[all_rows["file"] == file_name]
                if len(known):
                    true_label = int(known.iloc[0]["label"])
                    if known.iloc[0]["split"] == "dev":
                        note = ("This recording was in the **training** data, so the model has "
                                "seen it before. The result will look better than it really is. "
                                "Use a test recording for an honest check.")

    if features_row is not None:
        # ---- 1. The signal --------------------------------------------------
        st.subheader(f"1. The signal: {file_name}")
        if x is not None:
            start_s, end_s = st.slider("Time window to show (seconds)", 0.0, len(x) / FS,
                                       (0.0, min(5.0, len(x) / FS)), step=0.5)
            st.pyplot(plot_signal(x, y, start_s, end_s), clear_figure=True)
            st.caption("Two intracranial EEG channels (X and Y) recorded at 512 samples per "
                       "second. Drag the slider to see all 20 seconds. The two channels come "
                       "from neighbouring electrodes, so they often look very alike.")
        else:
            st.info("The waveform is not shown because the raw file was not found in the "
                    "folder set in the sidebar. The result below uses the saved features.")

        # ---- 2. The model's answer -----------------------------------------
        table = pd.DataFrame([features_row.astype(float)])[FEATURES]
        prob_focal = float(pipeline.predict_proba(table)[0, 1])   # column 1 = focal
        answer = "focal" if prob_focal >= 0.5 else "non-focal"
        st.subheader("2. The model's answer")
        c1, c2, c3 = st.columns(3)
        c1.metric("Model output", answer.upper())
        c2.metric("Probability of focal", f"{prob_focal:.0%}")
        if true_label is not None:
            truth = "focal" if true_label == 1 else "non-focal"
            c3.metric("True class (from the database)", truth.upper(),
                      "model correct" if truth == answer else "model wrong",
                      delta_color="normal" if truth == answer else "inverse")
        st.progress(prob_focal, text=f"0% = certainly non-focal · 100% = certainly focal "
                                     f"(this recording: {prob_focal:.0%})")
        if UNSURE_ZONE[0] <= prob_focal <= UNSURE_ZONE[1]:
            st.info("The probability is close to 50%: the model is **uncertain** about this one.")
        if note:
            st.warning(note)
        st.caption("Focal = the signal looks like it comes from the brain area where the "
                   "seizures start. This is a pattern-matching guess, not a diagnosis.")

        # ---- 3. Why? (local SHAP) ------------------------------------------
        st.subheader("3. Why did the model say this?")
        shap_row = explainer.shap_values(table)[0]             # 32 pushes, in log-odds
        final_log_odds = BASE_LOG_ODDS + shap_row.sum()
        st.markdown(
            f"The model starts from its **average answer: {to_prob(BASE_LOG_ODDS):.0%} focal**. "
            f"Each of the 32 measurements then pushes the score up (towards focal) or down "
            f"(towards non-focal). All pushes together give **{to_prob(final_log_odds):.0%} focal**."
        )
        left, right = st.columns([3, 2])
        with left:
            st.pyplot(plot_pushes(shap_row, FEATURES), clear_figure=True)
        with right:
            st.markdown("**The 5 strongest reasons, in words:**")
            st.markdown(explain_in_words(features_row, shap_row, FEATURES, dev_rows))
        with st.expander("Show all 32 measurements and their pushes"):
            detail = pd.DataFrame({
                "feature": FEATURES,
                "meaning": [plain_name(f) for f in FEATURES],
                "value": features_row.astype(float).values,
                "push (log-odds)": shap_row.round(3),
                "towards": ["focal" if v > 0 else "non-focal" for v in shap_row],
            }).sort_values("push (log-odds)", key=np.abs, ascending=False)
            st.dataframe(detail, hide_index=True, width="stretch")
            st.caption("Pushes are in log-odds, the model's internal score. 0 = 50%, "
                       "+1 roughly turns 50% into 73%, -1 turns 50% into 27%.")
        st.caption("Correlation, not cause: SHAP shows what the MODEL used, not what causes "
                   "epilepsy. Several features measure similar things (e.g. entropy and slow "
                   "waves), so they can share the credit.")

# ============================================================================
# TAB 2: how good is the model? (numbers saved by train_models.py)
# ============================================================================
with tab_results:
    test_results = load_csv("models/test_results.csv")
    best = test_results.iloc[0]
    st.subheader(f"How well {MODEL_NAME} did on {len(test_rows):,} unseen test recordings")
    c = st.columns(5)
    c[0].metric("Accuracy", f"{best['accuracy']:.1%}")
    c[1].metric("Recall (focal found)", f"{best['recall']:.1%}")
    c[2].metric("Specificity (non-focal found)", f"{best['specificity']:.1%}")
    c[3].metric("Macro F1", f"{best['f1_macro']:.3f}")
    c[4].metric("ROC-AUC", f"{best['roc_auc']:.3f}")
    st.markdown(
        f"Out of 750 focal test recordings, the model found **{int(best['TP'])}** and missed "
        f"**{int(best['FN'])}**. Out of 750 non-focal ones, it wrongly called **{int(best['FP'])}** "
        f"focal. A model that always guesses one class (Dummy) scores F1 0.333."
    )
    left, right = st.columns(2)
    left.image(str(RESULTS / "models" / "confusion_matrix_Gradient_Boosting.png"),
               caption="Confusion matrix (test set)")
    right.image(str(RESULTS / "models" / "roc_curves_test.png"), caption="ROC curves of all models (test set)")
    st.markdown("**All models compared on the same test set:**")
    st.dataframe(test_results.drop(columns=["TN", "FP", "FN", "TP"]), hide_index=True,
                 width="stretch")
    st.image(str(RESULTS / "models" / "cv_comparison.png"),
             caption="5-fold cross-validation on the training data (used to choose the model)")
    st.caption("Caution: the test recordings come from the same 5 patients as the training "
               "recordings, so these scores are probably higher than on a new patient.")

# ============================================================================
# TAB 3: global SHAP (what the model relies on overall)
# ============================================================================
with tab_global:
    st.subheader("What the model relies on, over all 1,500 test recordings")
    st.markdown("Each bar is the average size of a feature's push (mean |SHAP|), turned into a "
                "share of the total. Bigger = the model leans on it more.")
    groups = load_csv("shap/shap_importance_groups.csv")
    importance = load_csv("shap/shap_importance.csv")
    left, right = st.columns([1, 1])
    with left:
        st.markdown("**By feature group**")
        st.pyplot(plot_group_shares(groups), clear_figure=True)
    with right:
        st.markdown("**By channel**")
        by_channel = importance.groupby("channel")["share_percent"].sum()
        for ch, share in by_channel.items():
            st.metric(f"Channel {ch}", f"{share:.0f}%")

    st.markdown("**Top 10 features, in plain words**")
    top = importance.head(10).copy()
    top["meaning"] = top["feature"].map(plain_name)
    # direction_corr < 0 means: LOW values of this feature push towards focal
    top["higher value means"] = np.where(top["direction_corr"] > 0.1, "more focal",
                                np.where(top["direction_corr"] < -0.1, "more non-focal", "mixed"))
    top["share (%)"] = top["share_percent"].round(1)
    st.dataframe(top[["feature", "meaning", "share (%)", "higher value means"]],
                 hide_index=True, width="stretch")
    st.info("In short: focal recordings tend to be **more regular** (low sample entropy), with "
            "**less beta** and **more gamma** power. That is what the model has learned from "
            "these 5 patients; it is not a medical rule.")
    with st.expander("Detailed SHAP plots"):
        st.image(str(RESULTS / "shap" / "shap_beeswarm.png"),
                 caption="Beeswarm: one dot per recording. Red = high value, blue = low value. "
                         "Dots on the right pushed towards focal.")
        st.image(str(RESULTS / "shap" / "shap_dependence_top4.png"),
                 caption="Dependence plots of the 4 most important features.")

# ============================================================================
# TAB 4: About
# ============================================================================
with tab_about:
    st.subheader("About this prototype")
    st.error(DISCLAIMER, icon="⚠️")
    st.markdown("""
**What it is.** A final year university project (6DATA007C): *Explainable AI-based classification
of focal and non-focal EEG signals for a user-oriented decision support interface.*

**The data.** Bern-Barcelona EEG database: 3,750 focal + 3,750 non-focal pairs of intracranial
EEG channels, 20 s each at 512 Hz, from **5 patients** with drug-resistant focal epilepsy
(Andrzejak, Schindler & Rummel, *Phys. Rev. E* 86, 046206, 2012; licence CC BY 4.0).

**How it works.** 32 measurements (16 per channel: statistics, Hjorth, band powers, spectral
shape, entropies) go into a Gradient Boosting model. SHAP explains each answer.

**Limitations.**
- Only 5 patients, and no patient IDs: training and test recordings come from the same people,
  so the scores are likely optimistic for a new person.
- *Focal* vs *non-focal* only says whether a signal looks like it was recorded at the seizure
  onset zone. It is **not** seizure detection and does **not** say whether someone has epilepsy.
- Non-focal does not mean healthy.
- Intracranial EEG (electrodes inside the head) is very different from normal scalp EEG.
  Scalp EEG files will give meaningless results.
- SHAP explains the model, not the brain.
""")
    st.subheader("About epilepsy (general information, not from this model)")
    st.markdown("""
According to the [World Health Organization](https://www.who.int/news-room/fact-sheets/detail/epilepsy):
- Epilepsy is a chronic, non-communicable disease of the brain that affects around
  **50 million people** worldwide.
- Up to **70%** of people with epilepsy could live seizure-free if properly diagnosed and treated.

If you are worried about seizures, talk to a doctor. This tool cannot help with that.
""")
