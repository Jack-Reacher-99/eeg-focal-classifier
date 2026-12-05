"""
app.py  -  "EEG Insight": the Streamlit dashboard of the project (step 5).

What it does, in simple words:
  * You choose ONE EEG recording: one of 5 ready-made examples, any of the 1,500 TEST
    recordings (the ones the model never saw while learning), or a Bern-Barcelona .txt
    file you upload yourself.
  * It shows the model's answer ("focal" or "non-focal") with its probability, as a
    coloured card and a scale from blue (non-focal) to red (focal).
  * It draws both channels (X and Y) as an interactive chart you can zoom and hover.
  * It explains WHY with SHAP: which measurements pushed the answer towards focal or
    towards non-focal, as a chart and as short plain-language cards.
  * Other tabs show how well the model did on the test set, what it relies on overall
    (global SHAP importance), and an About page with the limitations.

The files that belong to the dashboard:
    app.py                     this file: the page itself (what is shown, in which order)
    dashboard/charts.py        the interactive Plotly charts
    dashboard/style.css        the look (banner, cards, badges, pill-shaped tabs)
    .streamlit/config.toml     the theme colours and a few settings
    sample_data/               5 example recordings (so waveforms also show online)

How to run it (from the main folder of the repository, the one with this file in it):
    pip install -r requirements.txt
    streamlit run app.py
Your web browser opens at http://localhost:8501. Stop it with Ctrl+C in the terminal.

Optional: to see the WAVEFORM of any test recording (not just the 5 examples), open the
sidebar (the » arrow, top left) and type the folder that holds the raw EEG files
(default: Downloads/EEG_data). Loose .txt files and the downloaded .zip archives both work,
so you do NOT have to unzip anything. Without them you still get the prediction and the
explanation, because the 32 features of every test recording are saved in features.csv.

Memory use is small (about 400 MB including Streamlit itself), fine on an 8 GB laptop.

IMPORTANT: research prototype for a university project. NOT a medical device. NOT a diagnosis.
"""

import html
import os
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

# ----------------------------------------------------------------------------
# 0. Paths, our own helper code, and fixed texts
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent             # the repository folder
RESULTS = ROOT / "results"
SAMPLE_DIR = ROOT / "sample_data"                  # 5 small example recordings shipped with the app
sys.path.insert(0, str(ROOT / "scripts"))          # so we can import our own scripts
from eeg_data import parse_eeg_text                 # noqa: E402  (reads one EEG file)
from eeg_features import FS, extract_channel_features  # noqa: E402  (the 16 features per channel)
from dashboard.charts import (confusion_chart, group_chart, model_comparison_chart,  # noqa: E402
                              pushes_chart, signal_chart)

# Where the raw EEG files might be (only needed for the waveform of test recordings).
# You can set the environment variable EEG_DATA_DIR, or type it in the sidebar.
DEFAULT_DATA_DIR = os.environ.get("EEG_DATA_DIR", str(Path.home() / "Downloads" / "EEG_data"))

# Plain-language meaning of each of the 16 features (the same for channel X and Y).
# (short name, longer explanation)
FEATURE_TEXT = {
    "mean": ("Average voltage", "the average level of the signal"),
    "std": ("Size of the swings", "standard deviation: how far the signal moves up and down"),
    "skewness": ("Lopsidedness", "skewness: are the swings bigger on one side?"),
    "kurtosis": ("Sharp spikes", "kurtosis: how often there are sudden, extreme values"),
    "hjorth_activity": ("Signal power", "Hjorth activity: the overall energy of the signal"),
    "hjorth_mobility": ("Speed of change", "Hjorth mobility: roughly the average frequency"),
    "hjorth_complexity": ("Shape changes", "Hjorth complexity: how much the wave shape varies"),
    "power_delta": ("Slow waves (delta)", "power at 0.5-4 Hz"),
    "power_theta": ("Theta waves", "power at 4-8 Hz"),
    "power_alpha": ("Alpha waves", "power at 8-13 Hz"),
    "power_beta": ("Beta waves", "power at 13-30 Hz"),
    "power_gamma": ("Fast waves (gamma)", "power at 30-100 Hz"),
    "dominant_freq": ("Strongest frequency", "the frequency with the most power"),
    "spectral_entropy": ("Frequency spread", "spectral entropy: is power spread over many frequencies?"),
    "sample_entropy": ("Irregularity", "sample entropy: how unpredictable the signal is"),
    "permutation_entropy": ("Pattern variety", "permutation entropy: variety of up-and-down patterns"),
}

GLOSSARY = """
**Focal**: the signal was recorded where the person's seizures start (the seizure onset zone).

**Non-focal**: recorded from other areas. Every recording here is from a person with epilepsy,
so non-focal does **not** mean healthy.

**Probability of focal**: how sure the model is that the recording is focal (50% = no idea).

**Feature**: one measurement of the signal, such as its irregularity or the power of fast waves.
The model uses 32 of them (16 per channel).

**SHAP push**: how much one feature moved the model's answer towards focal (+) or non-focal (-).
All pushes added to the model's average answer give its final answer.

**Test recording**: one of the 1,500 recordings kept aside and never used for training.
"""


def short_name(feature):
    """'X_sample_entropy' -> 'Irregularity · X'."""
    return f"{FEATURE_TEXT.get(feature[2:], (feature[2:],))[0]} · {feature[0]}"


def long_name(feature):
    """'X_sample_entropy' -> 'Irregularity (channel X)'."""
    return f"{FEATURE_TEXT.get(feature[2:], (feature[2:],))[0]} (channel {feature[0]})"


def to_prob(log_odds):
    """Turn the model's raw score (log-odds) into a probability of 'focal' (0 to 1)."""
    return 1.0 / (1.0 + np.exp(-log_odds))


def certainty(prob_focal):
    """Describe in words how far the probability is from 50%: (word, badge style)."""
    distance = abs(prob_focal - 0.5)
    if distance >= 0.40:
        return "very confident", "ok"
    if distance >= 0.25:
        return "fairly confident", "ok"
    if distance >= 0.10:
        return "leaning, not sure", "mid"
    return "uncertain", "mid"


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
# 2. Turning SHAP numbers into short "reason cards"
# ----------------------------------------------------------------------------
def strength_word(value):
    size = abs(value)
    if size >= 1.0:
        return "strong"
    if size >= 0.3:
        return "moderate"
    return "small"


def reason_cards(features_row, shap_row, feature_names, reference, n=5):
    """
    HTML for one card per strongest push, e.g.
      Irregularity (channel X)              strong push → focal
      Value 0.26: lower than about 74% of the training recordings.
    `reference` = the 6,000 training recordings, used to say whether a value is low or high.
    """
    cards = []
    for i in np.argsort(-np.abs(shap_row))[:n]:
        name = feature_names[i]
        value = float(features_row[name])
        # Where does this value sit among the training recordings? (0 = lowest, 1 = highest)
        # Ties (many recordings with exactly the same value) count as half below, half above.
        ref = reference[name]
        position = float((ref < value).mean() + 0.5 * (ref == value).mean())
        if position >= 0.65:
            where = f"higher than about {position:.0%} of the training recordings"
        elif position <= 0.35:
            where = f"lower than about {1 - position:.0%} of the training recordings"
        else:
            where = "a typical value (near the middle of the training recordings)"
        up = shap_row[i] > 0
        direction = "up" if up else "down"
        towards = "focal" if up else "non-focal"
        explanation = FEATURE_TEXT.get(name[2:], ("", ""))[1]
        cards.append(
            f'<div class="reason {direction}">'
            f'<div class="head">{html.escape(long_name(name))} '
            f'<span class="dir {direction}">· {strength_word(shap_row[i])} push → {towards}</span></div>'
            f'Value {value:.3g}: {where}.<br><span class="muted">{html.escape(explanation)}</span>'
            f"</div>"
        )
    return "".join(cards)


# ----------------------------------------------------------------------------
# 3. The page
# ----------------------------------------------------------------------------
st.set_page_config(page_title="EEG Insight", page_icon="🧠", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(f"<style>{(ROOT / 'dashboard' / 'style.css').read_text()}</style>", unsafe_allow_html=True)

pipeline, explainer, FEATURES, MODEL_NAME = load_model()
all_rows = load_features()
dev_rows = all_rows[all_rows["split"] == "dev"]
test_rows = all_rows[all_rows["split"] == "test"].reset_index(drop=True)
test_results = load_csv("models/test_results.csv")
best = test_results.iloc[0]                                     # the chosen model's test scores
BASE_LOG_ODDS = float(np.ravel(explainer.expected_value)[0])   # the model's "average" starting score
SHORT_LABELS = [short_name(f) for f in FEATURES]

# ---- Sidebar: advanced settings only (closed by default) ---------------------
with st.sidebar:
    st.markdown("### ⚙️ Advanced")
    data_dir = st.text_input(
        "Folder with the raw EEG files (optional)", value=DEFAULT_DATA_DIR,
        help="Only used to draw the waveform of TEST recordings other than the 5 examples. "
             "Loose .txt files and the downloaded .zip archives both work.",
    )
    user_files = index_raw_files(data_dir)
    # The 5 bundled examples are always available; files in your own folder are added on top.
    raw_index = {**index_raw_files(str(SAMPLE_DIR)), **user_files}
    if user_files:
        st.success(f"Found {len(user_files):,} raw EEG files.")
    else:
        st.caption("No raw files found there. Waveforms are shown for the 5 examples and for "
                   "uploaded files; predictions work for every recording.")
    st.divider()
    st.caption(f"Model: {MODEL_NAME} · trained on {len(dev_rows):,} recordings · "
               f"tested on {len(test_rows):,}")

# ---- Hero banner ---------------------------------------------------------------
st.markdown(f"""
<div class="hero">
  <span class="tag">Research prototype</span>
  <h1>🧠 EEG Insight</h1>
  <p>See how an explainable AI model tells <b>focal</b> from <b>non-focal</b> intracranial EEG,
     and exactly which signal features drove each answer.</p>
  <div class="chips">
    <span class="chip">🎯 <b>{best['accuracy']:.0%}</b> accuracy on unseen data</span>
    <span class="chip">🧪 <b>{len(test_rows):,}</b> test recordings</span>
    <span class="chip">📐 <b>32</b> signal features</span>
    <span class="chip">🔍 explained with <b>SHAP</b></span>
  </div>
</div>
""", unsafe_allow_html=True)

notice_col, glossary_col = st.columns([5, 1], vertical_alignment="center")
with notice_col:
    st.markdown("""<div class="notice">⚠️ <div><b>Not a diagnostic tool.</b> A university research
    prototype: never use it to make decisions about a person. Non-focal does not mean healthy, and
    the model learned from only 5 patients. See the <b>About</b> tab.</div></div>""",
                unsafe_allow_html=True)
with glossary_col:
    with st.popover("📖 Word list", width="stretch"):
        st.markdown(GLOSSARY)

tab_analyse, tab_results, tab_global, tab_about = st.tabs(
    ["🔍 Analyse", "📊 Performance", "🧩 What it learned", "ℹ️ About"])

# ============================================================================
# TAB 1: analyse ONE recording
# ============================================================================
with tab_analyse:
    x = y = None              # the raw signal (if we have it)
    features_row = None       # the 32 features (pandas Series)
    true_label = None         # known for Bern-Barcelona files
    file_name = None
    in_training = False       # True if an uploaded file was used to train the model

    pick_col, answer_col = st.columns([2, 3], gap="large")

    # ---- Step 1: choose a recording ------------------------------------------
    with pick_col:
        st.markdown('<div class="step"><span class="num">1</span>Choose a recording</div>',
                    unsafe_allow_html=True)
        source = st.segmented_control(
            "Source", ["⭐ Examples", "🗂️ Test set", "⬆️ Upload"], default="⭐ Examples",
            label_visibility="collapsed") or "⭐ Examples"   # (None if the user un-clicks it)

        if source == "⭐ Examples":
            examples = pd.read_csv(SAMPLE_DIR / "examples.csv")
            file_name = st.radio(
                "Example recordings", list(examples["file"]), label_visibility="collapsed",
                format_func=lambda f: ("🔴 " if "_F_" in f else "🔵 ") + f.replace(".txt", ""),
                captions=[d[0].upper() + d[1:] for d in examples["description"]])

        elif source == "🗂️ Test set":
            group = st.pills("Show", ["All", "Focal", "Non-focal"], default="All") or "All"
            subset = test_rows
            if group == "Focal":
                subset = test_rows[test_rows["label"] == 1]
            elif group == "Non-focal":
                subset = test_rows[test_rows["label"] == 0]
            file_name = st.selectbox(f"Recording ({len(subset):,}, type to search)",
                                     list(subset["file"]))
            st.caption("These 1,500 recordings were never used for training, so the answer "
                       "is an honest test.")

        else:
            uploaded = st.file_uploader(
                "One Bern-Barcelona .txt file (10,240 lines of 'X, Y', 512 Hz)", type=["txt"])
            with st.expander("No file at hand? Download an example"):
                for example in sorted(SAMPLE_DIR.glob("Data_*.txt")):
                    st.download_button(f"⬇️ {example.name}", example.read_bytes(),
                                       file_name=example.name, mime="text/plain",
                                       width="stretch")
            if uploaded is not None:
                file_name = uploaded.name
                try:
                    x, y = parse_eeg_text(uploaded.getvalue().decode("utf-8", errors="replace"),
                                          source=file_name)
                except ValueError as error:
                    st.error(f"Could not read this file: {error}")
                    x = y = None
                if x is not None:
                    if len(x) != 10240:
                        st.warning(f"This file has {len(x):,} samples instead of 10,240 (20 s at "
                                   "512 Hz). The model only knows 20-second recordings, so treat "
                                   "the result with extra caution.")
                    features_row = pd.Series(features_from_signal(x, y))[FEATURES]
                    # Is this a known Bern-Barcelona file? Then we know its class and its split.
                    known = all_rows[all_rows["file"] == file_name]
                    if len(known):
                        true_label = int(known.iloc[0]["label"])
                        in_training = known.iloc[0]["split"] == "dev"

        # Test set / example: the 32 features are already saved, the raw file may be available
        if source != "⬆️ Upload" and file_name is not None:
            row = test_rows[test_rows["file"] == file_name].iloc[0]
            features_row = row[FEATURES]
            true_label = int(row["label"])
            if file_name in raw_index:
                x, y = parse_eeg_text(read_raw_text(raw_index[file_name]), source=file_name)

    # ---- Step 2: the model's answer --------------------------------------------
    with answer_col:
        st.markdown('<div class="step"><span class="num">2</span>The model\'s answer</div>',
                    unsafe_allow_html=True)
        if features_row is None:
            st.markdown('<div class="empty"><div class="big">📄</div>Upload a recording on the '
                        'left to see the model\'s answer here.</div>', unsafe_allow_html=True)
        else:
            table = pd.DataFrame([features_row.astype(float)])[FEATURES]
            prob_focal = float(pipeline.predict_proba(table)[0, 1])    # column 1 = focal
            answer = "focal" if prob_focal >= 0.5 else "non-focal"
            word, word_style = certainty(prob_focal)
            css = "focal" if answer == "focal" else "nonfocal"
            st.markdown(f"""
            <div class="verdict {css}">
              <div class="label">{html.escape(file_name)}</div>
              <div class="answer">Looks {answer.upper()}</div>
              <div class="sub">{prob_focal:.0%} probability of focal · the model is {word}</div>
            </div>
            <div class="scale">
              <div class="bar"><div class="marker" style="left:{prob_focal * 100:.1f}%"></div></div>
              <div class="ends"><span>◀ non-focal</span><span>50%</span><span>focal ▶</span></div>
            </div>""", unsafe_allow_html=True)

            f1, f2 = st.columns(2)
            if true_label is not None:
                truth = "focal" if true_label == 1 else "non-focal"
                right = truth == answer
                badge = ('<span class="badge ok">✓ model correct</span>' if right
                         else '<span class="badge bad">✗ model wrong</span>')
                f1.markdown(f'<div class="fact"><div class="k">True class</div>'
                            f'<div class="v">{truth.capitalize()}</div>{badge}</div>',
                            unsafe_allow_html=True)
            else:
                f1.markdown('<div class="fact"><div class="k">True class</div>'
                            '<div class="v">Unknown</div><span class="badge mid">not a database '
                            'file</span></div>', unsafe_allow_html=True)
            f2.markdown(f'<div class="fact"><div class="k">Confidence</div>'
                        f'<div class="v">{word.capitalize()}</div>'
                        f'<span class="badge {word_style}">{abs(prob_focal - 0.5) * 200:.0f}% away '
                        f'from a coin flip</span></div>', unsafe_allow_html=True)
            if in_training:
                st.warning("This file was in the **training** data, so the model has seen it "
                           "before and the result looks better than it really is. Pick a test "
                           "recording for an honest check.")
            st.caption("Focal = looks like it was recorded where seizures start. "
                        "A pattern-matching guess, not a diagnosis.")

    if features_row is not None:
        # ---- Step 3: the signal ----------------------------------------------
        st.markdown('<div class="step"><span class="num">3</span>The signal</div>',
                    unsafe_allow_html=True)
        if x is not None:
            st.plotly_chart(signal_chart(x, y, FS), width="stretch",
                            config={"displaylogo": False})
            st.caption("Drag the handles of the small overview under the chart to move through "
                       "the 20 seconds; hover for exact values. The two channels come from "
                       "neighbouring electrodes, so they often look alike.")
        else:
            st.info("The waveform of this recording is not available here (only the 5 examples "
                    "and uploaded files have their raw signal online). The answer and explanation "
                    "use the saved measurements. To see it, set your raw-data folder in the "
                    "sidebar.", icon="📉")

        # ---- Step 4: why? ---------------------------------------------------
        st.markdown('<div class="step"><span class="num">4</span>Why did the model say this?</div>',
                    unsafe_allow_html=True)
        shap_row = explainer.shap_values(table)[0]             # 32 pushes, in log-odds
        final = to_prob(BASE_LOG_ODDS + shap_row.sum())
        n_up = int((shap_row > 0).sum())
        st.markdown(f"""
        <div class="story">
          <span class="pill">Average answer {to_prob(BASE_LOG_ODDS):.0%} focal</span>
          <span class="arrow">→</span>
          <span class="pill" style="border-color:#f3c0b6">{n_up} features push towards focal</span>
          <span class="pill" style="border-color:#bcd0f3">{32 - n_up} push towards non-focal</span>
          <span class="arrow">→</span>
          <span class="pill" style="background:#0f172a;color:#fff">This recording {final:.0%} focal</span>
        </div>""", unsafe_allow_html=True)

        chart_col, words_col = st.columns([3, 2], gap="large")
        with chart_col:
            st.plotly_chart(pushes_chart(shap_row, SHORT_LABELS), width="stretch",
                            config={"displaylogo": False})
        with words_col:
            st.markdown("**The 5 strongest reasons**")
            st.markdown(reason_cards(features_row, shap_row, FEATURES, dev_rows),
                        unsafe_allow_html=True)

        with st.expander("All 32 measurements and their pushes"):
            detail = pd.DataFrame({
                "measurement": [long_name(f) for f in FEATURES],
                "meaning": [FEATURE_TEXT.get(f[2:], ("", ""))[1] for f in FEATURES],
                "value": features_row.astype(float).values,
                "push": shap_row.round(3),
                "towards": ["focal" if v > 0 else "non-focal" for v in shap_row],
            }).sort_values("push", key=np.abs, ascending=False)
            st.dataframe(detail, hide_index=True, width="stretch")
            st.caption("Pushes are in log-odds, the model's internal score: 0 = 50%; +1 turns "
                       "50% into about 73%, -1 into about 27%.")
        st.caption("SHAP shows what the MODEL used, not what causes epilepsy. Features that "
                   "measure similar things (e.g. irregularity and slow waves) can share the credit.")

# ============================================================================
# TAB 2: how good is the model? (numbers saved by train_models.py)
# ============================================================================
with tab_results:
    st.markdown(f"### How well it works on {len(test_rows):,} recordings it never saw")
    kpis = [
        ("Accuracy", f"{best['accuracy']:.1%}", "answers that were right"),
        ("Focal found", f"{best['recall']:.1%}", "recall / sensitivity"),
        ("Non-focal found", f"{best['specificity']:.1%}", "specificity"),
        ("Macro F1", f"{best['f1_macro']:.3f}", "balance of both classes (max 1)"),
        ("ROC-AUC", f"{best['roc_auc']:.3f}", "ranking quality (0.5 = guessing)"),
    ]
    for col, (k, v, d) in zip(st.columns(5), kpis):
        col.markdown(f'<div class="kpi"><div class="k">{k}</div><div class="v">{v}</div>'
                     f'<div class="d">{d}</div></div>', unsafe_allow_html=True)
    st.write("")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Where it was right and wrong**")
        st.plotly_chart(confusion_chart(int(best["TN"]), int(best["FP"]), int(best["FN"]),
                                        int(best["TP"])),
                        width="stretch", config={"displaylogo": False})
        st.caption(f"Of 750 focal recordings it found {int(best['TP'])} and missed "
                   f"{int(best['FN'])}. Of 750 non-focal ones it wrongly flagged {int(best['FP'])}.")
    with right:
        st.markdown("**Six models compared (same test set)**")
        st.plotly_chart(model_comparison_chart(test_results, MODEL_NAME), width="stretch",
                        config={"displaylogo": False})
        st.caption("Dummy always gives the same answer: the score to beat (0.333).")
    with st.expander("More: ROC curves, cross-validation and the full table"):
        c1, c2 = st.columns(2)
        c1.image(str(RESULTS / "models" / "roc_curves_test.png"), caption="ROC curves (test set)")
        c2.image(str(RESULTS / "models" / "cv_comparison.png"),
                 caption="5-fold cross-validation on the training data (used to choose the model)")
        st.dataframe(test_results, hide_index=True, width="stretch")
    st.info("The test recordings come from the same 5 patients as the training recordings, so "
            "these scores are probably higher than they would be for a new patient.", icon="💡")

# ============================================================================
# TAB 3: global SHAP (what the model relies on overall)
# ============================================================================
with tab_global:
    st.markdown("### What the model learned to look at")
    st.markdown('<p class="muted">Averaged over all 1,500 test recordings: how much each kind '
                'of measurement moved the answers (mean |SHAP|, as a share of the total).</p>',
                unsafe_allow_html=True)
    groups = load_csv("shap/shap_importance_groups.csv")
    importance = load_csv("shap/shap_importance.csv")

    st.markdown("""<div class="card" style="margin-bottom:14px">💡 <b>In one sentence:</b>
    focal recordings tend to be <b>more regular</b> (low irregularity), with <b>less beta</b> and
    <b>more fast gamma</b> activity. That is what the model learned from these 5 patients; it is
    not a medical rule.</div>""", unsafe_allow_html=True)

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**By kind of measurement**")
        st.plotly_chart(group_chart(groups), width="stretch", config={"displaylogo": False})
    with right:
        st.markdown("**By channel**")
        by_channel = importance.groupby("channel")["share_percent"].sum()
        for ch, share in by_channel.items():
            st.markdown(f'<div class="kpi" style="margin-bottom:10px"><div class="k">Channel {ch}'
                        f'</div><div class="v">{share:.0f}%</div><div class="d">of all importance'
                        f'</div></div>', unsafe_allow_html=True)
        st.caption("Both channels matter about equally.")

    st.markdown("**The 8 most important measurements**")
    top = importance.head(8)
    rows_of_cards = [st.columns(4), st.columns(4)]          # two rows of four cards
    for i, (_, r) in enumerate(top.iterrows()):
        # direction_corr < 0 means: LOW values of this feature push towards focal
        if r["direction_corr"] > 0.1:
            hint = '<span class="badge bad">higher → more focal</span>'
        elif r["direction_corr"] < -0.1:
            hint = '<span class="badge" style="background:#e8effc;color:#1d4fa3">lower → more focal</span>'
        else:
            hint = '<span class="badge mid">mixed effect</span>'
        rows_of_cards[i // 4][i % 4].markdown(
            f'<div class="kpi" style="margin-bottom:12px"><div class="k">#{i + 1} · '
            f'{r["share_percent"]:.1f}%</div><div class="v" style="font-size:1.1rem">'
            f'{html.escape(long_name(r["feature"]))}</div><div class="d" style="margin:4px 0 6px">'
            f'{html.escape(FEATURE_TEXT.get(r["feature"][2:], ("", ""))[1])}</div>{hint}</div>',
            unsafe_allow_html=True)

    with st.expander("Detailed SHAP plots (for the report)"):
        st.image(str(RESULTS / "shap" / "shap_beeswarm.png"),
                 caption="Beeswarm: one dot per recording. Red = high value, blue = low value. "
                         "Dots on the right pushed towards focal.")
        st.image(str(RESULTS / "shap" / "shap_dependence_top4.png"),
                 caption="Dependence plots of the 4 most important features.")

# ============================================================================
# TAB 4: About
# ============================================================================
with tab_about:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("### About this prototype")
        st.error("**Research prototype, not a diagnostic tool.** It must not be used to diagnose, "
                 "treat or make decisions about any person. *Non-focal* does **not** mean healthy: "
                 "every recording comes from a person with epilepsy. The model learned from only "
                 "**5 patients**, so it may not work on anyone else's EEG.", icon="⚠️")
        st.markdown("""
**What it is.** A final year university project (6DATA007C): *Explainable AI-based classification
of focal and non-focal EEG signals for a user-oriented decision support interface.*

**How it works.** 32 measurements (16 per channel: statistics, Hjorth parameters, band powers,
spectral shape, entropies) go into a Gradient Boosting model. SHAP explains each answer.

**Limitations**
- Only 5 patients, and no patient IDs: training and test recordings come from the same people,
  so the scores are likely optimistic for a new person.
- Focal vs non-focal only says whether a signal looks like it was recorded at the seizure onset
  zone. It is **not** seizure detection and does **not** say whether someone has epilepsy.
- Intracranial EEG (electrodes inside the head) is very different from normal scalp EEG;
  scalp EEG files will give meaningless results.
- SHAP explains the model, not the brain.
""")
    with right:
        st.markdown("### The data")
        st.markdown("""<div class="card">
<b>Bern-Barcelona EEG database</b><br>
3,750 focal + 3,750 non-focal pairs of intracranial EEG channels, 20 s each at 512 Hz, from
5 patients with drug-resistant focal epilepsy.<br><br>
<span class="muted">Andrzejak, Schindler &amp; Rummel, <i>Phys. Rev. E</i> 86, 046206 (2012).
Licence CC BY 4.0, <a href="https://doi.org/10.34810/data502">doi:10.34810/data502</a>.</span>
</div>""", unsafe_allow_html=True)
        st.markdown("### About epilepsy")
        st.markdown("""<div class="card">
<span class="muted">General information, not from this model.</span><br>
According to the <a href="https://www.who.int/news-room/fact-sheets/detail/epilepsy">World Health
Organization</a>, epilepsy affects around <b>50 million people</b> worldwide, and up to <b>70%</b>
of them could live seizure-free if properly diagnosed and treated.<br><br>
If you are worried about seizures, talk to a doctor. This tool cannot help with that.
</div>""", unsafe_allow_html=True)

st.markdown('<div class="footer">EEG Insight · final year project (6DATA007C) · research prototype, '
            'not for clinical use · data: Bern-Barcelona EEG database (CC BY 4.0)</div>',
            unsafe_allow_html=True)
