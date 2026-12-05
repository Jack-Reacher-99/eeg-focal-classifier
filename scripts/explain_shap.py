"""
explain_shap.py  -  Step 4 of the project: explain the model's decisions with SHAP.

What is SHAP, in simple words?
  For ONE recording, the model starts from an "average" score (the base value) and each of
  the 32 features pushes the score UP (towards "focal") or DOWN (towards "non-focal").
  A SHAP value is the size of that push. The pushes always add up exactly to the model's
  final score for that recording, so nothing is hidden.

  If we average the SIZE of the pushes over many recordings, we get a GLOBAL picture:
  which features the model relies on most.

What this script does, in order:
  1. Loads the saved Gradient Boosting model and the 32 features of the 1,500 TEST recordings
     (the test set was never used for training, so these are honest explanations).
  2. Uses shap.TreeExplainer, the fast and exact SHAP method for tree models.
  3. Checks that base value + SHAP values = the model's own score (a sanity check).
  4. Global explanations:
       shap_bar.png          average |SHAP| per feature (which features matter most)
       shap_beeswarm.png     every recording as a dot: shows the DIRECTION of each feature's effect
       shap_groups.png       importance added up per feature group and per channel (X vs Y)
       shap_dependence_top4.png  feature value vs its SHAP value, for the 4 most important features
  5. Local explanations (one recording each), as waterfall plots:
       a typical correct focal, a typical correct non-focal,
       a non-focal wrongly called focal, and a focal the model missed.
  6. Saves the numbers as small CSV files (for the report and the dashboard).

About the units: for Gradient Boosting, SHAP works in "log-odds" (the model's raw score).
  log-odds 0 means 50% focal; positive means more likely focal; negative means more likely
  non-focal. The plots' titles also show the probability, which is easier to read.

How to run (inside the scripts folder), takes under a minute and uses little memory:
    python explain_shap.py
    python explain_shap.py --features ../results/full/features.csv --model ../results/models/best_model.joblib --out ../results/shap

Everything it writes is small (about 1 MB in total).
"""

import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")            # draw plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parent.parent      # the project folder (one up from scripts/)


# ----------------------------------------------------------------------------
# Feature groups, so we can also talk about importance per TYPE of feature
# ----------------------------------------------------------------------------
GROUPS = {
    "Statistical": ["mean", "std", "skewness", "kurtosis"],
    "Hjorth": ["hjorth_activity", "hjorth_mobility", "hjorth_complexity"],
    "Band power": ["power_delta", "power_theta", "power_alpha", "power_beta", "power_gamma"],
    "Spectral shape": ["dominant_freq", "spectral_entropy"],
    "Nonlinear entropy": ["sample_entropy", "permutation_entropy"],
}


def group_of(feature):
    """'X_power_delta' -> 'Band power'."""
    name = feature[2:]                              # drop the 'X_' or 'Y_' channel prefix
    for group, members in GROUPS.items():
        if name in members:
            return group
    return "Other"


def to_prob(log_odds):
    """Turn a log-odds score into a probability of 'focal' (0 to 1)."""
    return 1.0 / (1.0 + np.exp(-log_odds))


# ----------------------------------------------------------------------------
# 1. Load the model and the test recordings
# ----------------------------------------------------------------------------
def load_everything(features_csv, model_file):
    saved = joblib.load(model_file)                 # dict: model, name, features
    pipeline, feature_names = saved["model"], saved["features"]
    # The pipeline has only one step ("model"), because tree models need no scaling.
    # SHAP's TreeExplainer wants the tree model itself, so we take it out of the pipeline.
    tree_model = pipeline.named_steps["model"]

    table = pd.read_csv(features_csv)
    test = table[table["split"] == "test"].reset_index(drop=True)
    X_test = test[feature_names]                    # same 32 columns, same order as training
    y_test = test["label"].to_numpy()               # 1 = focal, 0 = non-focal
    files = test["file"].to_numpy()
    print(f"Loaded {saved['name']} and {len(test)} test recordings "
          f"({int(y_test.sum())} focal, {int((y_test == 0).sum())} non-focal).")
    return pipeline, tree_model, X_test, y_test, files


# ----------------------------------------------------------------------------
# 2. Compute SHAP values and check they add up
# ----------------------------------------------------------------------------
def compute_shap(tree_model, X_test):
    explainer = shap.TreeExplainer(tree_model)      # exact and fast for tree ensembles
    explanation = explainer(X_test)                 # one row of 32 SHAP values per recording

    # Sanity check: base value + sum of SHAP values must equal the model's raw score.
    raw_score = tree_model.decision_function(X_test)            # log-odds of "focal"
    rebuilt = explanation.base_values + explanation.values.sum(axis=1)
    gap = np.abs(raw_score - rebuilt).max()
    print(f"Base value = {float(np.ravel(explanation.base_values)[0]):.3f} log-odds "
          f"(= {to_prob(float(np.ravel(explanation.base_values)[0])):.1%} focal). "
          f"Largest add-up error = {gap:.2e} (should be ~0).")
    assert gap < 1e-4, "SHAP values do not add up to the model output"
    return explanation


# ----------------------------------------------------------------------------
# 3. Global plots
# ----------------------------------------------------------------------------
def global_plots(explanation, out):
    # (a) Bar chart: average size of the push of each feature
    plt.figure()
    shap.plots.bar(explanation, max_display=15, show=False)
    plt.title("Which features matter most? (mean |SHAP|, test set)")
    plt.savefig(out / "shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    # (b) Beeswarm: one dot per recording. Red = high feature value, blue = low.
    #     Dots to the right push towards "focal", dots to the left towards "non-focal".
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title("How each feature pushes the prediction (right = more focal)")
    plt.savefig(out / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close("all")


def importance_tables(explanation, feature_names, out):
    """Mean |SHAP| per feature, per feature group and per channel. Returns the feature table."""
    mean_abs = np.abs(explanation.values).mean(axis=0)
    # Direction: correlation between a feature's value and its SHAP value.
    # Positive = "higher value -> more focal", negative = "higher value -> more non-focal".
    direction = [np.corrcoef(explanation.data[:, i], explanation.values[:, i])[0, 1]
                 for i in range(len(feature_names))]
    per_feature = pd.DataFrame({
        "feature": feature_names,
        "group": [group_of(f) for f in feature_names],
        "channel": [f[0] for f in feature_names],
        "mean_abs_shap": mean_abs,
        "direction_corr": direction,
    }).sort_values("mean_abs_shap", ascending=False)
    per_feature["share_percent"] = 100 * per_feature["mean_abs_shap"] / per_feature["mean_abs_shap"].sum()
    per_feature.round(4).to_csv(out / "shap_importance.csv", index=False)

    # NOTE: groups have different sizes (Band power has 10 features, Nonlinear entropy only 4),
    # so a big group can win just by having more members. The CSV also saves the average per feature.
    per_group = per_feature.groupby("group")["share_percent"].sum().sort_values()
    per_channel = per_feature.groupby("channel")["share_percent"].sum()
    group_table = per_feature.groupby("group")["share_percent"].agg(["sum", "count", "mean"])
    group_table.columns = ["share_percent", "n_features", "share_per_feature"]
    group_table.sort_values("share_percent", ascending=False).round(2).to_csv(out / "shap_importance_groups.csv")

    # Two small bar charts side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [3, 1]})
    ax1.barh(per_group.index, per_group.values, color="#3b75af")
    ax1.set_xlabel("Share of total importance (%)")
    ax1.set_title("Importance per feature group")
    ax1.set_xlim(0, per_group.max() * 1.15)        # leave room for the % labels
    for i, v in enumerate(per_group.values):
        ax1.text(v + 0.5, i, f"{v:.0f}%", va="center")
    ax2.bar(per_channel.index, per_channel.values, color="#7f7f7f")
    ax2.set_title("Per channel")
    ax2.set_ylabel("Share (%)")
    for i, v in enumerate(per_channel.values):
        ax2.text(i, v + 1, f"{v:.0f}%", ha="center")
    ax2.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(out / "shap_groups.png", dpi=150)
    plt.close(fig)

    print("\nTop 10 features (share of total importance):")
    for _, r in per_feature.head(10).iterrows():
        arrow = "higher -> more FOCAL" if r.direction_corr > 0 else "higher -> more NON-FOCAL"
        print(f"  {r.feature:24s} {r.share_percent:5.1f}%   ({arrow}, corr {r.direction_corr:+.2f})")
    print("\nPer group:", ", ".join(f"{g} {v:.0f}%" for g, v in per_group[::-1].items()))
    print("Per channel:", ", ".join(f"{c} {v:.0f}%" for c, v in per_channel.items()))
    return per_feature


def dependence_plots(explanation, per_feature, out):
    """For the 4 most important features: feature value (x) vs its SHAP value (y)."""
    top4 = per_feature["feature"].head(4).tolist()
    names = list(explanation.feature_names)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, feat in zip(axes.ravel(), top4):
        i = names.index(feat)
        x = explanation.data[:, i]
        # Many EEG features have a long tail; cut the top/bottom 1% so the plot is readable.
        lo, hi = np.percentile(x, [1, 99])
        keep = (x >= lo) & (x <= hi)
        ax.scatter(x[keep], explanation.values[keep, i], s=6, alpha=0.4, color="#3b75af")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xlabel(f"{feat} (value)")
        ax.set_ylabel("SHAP value (log-odds)")
        ax.set_title(feat)
    fig.suptitle("Dependence: above 0 pushes towards focal, below 0 towards non-focal")
    fig.tight_layout()
    fig.savefig(out / "shap_dependence_top4.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 4. Local (one-recording) explanations
# ----------------------------------------------------------------------------
def pick_examples(prob, y_test):
    """Choose 4 test recordings worth explaining. Returns {label: row index}.

    'Typical' = the correct one whose probability is closest to the median of its group,
    so we don't only show the easiest cases. For mistakes we take the most confident one,
    because that is the most interesting to explain.
    """
    pred = (prob >= 0.5).astype(int)
    picks = {}

    def typical(mask):
        idx = np.where(mask)[0]
        return int(idx[np.argmin(np.abs(prob[idx] - np.median(prob[idx])))])

    picks["correct_focal"] = typical((y_test == 1) & (pred == 1))
    picks["correct_nonfocal"] = typical((y_test == 0) & (pred == 0))
    fp = np.where((y_test == 0) & (pred == 1))[0]   # non-focal called focal
    fn = np.where((y_test == 1) & (pred == 0))[0]   # focal the model missed
    if len(fp):
        picks["false_focal"] = int(fp[np.argmax(prob[fp])])
    if len(fn):
        picks["missed_focal"] = int(fn[np.argmin(prob[fn])])
    return picks


def waterfall_plots(explanation, prob, y_test, files, out):
    picks = pick_examples(prob, y_test)
    rows = []
    for label, i in picks.items():
        truth = "focal" if y_test[i] == 1 else "non-focal"
        plt.figure()
        shap.plots.waterfall(explanation[i], max_display=10, show=False)
        plt.title(f"{files[i]}  |  true: {truth}  |  model: {prob[i]:.0%} focal", fontsize=10)
        plt.savefig(out / f"shap_waterfall_{label}.png", dpi=150, bbox_inches="tight")
        plt.close("all")

        # Keep the 3 strongest pushes in a table for the report
        vals = explanation.values[i]
        order = np.argsort(-np.abs(vals))[:3]
        top = "; ".join(f"{explanation.feature_names[j]} {vals[j]:+.2f}" for j in order)
        rows.append({"example": label, "file": files[i], "true_label": truth,
                     "prob_focal": round(float(prob[i]), 3), "top3_pushes_logodds": top})
        print(f"  {label:17s} {files[i]}  true={truth:9s}  P(focal)={prob[i]:.2f}  top: {top}")
    pd.DataFrame(rows).to_csv(out / "shap_examples.csv", index=False)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Explain the best model with SHAP.")
    parser.add_argument("--features", default=ROOT / "results" / "full" / "features.csv")
    parser.add_argument("--model", default=ROOT / "results" / "models" / "best_model.joblib")
    parser.add_argument("--out", default=ROOT / "results" / "shap")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pipeline, tree_model, X_test, y_test, files = load_everything(args.features, args.model)
    explanation = compute_shap(tree_model, X_test)
    prob = pipeline.predict_proba(X_test)[:, 1]     # probability of "focal" per recording

    global_plots(explanation, out)
    per_feature = importance_tables(explanation, list(X_test.columns), out)
    dependence_plots(explanation, per_feature, out)
    print("\nExample recordings explained (waterfall plots):")
    waterfall_plots(explanation, prob, y_test, files, out)

    # All SHAP values of the test set (1,500 x 32), rounded to keep the file small (~0.4 MB).
    # The dashboard can read this instead of recomputing.
    shap_table = pd.DataFrame(explanation.values, columns=X_test.columns).round(4)
    shap_table.insert(0, "file", files)
    shap_table.insert(1, "label", y_test)
    shap_table.insert(2, "prob_focal", prob.round(4))
    shap_table.to_csv(out / "shap_values_test.csv", index=False)
    print(f"\nSaved plots and tables to {out}")


if __name__ == "__main__":
    main()
