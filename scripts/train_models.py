"""
train_models.py  -  Step 3 of the project: train and compare classifiers.

What this script does, in order:
  1. Reads features.csv (one row per EEG file, 32 features, label 1 = focal, 0 = non-focal).
  2. Splits the rows into the DEVELOPMENT set (split == "dev") and the TEST set (split == "test").
     The test set is NOT used until the very last step.
  3. For each model (Dummy, Logistic Regression, SVM, KNN, Random Forest, Gradient Boosting):
       - tries a few settings ("hyper-parameters") with 5-fold stratified cross-validation
         on the development set only (GridSearchCV),
       - keeps the setting with the best macro F1 score.
     Scaling (StandardScaler) is put INSIDE a Pipeline, so in every fold the scaler only
     learns from that fold's training part. This avoids "data leakage".
  4. Picks the best model by its cross-validation F1 (the test set plays no part in this choice).
  5. Evaluates every tuned model ONCE on the test set and saves tables, plots and the best model.

How to run (inside the scripts folder):
    python train_models.py --features ../results/full/features.csv --out ../results/models
    python train_models.py --features ../results/full/features.csv --out ../results/models --quick
  --quick uses tiny grids so you can check everything works in about a minute.

Outputs (all small, under 1 MB except the saved model):
    cv_results.csv          mean and std of each metric over the 5 folds, per model
    best_params.csv         the settings GridSearchCV chose for each model
    test_results.csv        the final test-set metrics, per model
    cv_comparison.png       bar chart of cross-validation F1 and ROC-AUC
    roc_curves_test.png     ROC curves of all models on the test set
    confusion_matrix_<model>.png   confusion matrix of the chosen model on the test set
    best_model.joblib       the chosen model (whole pipeline), ready for SHAP and the dashboard
"""

import argparse
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")            # draw plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             confusion_matrix, f1_score, make_scorer, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42   # same seed everywhere, so results can be repeated exactly


# ----------------------------------------------------------------------------
# 1. The models and the settings we try for each one
# ----------------------------------------------------------------------------
def get_models(quick=False):
    """Return {name: (pipeline, parameter grid)}.

    Parameter names look like "model__C": the part before "__" is the step name
    in the pipeline, the part after is the setting of that step.
    """
    models = {
        # Always guesses the most common class. Any real model must beat this.
        "Dummy": (
            Pipeline([("model", DummyClassifier(strategy="most_frequent"))]),
            {},
        ),
        # Linear model. Needs scaled features.
        "Logistic Regression": (
            Pipeline([("scaler", StandardScaler()),
                      ("model", LogisticRegression(max_iter=5000, random_state=SEED))]),
            {"model__C": [0.01, 0.1, 1, 10]},
        ),
        # Support Vector Machine with an RBF (curved) boundary. Needs scaled features.
        # SVC on its own gives a score, not a probability. CalibratedClassifierCV turns
        # that score into a probability of "focal" (needed for ROC curves and the dashboard).
        # The SVC's own settings are reached with "model__estimator__...".
        "SVM": (
            Pipeline([("scaler", StandardScaler()),
                      ("model", CalibratedClassifierCV(SVC(kernel="rbf", random_state=SEED),
                                                       ensemble=False))]),
            {"model__estimator__C": [0.1, 1, 10],
             "model__estimator__gamma": ["scale", 0.01, 0.1]},
        ),
        # K-Nearest Neighbours: looks at the k most similar recordings. Needs scaling.
        "KNN": (
            Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())]),
            {"model__n_neighbors": [3, 5, 11, 21], "model__weights": ["uniform", "distance"]},
        ),
        # Many decision trees voting together. Trees do not need scaling.
        "Random Forest": (
            Pipeline([("model", RandomForestClassifier(n_estimators=200, random_state=SEED))]),
            {"model__max_depth": [None, 10, 20], "model__min_samples_leaf": [1, 5]},
        ),
        # Trees built one after another, each fixing the last one's mistakes.
        # (sklearn version; XGBoost is an optional swap if the supervisor prefers it.)
        "Gradient Boosting": (
            Pipeline([("model", GradientBoostingClassifier(random_state=SEED))]),
            {"model__n_estimators": [100, 300], "model__learning_rate": [0.05, 0.1],
             "model__max_depth": [3, 5]},
        ),
    }
    if quick:
        # Keep only the first value of every setting, so each model is fitted once per fold.
        models = {name: (pipe, {k: v[:1] for k, v in grid.items()})
                  for name, (pipe, grid) in models.items()}
    return models


# ----------------------------------------------------------------------------
# 2. The metrics
# ----------------------------------------------------------------------------
# Focal = 1 is the "positive" class.
#   precision   = of the files we called focal, how many really were focal
#   recall      = of the truly focal files, how many we found (also called sensitivity)
#   specificity = of the truly non-focal files, how many we correctly called non-focal
#   F1          = balance of precision and recall (macro = average over both classes)
#   ROC-AUC     = how well the model RANKS focal above non-focal (0.5 = guessing, 1 = perfect)
SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "specificity": make_scorer(recall_score, pos_label=0),
    "f1_macro": "f1_macro",
    "roc_auc": "roc_auc",
}


def test_metrics(y_true, y_pred, y_score):
    """Same metrics as above, computed once on the test set."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "specificity": tn / (tn + fp),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "roc_auc": roc_auc_score(y_true, y_score),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


# ----------------------------------------------------------------------------
# 3. Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train and compare EEG classifiers.")
    parser.add_argument("--features", default="../results/full/features.csv")
    parser.add_argument("--out", default="../results/models")
    parser.add_argument("--quick", action="store_true", help="tiny grids, for a fast check")
    parser.add_argument("--jobs", type=int, default=1,
                        help="CPU cores to use (1 is safest on an 8 GB laptop)")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- Load the data -------------------------------------------------------
    data = pd.read_csv(args.features)
    feature_cols = [c for c in data.columns if c not in ("file", "label", "split")]
    dev = data[data["split"] == "dev"]
    test = data[data["split"] == "test"]
    X_dev, y_dev = dev[feature_cols], dev["label"]
    X_test, y_test = test[feature_cols], test["label"]
    print(f"Development set: {len(dev)} files | Test set: {len(test)} files | "
          f"{len(feature_cols)} features")

    # 5 folds; "stratified" keeps the focal/non-focal balance the same in every fold.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # --- Cross-validation + tuning on the development set only ---------------
    cv_rows, param_rows, fitted = [], [], {}
    for name, (pipe, grid) in get_models(args.quick).items():
        print(f"\n[{name}] trying {int(np.prod([len(v) for v in grid.values()]))} "
              f"setting(s) x 5 folds ...")
        start = time.time()
        search = GridSearchCV(pipe, grid, cv=cv, scoring=SCORING, refit="f1_macro",
                              n_jobs=args.jobs)
        search.fit(X_dev, y_dev)   # refit=... retrains the best setting on ALL dev data
        seconds = time.time() - start

        i = search.best_index_     # row of the best setting in the results table
        row = {"model": name}
        for metric in SCORING:
            row[f"{metric}_mean"] = search.cv_results_[f"mean_test_{metric}"][i]
            row[f"{metric}_std"] = search.cv_results_[f"std_test_{metric}"][i]
        row["fit_seconds_per_fold"] = search.cv_results_["mean_fit_time"][i]
        row["total_search_seconds"] = seconds
        cv_rows.append(row)
        param_rows.append({"model": name, "best_params": str(search.best_params_)})
        fitted[name] = search.best_estimator_
        print(f"  best settings: {search.best_params_}")
        print(f"  CV macro F1 = {row['f1_macro_mean']:.3f} +/- {row['f1_macro_std']:.3f}, "
              f"ROC-AUC = {row['roc_auc_mean']:.3f}  ({seconds:.0f} s)")

    cv_df = pd.DataFrame(cv_rows).sort_values("f1_macro_mean", ascending=False)
    cv_df.to_csv(out / "cv_results.csv", index=False, float_format="%.4f")
    pd.DataFrame(param_rows).to_csv(out / "best_params.csv", index=False)

    # --- Choose the best model using CV results ONLY -------------------------
    best_name = cv_df.iloc[0]["model"]
    print(f"\nChosen model (highest CV macro F1): {best_name}")

    # --- Plot: CV comparison --------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.5))
    order = cv_df["model"].tolist()
    x = np.arange(len(order))
    for k, (metric, label) in enumerate([("f1_macro", "Macro F1"), ("roc_auc", "ROC-AUC")]):
        ax.bar(x + (k - 0.5) * 0.38, cv_df[f"{metric}_mean"], 0.38,
               yerr=cv_df[f"{metric}_std"], capsize=3, label=label)
    ax.set_xticks(x, order, rotation=15)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score (mean of 5 folds)")
    ax.set_title("5-fold cross-validation on the development set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "cv_comparison.png", dpi=120)
    plt.close(fig)

    # --- Final, one-time evaluation on the test set ---------------------------
    print("\nTest set results (used once, after the choice above):")
    test_rows = []
    fig, ax = plt.subplots(figsize=(6, 6))
    for name in order:
        model = fitted[name]
        y_pred = model.predict(X_test)
        y_score = model.predict_proba(X_test)[:, 1]   # probability of focal
        test_rows.append({"model": name, **test_metrics(y_test, y_pred, y_score)})
        if name != "Dummy":
            RocCurveDisplay.from_predictions(y_test, y_score, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Guessing")
    ax.set_title("ROC curves on the test set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "roc_curves_test.png", dpi=120)
    plt.close(fig)

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(out / "test_results.csv", index=False, float_format="%.4f")
    print(test_df.drop(columns=["TN", "FP", "FN", "TP"]).round(3).to_string(index=False))

    # Confusion matrix of the chosen model
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(
        fitted[best_name], X_test, y_test, display_labels=["Non-focal (0)", "Focal (1)"],
        cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{best_name}: test set")
    fig.tight_layout()
    fig.savefig(out / f"confusion_matrix_{best_name.replace(' ', '_')}.png", dpi=120)
    plt.close(fig)

    # --- Save the chosen model ------------------------------------------------
    joblib.dump({"model": fitted[best_name], "name": best_name, "features": feature_cols},
                out / "best_model.joblib", compress=3)
    print(f"\nSaved results and best_model.joblib in {out.resolve()}")


if __name__ == "__main__":
    main()
