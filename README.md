# EEG Focal vs Non-Focal Classifier

A machine-learning model that looks at a 20-second intracranial EEG recording and predicts whether it is **focal** (recorded from the brain area where seizures start) or **non-focal** (recorded from other areas).

This is part of a final-year university project (6DATA007C): *"Epilepsy: Explainable AI-Based Classification of Focal and Non-Focal EEG Signals for a User-Oriented Decision Support Interface"*.

> ⚠️ **Research prototype, not a diagnostic tool.** This model is for learning and research only. It must not be used to diagnose, treat or make any decision about a real patient. "Non-focal" does not mean "healthy", and this is not seizure detection.

---

## Project progress

| Step | What | Status | Details |
|---|---|---|---|
| 1 | Fixed 80:20 development/test split | Done | [docs/features.md](docs/features.md) |
| 2 | 32 features per recording | Done | [docs/features.md](docs/features.md) |
| 3 | Train and compare 6 models | Done | [docs/models.md](docs/models.md) |
| 4 | Explain the model with SHAP | Done | [docs/shap.md](docs/shap.md) |
| 5 | "EEG Insight" Streamlit dashboard | Done | [docs/dashboard.md](docs/dashboard.md) |
| 6 | Feature-group comparison | Next | |

## The data

The **Bern-Barcelona EEG database**: 7,500 intracranial EEG recordings (3,750 focal, 3,750 non-focal) from 5 patients with drug-resistant focal epilepsy. Each recording is one text file with 2 channels (X and Y), 512 samples per second, 20 seconds. The label comes from the file name (`Data_F_...` = focal, `Data_N_...` = non-focal). The raw files are not stored here; see [How to run it](#how-to-run-it) for the download link and [Data source and citation](#data-source-and-citation) for the licence.

## What the model does, in simple words

1. **Read** one EEG recording: 2 channels (X and Y), 512 samples per second, 20 seconds (10,240 rows).
2. **Measure** 16 things about each channel, 32 in total ("features"):
   - Statistical: mean, standard deviation, skewness, kurtosis
   - Hjorth parameters: activity, mobility, complexity
   - Frequency (Welch power spectrum): delta, theta, alpha, beta and gamma band power, dominant frequency, spectral entropy
   - Nonlinear: sample entropy, permutation entropy
3. **Predict** focal or non-focal with a **Gradient Boosting** classifier (scikit-learn, 300 trees, depth 5, learning rate 0.1), which was the best of six models tried.

The trained model is saved in [`results/models/best_model.joblib`](results/models/best_model.joblib) (0.4 MB).

## Results

The 7,500 recordings were split once, at random, into a **development set** (6,000) and a **test set** (1,500), each 50% focal and 50% non-focal (seed 42). All tuning used 5-fold cross-validation on the development set only. The test set was used **once**, at the very end.

**Test set (1,500 recordings)**

| Model | Accuracy | Precision | Recall (sensitivity) | Specificity | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **Gradient Boosting (chosen)** | **0.873** | **0.854** | **0.900** | **0.847** | **0.873** | **0.938** |
| Random Forest | 0.852 | 0.829 | 0.887 | 0.817 | 0.852 | 0.932 |
| SVM (RBF) | 0.841 | 0.829 | 0.859 | 0.823 | 0.841 | 0.917 |
| KNN | 0.800 | 0.793 | 0.812 | 0.788 | 0.800 | 0.891 |
| Logistic Regression | 0.777 | 0.761 | 0.809 | 0.745 | 0.777 | 0.845 |
| Dummy (always "non-focal") | 0.500 | 0.000 | 0.000 | 1.000 | 0.333 | 0.500 |

In plain words: the chosen model gets about **87 out of 100** test recordings right. It finds 90% of the focal recordings (675 of 750) and correctly clears 85% of the non-focal ones (635 of 750).

| Cross-validation comparison | ROC curves (test set) | Confusion matrix (test set) |
|---|---|---|
| ![CV comparison](results/models/cv_comparison.png) | ![ROC curves](results/models/roc_curves_test.png) | ![Confusion matrix](results/models/confusion_matrix_Gradient_Boosting.png) |

More detail: [`docs/models.md`](docs/models.md) (training) and [`docs/features.md`](docs/features.md) (data split and features).

## Why the model decides what it decides (SHAP)

`scripts/explain_shap.py` explains the model with SHAP (TreeExplainer) on the 1,500 test recordings. Full write-up: [docs/shap.md](docs/shap.md).

- **Sample entropy is the main clue** (about a quarter of all importance, X and Y together). Focal recordings are more regular: lower entropy pushes the prediction towards focal. This matches Andrzejak et al. (2012), who found focal signals less random than non-focal ones.
- **Band power comes second:** more gamma and less beta power push towards focal.
- By group: nonlinear entropy 33%, band power 31%, spectral shape 14%, Hjorth 13%, simple statistics 9%. Both channels matter about equally.

![Global SHAP summary](results/shap/shap_beeswarm.png)

Each dot is one test recording. Red = high feature value, blue = low. Dots right of the line pushed the model towards **focal**. Per-recording waterfall plots (a correct focal, a correct non-focal, and one of each kind of mistake) are in `results/shap/`.

## Limitations (please read)

- **Only 5 patients.** All recordings come from 5 people with drug-resistant focal epilepsy. The database has no patient IDs, so the split is by recording, not by patient: the same patients appear in both the development and test sets. Scores on a brand-new patient would probably be lower.
- **One dataset only.** The model has not been tested on any other hospital, device or EEG setup.
- **Explanations describe the model, not the disease.** SHAP shows which features the model relies on. Features that carry similar information (for example delta power and sample entropy) share credit, so a low rank does not mean a feature is useless.
- **Some settings are still to be confirmed** with the supervisor: the 80:20 split (an older plan said 70:30), the gamma band limit (100 Hz), absolute vs relative band power, and scikit-learn Gradient Boosting vs XGBoost.
- **Fixed threshold.** A probability of 0.5 or more is called "focal". The model makes more false "focal" calls (115) than missed focal recordings (75) on the test set.
- **Not a medical device.** See the warning at the top.

## The EEG Insight dashboard

`app.py` is a Streamlit web app that shows everything above for **one recording at a time**: the two EEG channels, the model's answer with its probability, and a SHAP explanation in plain words. Pick one of the 1,500 test recordings or upload a Bern-Barcelona `.txt` file. Other tabs show the test results, what the model relies on overall, and the limitations. Full guide: [docs/dashboard.md](docs/dashboard.md).

```bash
pip install -r requirements.txt
streamlit run app.py
```

**Online:** <https://eeg-focal-classifier-4sm6quhwpnbehkwwmzpejj.streamlit.app/> (Streamlit Community Cloud, **private**: only people invited by the owner can open it). Step-by-step: [docs/dashboard.md](docs/dashboard.md#put-it-online-free-streamlit-community-cloud).

![EEG Insight: one recording explained](docs/screenshots/1_analyse_example.png)

---

## How to run it

You need Python 3.10 or newer.

### 1. Install the libraries
```bash
pip install -r requirements.txt
```
The saved model was made with scikit-learn 1.9.1. Other versions may refuse to load it or give a warning.

### 2. Get the EEG data (not included here)
The raw EEG files are **not** in this repository. Download them from the official source:

- Bern-Barcelona EEG database, Universitat Pompeu Fabra: <https://www.upf.edu/web/ntsa/downloads>
- Direct repository page (10 zip files, about 80 MB each): <http://hdl.handle.net/10230/42829>

Unzip them into one folder. The files are named like `Data_F_Ind0001.txt` (focal) and `Data_N_Ind0001.txt` (non-focal).

You only need the raw files if you want to re-extract features or predict new recordings. To re-train the models, the extracted features are already here in [`results/full/features.csv`](results/full/features.csv).

### 3. Use the trained model on a recording
```bash
cd scripts
python predict.py "C:/path/to/Data_F_Ind0001.txt"
```
The output looks like this (the number depends on the recording):
```
Model: Gradient Boosting  (research prototype, not a diagnosis)

Data_F_Ind0001.txt: focal  (probability of focal = 0.xx)
```
A probability of 0.5 or more is reported as "focal".

### 4. Re-create everything from scratch (optional)
```bash
cd scripts
python load_and_plot_one_sample.py "C:/path/to/Data_F_Ind0001.txt"     # look at one recording
python make_split.py --data "C:/path/to/eeg/folder"                   # fixed 80:20 split -> split.csv
python extract_features.py --data "C:/path/to/eeg/folder"             # 32 features per file -> features.csv
python train_models.py --features ../results/full/features.csv --out ../results/models
python explain_shap.py                                                  # SHAP plots -> ../results/shap
```
Feature extraction takes about 0.4 s per file (about 50 minutes for all 7,500). Training takes roughly 15 to 30 minutes on a normal laptop. SHAP takes about 10 seconds.

### 5. Open the dashboard
```bash
streamlit run app.py          # from the main folder; opens http://localhost:8501
```
See [docs/dashboard.md](docs/dashboard.md) for what each tab shows and how to let it find the raw EEG files (it can read them straight from the downloaded zips).

### Use the model in your own Python code
```python
import joblib
saved = joblib.load("results/models/best_model.joblib")
model, features = saved["model"], saved["features"]   # features = the 32 column names, in order
# model.predict_proba(table_with_those_32_columns)[:, 1] -> probability of "focal"
```

## What is in this repository

| Folder / file | What it is |
|---|---|
| `app.py` | The EEG Insight dashboard (`streamlit run app.py`) |
| `sample_data/` | 5 example raw recordings (test set, CC BY 4.0) so the online dashboard can show waveforms |
| `.streamlit/config.toml` | Dashboard settings (hides developer buttons, upload limit) |
| `scripts/eeg_data.py` | Finds and reads EEG files, works out the label from the file name |
| `scripts/eeg_features.py` | The 16 feature functions for one channel |
| `scripts/load_and_plot_one_sample.py` | Loads one recording and plots both channels |
| `scripts/make_split.py` | Makes the fixed 80:20 development/test split |
| `scripts/extract_features.py` | Computes the 32 features for every file |
| `scripts/train_models.py` | Tunes, compares and tests six models, saves the best one |
| `scripts/predict.py` | Uses the saved model on new recordings |
| `scripts/explain_shap.py` | Explains the model with SHAP (global and per-recording plots) |
| `results/full/` | `features.csv` (7,500 recordings × 32 features) and `split.csv` |
| `results/models/` | The saved model, result tables and plots |
| `results/shap/` | SHAP plots and tables |
| `docs/` | Longer explanations: `features.md` (data and features), `models.md` (training), `shap.md` (explanations), `dashboard.md` (the dashboard), `screenshots/` |
| `dashboard/` | The dashboard's charts (`charts.py`) and look (`style.css`) |

## Coming next

- **Feature-group comparison:** training on each feature group alone (statistical, Hjorth, band power, spectral shape, entropy) to confirm what SHAP shows.
- **Dashboard user testing:** ask a few people to try EEG Insight and note what is unclear. 

## Data source and citation

The EEG data is the **Bern-Barcelona EEG database**, shared by Universitat Pompeu Fabra under a [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) licence. The feature table in `results/full/` is derived from it. The data providers ask that anyone using it cites:

> Andrzejak RG, Schindler K, Rummel C. Nonrandomness, nonlinear dependence, and nonstationarity of electroencephalographic recordings from epilepsy patients. *Physical Review E*, 86, 046206 (2012). <https://doi.org/10.1103/PhysRevE.86.046206>

Dataset DOI: <https://doi.org/10.34810/data502>
