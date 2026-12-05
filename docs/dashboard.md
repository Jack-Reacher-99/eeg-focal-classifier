# EEG Insight: the dashboard (step 5)

`app.py` is a small web app made with [Streamlit](https://streamlit.io). It puts the whole project on one screen: choose a recording, see its signal, see the model's answer, and see **why** the model gave that answer.

> ⚠️ **Research prototype, not a diagnostic tool.** Non-focal does not mean healthy (every recording is from a person with epilepsy), and the model learned from only 5 patients. The dashboard shows this warning on every page.

## How to start it

From the main folder of the repository (the one with `app.py` in it):

```bash
pip install -r requirements.txt     # only the first time
streamlit run app.py
```

Your browser opens at <http://localhost:8501>. To stop the app, press **Ctrl+C** in the terminal.

It uses about 400 MB of memory and starts in a few seconds, so it runs fine on an 8 GB laptop. Nothing is sent to the internet: everything runs on your own computer.

## Seeing the waveform of test recordings (optional)

The raw EEG files are not in the repository. The dashboard still works without them, because the 32 features of every test recording are saved in `results/full/features.csv`. Only the **signal plot** of a test recording needs the raw file.

In the sidebar, type the folder that holds the raw files. The default is `Downloads/EEG_data` in your home folder. The app looks in that folder and all its sub-folders for:

- loose files such as `Data_F_Ind0001.txt`, and
- the 10 downloaded **zip files**. It reads a recording straight out of the zip, so **you do not need to unzip anything** (handy when the disk is nearly full).

You can also set the folder before starting, e.g. on Windows PowerShell: `$env:EEG_DATA_DIR="D:\EEG_data"; streamlit run app.py`.

## The four tabs

### 1. 🔍 Analyse a recording

Choose **Pick a test recording** (one of the 1,500 recordings the model never saw while learning; *Interesting examples* lists one correct focal, one correct non-focal and one of each kind of mistake) or **Upload a .txt file** (one Bern-Barcelona style file: 10,240 lines, two numbers per line). For an uploaded file the app computes the same 32 features as `extract_features.py` (takes a second or two).

The page then shows:

1. **The signal**: channel X and channel Y. The slider picks which part of the 20 seconds to show.
2. **The model's answer**: focal or non-focal, the probability of focal, and (for database files) the true class and whether the model was right. Between 40% and 60% the app says the model is uncertain. If you upload a file that was in the **training** data, it warns you that the result is too optimistic.
3. **Why**: the model starts at its average answer (48% focal) and each of the 32 features pushes the score up (towards focal, red bars) or down (towards non-focal, blue bars). These pushes are SHAP values, computed live with `shap.TreeExplainer` for this one recording. Next to the chart, the 5 strongest pushes are written as sentences, e.g. *"Channel X: how irregular the signal is (sample entropy) = 0.26, lower than about 74% of the training recordings. This strongly pushed the answer towards focal."* An expander lists all 32 values.

![Analyse a test recording](screenshots/1_analyse_test_recording.png)

Uploading a file works the same way:

![Upload a file](screenshots/5_upload_file.png)

### 2. 📊 Model results

Test-set scores of the chosen Gradient Boosting model (accuracy 87.3%, recall 90.0%, specificity 84.7%, macro F1 0.873, ROC-AUC 0.938), the confusion matrix, the ROC curves and the table comparing all six models. These come from the files saved by `train_models.py`.

![Model results](screenshots/2_model_results.png)

### 3. 🧩 What the model relies on

Global SHAP importance from `explain_shap.py`: share per feature group (entropy 33%, band power 31%, ...), per channel (X 53%, Y 47%), and the 10 most important features in plain words, with whether a higher value means "more focal" or "more non-focal". The beeswarm and dependence plots are in an expander.

![Global explanation](screenshots/3_global_explanation.png)

### 4. ℹ️ About

What the project is, the data and its citation, the limitations, and general epilepsy facts from the [WHO fact sheet](https://www.who.int/news-room/fact-sheets/detail/epilepsy), kept separate from the model's output.

![About](screenshots/4_about.png)

## How the code is organised

Everything is in `app.py`, in this order:

| Part | What it does |
|---|---|
| 0. Paths | Finds the `results/` folder and imports `parse_eeg_text` (from `scripts/eeg_data.py`) and `extract_channel_features` (from `scripts/eeg_features.py`), so the dashboard uses exactly the same code as training. |
| 1. Loading | Loads the model, `features.csv` and the result tables once (`st.cache_resource` / `st.cache_data`), because Streamlit re-runs the whole file after every click. Also builds the list of raw files in the data folder and inside its zips. |
| 2. Drawing | Small matplotlib functions: the signal plot, the push (SHAP) bar chart, the group-share chart. |
| 3. Words | Turns SHAP numbers into sentences ("strongly / moderately / slightly", "higher / lower than X% of the training recordings"). |
| 4. The page | The title, warning, sidebar and the four tabs. |

`.streamlit/config.toml` hides Streamlit's developer buttons, turns off usage statistics and limits uploads to 5 MB.

## Testing done (5 Dec 2026)

- Started with `streamlit run app.py` (Streamlit 1.68, scikit-learn 1.9.1, shap 0.54) and clicked through all four tabs in a headless browser: no errors.
- Test recordings with raw files read from the two zips `Data_F_Ind_1501_2250.zip` and `Data_N_Ind_1_750.zip`: waveform shown, probabilities match `shap_examples.csv` (e.g. Data_F_Ind2226: 94% focal).
- Uploaded `Data_F_Ind1501.txt`: features computed, 100% focal, and the "was in the training data" warning appears (it is in the development set).
- With no raw data folder: prediction and explanation still shown, with a note that the waveform is missing.
- Memory: about 400 MB for the running app.

## Ideas for later

- A hosted demo (e.g. Streamlit Community Cloud). The repository is private for now, so this needs a decision first.
- Let the user change the 0.5 threshold and see how recall and specificity change.
- User testing with a few people, to check the plain-language text is clear.
