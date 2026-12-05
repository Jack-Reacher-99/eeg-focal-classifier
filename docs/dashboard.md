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

## Put it online (free, Streamlit Community Cloud)

**Live app (since 5 Dec 2026):** <https://eeg-focal-classifier-4sm6quhwpnbehkwwmzpejj.streamlit.app/>. It is **private**: ask the owner for an invitation (the owner adds you with **Share** → your email).

The app runs online exactly as it is. The raw EEG dataset is **not** needed: predictions and explanations use the saved features, and the 5 example recordings in `sample_data/` give real waveforms (visitors can also download one and upload it).

You do these steps yourself, because they need your own sign-ins (about 10 minutes):

1. Go to <https://share.streamlit.io> and click **Continue with GitHub**. Sign in with the GitHub account that owns this repository.
2. When asked, allow Streamlit to see your **private** repositories (it needs this because the repository is private).
3. Click **Create app** → **Deploy a public app from GitHub** (this is just the name of the form; the visibility is chosen later).
4. Fill in: Repository `Jack-Reacher-99/eeg-focal-classifier`, Branch `main`, Main file path `app.py`. Optionally pick an app URL such as `eeg-insight`.
5. Open **Advanced settings** and choose **Python 3.12**. Click **Deploy**. The first start takes a few minutes while it installs the libraries.
6. **Who can see it.** An app from a private repository is **private by default**: only you can open it. To let someone else in (for example your supervisor), click **Share** (top right of the app) → type their email → **Invite**. They get an email with a link and sign in with Google or a one-time email link. You can only have **one** private app at a time on the free plan.
   Only make it public (**Share** → *Make this app public*) if you are happy for anyone on the internet to see it.

To update the online app later, just push to `main`: it restarts with the new code by itself.

Free apps go to sleep after some days without visitors. Opening the link wakes them up (takes a minute).

More help: [Streamlit docs: deploy](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app) and [share your app](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app).

## Seeing the waveform of test recordings (optional)

The full raw dataset is not in the repository (only 5 example files in `sample_data/`). The dashboard still works without it, because the 32 features of every test recording are saved in `results/full/features.csv`. Only the **signal plot** of a test recording needs the raw file.

In the sidebar, type the folder that holds the raw files. The default is `Downloads/EEG_data` in your home folder. The app looks in that folder and all its sub-folders for:

- loose files such as `Data_F_Ind0001.txt`, and
- the 10 downloaded **zip files**. It reads a recording straight out of the zip, so **you do not need to unzip anything** (handy when the disk is nearly full).

You can also set the folder before starting, e.g. on Windows PowerShell: `$env:EEG_DATA_DIR="D:\EEG_data"; streamlit run app.py`.

## The four tabs

The page opens with a banner (key numbers), the **"Not a diagnostic tool"** notice, and a **📖 Word list** button that explains focal, non-focal, probability, feature and SHAP in plain words. Advanced settings (the raw-data folder) sit in the sidebar, which is closed by default (» arrow, top left).

### 1. 🔍 Analyse

Four numbered steps, top to bottom:

1. **Choose a recording** with the three buttons: **⭐ Examples** (the 5 bundled recordings: a correct focal, a correct non-focal, one of each kind of mistake and one the model is unsure about; 🔴 = focal, 🔵 = non-focal), **🗂️ Test set** (any of the 1,500 test recordings, filter Focal / Non-focal, type to search) or **⬆️ Upload** (one Bern-Barcelona `.txt` file; example files can be downloaded right there). For an uploaded file the app computes the same 32 features as `extract_features.py` (a second or two).
2. **The model's answer**: a red (focal) or blue (non-focal) card with the probability, a blue-to-red scale with a marker, the true class with ✓/✗ when known, and a confidence level in words (very confident, fairly confident, leaning, uncertain). Uploading a file that was in the **training** data gives a warning that the result is too optimistic.
3. **The signal**: both channels in an interactive chart. It opens on the first 5 seconds; drag the handles of the small overview strip to move through all 20 seconds, hover for exact values.
4. **Why did the model say this?** A one-line story (average answer 48% focal → how many features push each way → this recording's answer), the 10 strongest SHAP pushes as a chart (red = towards focal, blue = towards non-focal; computed live with `shap.TreeExplainer`), and the 5 strongest reasons as cards, e.g. *"Irregularity (channel X) · strong push → focal. Value 0.26: lower than about 74% of the training recordings."* An expander lists all 32 values.

![Analyse an example recording](screenshots/1_analyse_example.png)

Uploading a file works the same way:

![Upload a file](screenshots/5_upload_result.png)

### 2. 📊 Performance

Five score tiles (accuracy 87.3%, focal found 90.0%, non-focal found 84.7%, macro F1 0.873, ROC-AUC 0.938), an interactive confusion matrix in plain words (correct / false alarm / missed), and the six models compared. ROC curves, cross-validation and the full table are in an expander. Numbers come from the files saved by `train_models.py`.

![Performance](screenshots/2_performance.png)

### 3. 🧩 What it learned

Global SHAP importance from `explain_shap.py`: a one-sentence summary, the share per kind of measurement (entropy 33%, band power 31%, ...), per channel (X 53%, Y 47%), and the 8 most important measurements as cards with "higher → more focal" or "lower → more focal" badges. The beeswarm and dependence plots (for the report) are in an expander.

![What it learned](screenshots/3_what_it_learned.png)

### 4. ℹ️ About

The full disclaimer, what the project is, how it works, the limitations, the data and its citation, and general epilepsy facts from the [WHO fact sheet](https://www.who.int/news-room/fact-sheets/detail/epilepsy), kept separate from the model's output.

![About](screenshots/4_about.png)

### On a phone

The layout stacks into one column and the banner gets smaller.

<img src="screenshots/6_phone.png" width="300" alt="EEG Insight on a phone">

## How the code is organised

| File | What it does |
|---|---|
| `app.py` | The page. In order: **0** paths, imports and the plain-language texts (feature names, word list); **1** loading the model, `features.csv` and result tables once (`st.cache_resource` / `st.cache_data`, because Streamlit re-runs the file after every click) and finding raw files in folders and zips; **2** turning SHAP numbers into reason cards; **3** the page itself: banner, notice, sidebar and the four tabs. |
| `dashboard/charts.py` | The interactive Plotly charts: signal, SHAP pushes, feature groups, model comparison, confusion matrix. |
| `dashboard/style.css` | The look: banner, notice, pill-shaped tabs, verdict card, reason cards, score tiles, phone layout. |
| `.streamlit/config.toml` | Theme (indigo accent, light background, Inter font, rounded corners), hides developer buttons, no usage statistics, 5 MB upload limit. |
| `scripts/eeg_data.py`, `scripts/eeg_features.py` | Reused unchanged, so the dashboard computes exactly the same features as training. |

Colours: red `#e0533d` always means "towards focal" and blue `#2f6fd6` "towards non-focal"; the pair was checked to stay distinguishable for colour-blind readers, and every colour also comes with a word or arrow.

## Testing done (5 Dec 2026)

- Started with `streamlit run app.py` (Streamlit 1.68, scikit-learn 1.9.1, shap 0.54, plotly 7.2) and clicked through all four tabs in a headless browser, on a desktop and a phone-sized screen: no errors. All 5 examples and the upload work.
- Test recordings with raw files read from the two zips `Data_F_Ind_1501_2250.zip` and `Data_N_Ind_1_750.zip`: waveform shown, probabilities match `shap_examples.csv` (e.g. Data_F_Ind2226: 94% focal).
- Uploaded `Data_F_Ind1501.txt`: features computed, 100% focal, and the "was in the training data" warning appears (it is in the development set).
- With no raw data folder: prediction and explanation still shown, with a note that the waveform is missing.
- Memory: about 400 MB for the running app.

## Ideas for later

- Let the user change the 0.5 threshold and see how recall and specificity change.
- User testing with a few people, to check the plain-language text is clear.
