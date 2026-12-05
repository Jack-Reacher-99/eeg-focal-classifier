# Step 4: explaining the model with SHAP

## How to run
In a terminal, inside the `scripts` folder:
```bash
pip install shap
python explain_shap.py
```
- It takes about 10 seconds and uses little memory. It only needs `results/full/features.csv` and `results/models/best_model.joblib` (no raw EEG files).
- All outputs go to `results/shap/` and add up to under 2 MB.

## What SHAP is, in simple words
For one recording, the model starts from an average score (the **base value**, here 48% focal) and each of the 32 features **pushes** the score up (towards focal) or down (towards non-focal). A SHAP value is the size of that push. The pushes always add up exactly to the model's final answer, and the script checks this (largest error 2e-14, so effectively zero).

- We use `shap.TreeExplainer`, which is exact and fast for tree models like Gradient Boosting.
- We explain the **1,500 test recordings**, which the model never saw in training.
- Units: SHAP works in **log-odds**, the model's raw score. 0 means 50/50. +1 is a fairly strong push towards focal, -1 towards non-focal. The waterfall titles also show the probability.

## Output files (`results/shap/`)

| File | What it shows |
|---|---|
| `shap_bar.png` | Global importance: the average size of each feature's push |
| `shap_beeswarm.png` | One dot per recording per feature. Colour = feature value (red high, blue low). Right of the line = pushes towards focal |
| `shap_groups.png` | Importance added up per feature group and per channel |
| `shap_dependence_top4.png` | For the 4 top features: the feature's value against its push |
| `shap_waterfall_*.png` | One recording each: how the model got from 48% to its answer |
| `shap_importance.csv`, `shap_importance_groups.csv` | The numbers behind the bar and group charts |
| `shap_examples.csv` | The 4 explained recordings with their 3 strongest pushes |
| `shap_values_test.csv` | All SHAP values for the 1,500 test recordings (for the dashboard) |

## Results

### Global: which features the model relies on

| Rank | Feature | Share of importance | Direction |
|---|---|---|---|
| 1 | X_sample_entropy | 13.8% | lower value -> more focal |
| 2 | Y_sample_entropy | 11.8% | lower value -> more focal |
| 3 | X_power_beta | 5.8% | low beta power -> more focal |
| 4 | X_power_gamma | 5.1% | higher gamma power -> more focal |
| 5 | Y_power_beta | 4.8% | low beta power -> more focal |
| 6 | X_dominant_freq | 4.6% | mixed (non-linear) |
| 7 | Y_power_gamma | 4.0% | higher -> more focal |
| 8 | Y_permutation_entropy | 4.0% | higher -> more focal |

By feature group: **nonlinear entropy 33%** (only 4 features, so by far the strongest per feature), band power 31% (10 features), spectral shape 14%, Hjorth 13%, statistical 9%. The two channels matter about equally (X 53%, Y 47%).

### What this means, in simple words
- **Sample entropy is the model's main clue.** It measures how unpredictable a signal is. Focal recordings have *lower* sample entropy (median 0.30 vs 0.41 for non-focal), meaning they are more regular and repetitive. The dependence plot shows an almost straight line: the lower the sample entropy, the stronger the push towards focal.
- **This makes sense.** The paper that published this database (Andrzejak et al., 2012) found that focal signals are *less random and more nonlinearly structured* than non-focal ones. Many later studies on the same data also report entropy features as the best separators. So the model is using a known, physiologically meaningful difference, not a strange artefact.
- **Band power helps second.** Higher gamma power and lower beta power push towards focal. Fast (gamma) activity near the seizure onset zone is reported in the epilepsy literature, so this is plausible too.
- **Delta power is NOT high on the list (rank 20 and 24),** even though focal recordings have about twice the median delta power. This is not a contradiction. Delta power, sample entropy and dominant frequency carry overlapping information (slow, regular signals have both high delta power and low entropy). When features overlap, SHAP shares the credit between them, and the trees mostly picked sample entropy. So "low SHAP" means "not needed once the others are known", not "useless".
- **Simple statistics (mean, std, Hjorth activity) matter least.** That is reassuring: the model is not just looking at how loud the signal is.

### Local: four example recordings
| Example | File | True | Model says | Strongest pushes (log-odds) |
|---|---|---|---|---|
| Typical correct focal | Data_F_Ind2226 | focal | 94% focal | X_sample_entropy +1.46, Y_sample_entropy +1.01, X_hjorth_mobility -0.46 |
| Typical correct non-focal | Data_N_Ind0620 | non-focal | 4% focal | X_spectral_entropy -1.15, Y_power_gamma -0.65, Y_spectral_entropy -0.62 |
| Non-focal wrongly called focal | Data_N_Ind3272 | non-focal | 100% focal | Y_sample_entropy +1.75, X_sample_entropy +1.50, X_power_gamma +1.23 |
| Focal the model missed | Data_F_Ind2025 | focal | 1% focal | X_dominant_freq -0.98, Y_dominant_freq -0.94, Y_power_gamma -0.85 |

- "Typical" means the correct recording whose probability is closest to the middle of its group, so these are not hand-picked easy cases. For the two mistakes we show the most confident one.
- The **wrong "focal" call** happened because that non-focal recording had very low entropy and high gamma, so it simply *looked* focal by the model's main rules. This is a useful honest example for the report: the explanation shows *why* the model was fooled.
- The **missed focal** recording had an unusual dominant frequency and low gamma power, which outweighed its entropy.

## Things to mention in the report
- SHAP shows what the **model** uses, not what causes epilepsy. Correlated features share credit, so read groups together rather than over-interpreting a single rank.
- Explanations are on the test set only. Remember the recording-level split limitation (same 5 patients in development and test).
- Possible extra: compare with a Logistic Regression explained by `shap.LinearExplainer`, and run the planned feature-group comparison (train on each group alone) to check that entropy features alone already do well.
