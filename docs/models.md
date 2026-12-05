# Step 3: training and comparing the models

## How to run
In a terminal, inside the `scripts` folder:
```bash
python train_models.py --features ../results/full/features.csv --out ../results/models --quick   # about 2 min, checks it works
python train_models.py --features ../results/full/features.csv --out ../results/models           # the real run
```
- The real run took about 14 minutes of CPU time here. On your laptop expect roughly 15 to 30 minutes with the default `--jobs 1`. It uses little memory and writes under 1 MB.
- The finished results are already in `results/models/`, so you only need to run it again if the features or models change.

## What the script does
1. Takes the 6,000 **development** files and keeps the 1,500 **test** files locked away.
2. For each model, tries a few settings using **5-fold stratified cross-validation** on the development files only. Each file is used for checking exactly once, and each fold keeps 50% focal / 50% non-focal.
3. Scaling (StandardScaler) is inside a Pipeline, so it only ever learns from the training part of each fold. This avoids leakage.
4. Picks the best model by its cross-validation macro F1. The test set takes no part in that choice.
5. Tests every tuned model **once** on the 1,500 test files.

## Results (seed 42)
**Cross-validation on the development set (mean of 5 folds)**

| Model | Macro F1 | ROC-AUC | Best settings |
|---|---|---|---|
| Gradient Boosting | **0.868** ± 0.004 | **0.943** | 300 trees, depth 5, learning rate 0.1 |
| SVM (RBF) | 0.850 ± 0.008 | 0.925 | C = 10, gamma = scale |
| Random Forest | 0.850 ± 0.011 | 0.928 | max depth 20, min leaf 1 |
| KNN | 0.805 ± 0.010 | 0.887 | k = 5, distance weights |
| Logistic Regression | 0.766 ± 0.010 | 0.837 | C = 10 |
| Dummy (baseline) | 0.333 | 0.500 | always says "non-focal" |

**Test set, used once (1,500 files)**

| Model | Accuracy | Precision | Recall (sensitivity) | Specificity | Macro F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **Gradient Boosting (chosen)** | **0.873** | **0.854** | **0.900** | **0.847** | **0.873** | **0.938** |
| Random Forest | 0.852 | 0.829 | 0.887 | 0.817 | 0.852 | 0.932 |
| SVM | 0.841 | 0.829 | 0.859 | 0.823 | 0.841 | 0.917 |
| KNN | 0.800 | 0.793 | 0.812 | 0.788 | 0.800 | 0.891 |
| Logistic Regression | 0.777 | 0.761 | 0.809 | 0.745 | 0.777 | 0.845 |
| Dummy | 0.500 | 0.000 | 0.000 | 1.000 | 0.333 | 0.500 |

Gradient Boosting confusion matrix on the test set: 675 of 750 focal files found (75 missed), 635 of 750 non-focal files correct (115 wrongly called focal).

## What this means, in simple words
- Every real model is far better than the dummy baseline (50%), so the 32 features carry real information about focal vs non-focal.
- **Gradient Boosting is the best**: about 87 out of 100 test recordings are classified correctly. It finds 90% of focal recordings and correctly clears 85% of non-focal ones.
- The test scores are very close to the cross-validation scores, so the model did not just memorise the development data.
- The tree models (Gradient Boosting, Random Forest) and the SVM handle the curved, non-linear patterns in the features. Logistic Regression draws a straight line, which is why it is weakest of the real models.
- Mistakes lean towards calling non-focal recordings focal (115) rather than missing focal ones (75).

## Things to mention in the report
- **Recording-level split, not patient-level.** The database has no patient IDs and all recordings come from 5 patients, so the same patient appears in both development and test sets. Scores may be higher than they would be on a brand-new patient. State this as a limitation.
- Gradient Boosting's best settings are at the edge of the grid (most trees, deepest). A slightly bigger grid might gain a little more. Fine to leave as is or try later.
- Still to confirm with the supervisor: 80:20 vs 70:30 split, and sklearn Gradient Boosting vs XGBoost. The script uses 80:20 and sklearn Gradient Boosting.
- The SVM is wrapped in `CalibratedClassifierCV` so it can give a probability of "focal" (needed for ROC curves and the dashboard).

## Output files (`results/models/`)
`cv_results.csv`, `best_params.csv`, `test_results.csv`, `cv_comparison.png`, `roc_curves_test.png`, `confusion_matrix_Gradient_Boosting.png`, `best_model.joblib` (0.4 MB).

Load the saved model later (for SHAP or the dashboard):
```python
import joblib
saved = joblib.load("../results/models/best_model.joblib")
model, features = saved["model"], saved["features"]   # model is a full Pipeline
```

## Next steps
- Done: SHAP explanations for Gradient Boosting, see [shap.md](shap.md).
- Compare feature groups (statistical, Hjorth, frequency, entropy) on their own and combined.
