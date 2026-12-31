# Gap analysis
All five targets were missed (see README).

**Evidence**
- Five classifiers reach ROC-AUC 0.53 to 0.63. Tuning and class weighting did not close the gap.
- No input is strongly related to either target (largest correlation with risk score is about 0.17).
- Regressors are barely better than predicting the average (RMSE 10.86 vs 11.29).
- The learning curve is nearly flat, so more rows of the same columns are unlikely to help much.

**Likely reason:** the available columns carry limited information, and the data is synthetic and noisy.

**What could help:** repayment history over time, verified income in one currency, existing loan balances, bank transaction behaviour, and consistent data entry.

**Use:** not production-ready. At most, a student demo or an aid for manual review.

## Additional experiments
The requested models were evaluated with five-fold cross-validation on the 4,400-row training split only; the 20% holdout was not scored or used for model selection. Imputation, fold-specific credit-score clipping, and scaling are fitted inside each pipeline. Neither target is used as an input, and no resampling is used.

**Classification (mean ± sample SD across folds):**

| Model | ROC-AUC | Accuracy | Default recall |
|---|---:|---:|---:|
| Logistic Regression | 0.6043 ± 0.0214 | 0.5961 | 0.5380 |
| Extra Trees | 0.5908 ± 0.0285 | 0.8018 | 0.0023 |
| Gradient Boosting | 0.5886 ± 0.0307 | 0.7959 | 0.0253 |
| SVM | 0.5706 ± 0.0258 | 0.6359 | 0.4054 |
| HistGradientBoosting | 0.5571 ± 0.0166 | 0.7889 | 0.0288 |

**Regression (mean ± sample SD across folds):**

| Model | R² | RMSE |
|---|---:|---:|
| Ridge | 0.0762 ± 0.0186 | 11.8894 |
| Gradient Boosting | 0.0657 ± 0.0177 | 11.9571 |
| SVR | 0.0611 ± 0.0133 | 11.9870 |

The best cross-validated ROC-AUC (0.6043) remains below the 0.80 target, and the best R² (0.0762) remains below the 0.72 target. These training-CV estimates do not replace or alter the saved models or existing held-out results.
