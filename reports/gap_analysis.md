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
