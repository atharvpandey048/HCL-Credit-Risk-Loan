# Credit Risk and Loan Default Prediction

HCLTech AI & ML capstone project. One loan application dataset, two models:

1. **Classifier**: will the loan default? (`loan_default`)
2. **Regressor**: what is the risk score from 0 to 100? (`credit_risk_score`)

It includes a data quality audit, leak-free pipelines, a notebook answering 102 guided questions, and a Streamlit dashboard.

> Student project. The models are weak (see Results) and must not be used for real lending decisions.

## Workflow
Raw data → audit → cleaning → exploration → feature engineering → model comparison → tuning → dashboard

- **Cleaning:** 66 duplicates removed, income text converted to numbers, five date formats parsed, impossible values handled ([log](reports/data_quality_log.md)).
- **Features added:** loan-to-income, collateral-to-loan, debt ratio × inquiries.
- **No leakage:** neither target is used as an input; imputers and scalers are fitted on training data only.
- **Models:** Logistic Regression, Linear Regression, Decision Tree, Random Forest, KNN, Naive Bayes.

## Results (held-out test set)
| Task | Final model | Measure | Result | Target | Met |
|---|---|---|---|---|---|
| Classification | Logistic Regression (balanced, threshold 0.46) | Accuracy | 0.62 | ≥ 0.84 | No |
| | | ROC-AUC | 0.63 | ≥ 0.80 | No |
| | | Default recall | 0.60 | ≥ 0.65 | No |
| Regression | Linear Regression | R² | 0.07 | ≥ 0.72 | No |
| | | RMSE | 10.9 | ≤ 9.0 | No |

About 80% of loans do not default, so a model that always predicts "no default" already scores 0.80 accuracy. That is why recall and ROC-AUC matter more here. The reasons for the missed targets are in the [gap analysis](reports/gap_analysis.md).

| Class balance | ROC curves |
|---|---|
| ![Class balance](reports/figures/class_balance.png) | ![ROC curves](reports/figures/roc_curves.png) |
| **Actual vs predicted risk score** | **Top features (Random Forest regressor)** |
| ![Actual vs predicted](reports/figures/actual_vs_predicted.png) | ![Feature importance](reports/figures/feature_importance.png) |

## Project structure
    app/app.py          Streamlit dashboard
    models/             saved pipelines
    notebooks/          solution notebook
    reports/            data quality log, gap analysis, figures
    requirements.txt    library versions

## How to run
Requires Python 3.12 or newer. The dataset is not included: create a `data` folder and put `finance_credit_risk.csv` in it.

    pip install -r requirements.txt
    jupyter notebook notebooks/finance_ML_Project_SOLUTION.ipynb
    streamlit run app/app.py

## Limitations and future work
- The available columns carry little predictive signal.
- Incomes mix `$` and `INR` with no exchange rate.
- Fairness across groups has not been tested.
- Better inputs such as repayment history and verified income are the next step.
