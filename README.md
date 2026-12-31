# Credit Risk and Loan Default Prediction

An HCLTech AI/ML capstone project for exploring loan-default classification and credit-risk-score regression. It includes a data-quality audit, a guided solution notebook, additional cross-validation experiments, saved model pipelines, and a Streamlit dashboard.

> **Educational demo only.** The models have weak predictive performance and are not suitable for real lending decisions, credit approval, or pricing.

## What the project does

- **Classification:** estimate the `loan_default` class.
- **Regression:** estimate `credit_risk_score` on a 0–100 scale.
- **Dashboard:** enter an applicant profile and view a model score, risk score, and review guidance. The classifier output is not a calibrated probability.

The solution notebook documents data exploration and modeling. The additional experiments notebook compares five classifiers and three regressors using five-fold cross-validation on the training split only.

## Data and preprocessing

The GitHub repository does not include `data/finance_credit_risk.csv`. Obtain the project dataset separately and place it at that path before running either notebook or the dashboard.

The notebooks remove duplicate rows; parse text-formatted income; normalize known category typos and casing; parse the supported application-date formats; mark impossible values as missing; and derive `loan_to_income`, `collateral_to_loan`, and `dti_x_inquiries`.

Neither `loan_default` nor `credit_risk_score` is used as an input. In the additional experiments, imputation, fold-specific credit-score clipping, and scaling are fitted inside the scikit-learn CV pipelines. Those experiments use five-fold CV on training rows only; the held-out split is not used to select or tune models, and no oversampling is performed. The saved models and original held-out results are not replaced by the additional experiments.

See the [data quality log](reports/data_quality_log.md) for cleaning counts and the [gap analysis](reports/gap_analysis.md) for all additional CV results and limitations.

## Results

### Existing solution: held-out test set

These are the existing solution notebook results; they are kept separate from the additional training-split CV results below.

| Task | Existing final model | Measure | Result | Target | Met |
|---|---|---:|---:|---:|---|
| Classification | Logistic Regression (balanced, threshold 0.46) | Accuracy | 0.62 | ≥ 0.84 | No |
| Classification | Logistic Regression (balanced, threshold 0.46) | ROC-AUC | 0.63 | ≥ 0.80 | No |
| Classification | Logistic Regression (balanced, threshold 0.46) | Default recall | 0.60 | ≥ 0.65 | No |
| Regression | Linear Regression | R² | 0.07 | ≥ 0.72 | No |
| Regression | Linear Regression | RMSE | 10.9 | ≤ 9.0 | No |

### Additional experiments: five-fold training CV

| Task | Best model by metric | CV metric (mean ± sample SD) | Target | Met |
|---|---|---:|---:|---|
| Classification | Logistic Regression | ROC-AUC 0.6043 ± 0.0214 | ≥ 0.80 | No |
| Regression | Ridge | R² 0.0762 ± 0.0186 | ≥ 0.72 | No |

Full CV tables, including the other requested metrics, are in the [gap analysis](reports/gap_analysis.md). The additional experiments do not establish held-out or production performance.

About 80% of the loans do not default, so a model that always predicts "no default" can achieve about 0.80 accuracy. Accuracy alone is therefore misleading; ROC-AUC and default recall should also be considered.

| Class balance | ROC curves |
|---|---|
| ![Class balance](reports/figures/class_balance.png) | ![ROC curves](reports/figures/roc_curves.png) |
| **Actual vs. predicted risk score** | **Top features (Random Forest regressor)** |
| ![Actual vs predicted](reports/figures/actual_vs_predicted.png) | ![Feature importance](reports/figures/feature_importance.png) |

## Repository contents

| Path | Description |
|---|---|
| `app/app.py` | Streamlit educational dashboard |
| `models/` | Existing saved classifier and regressor pipelines |
| `notebooks/finance_ML_Project_SOLUTION.ipynb` | Guided solution and original model results |
| `notebooks/extra_experiments.ipynb` | Requested five-fold CV comparisons |
| `reports/data_quality_log.md` | Data cleaning audit |
| `reports/gap_analysis.md` | Performance gaps and additional experiment results |
| `reports/figures/` | Charts used in the project documentation |
| `requirements.txt` | Python package versions |

## Setup

Use Python 3.12 or newer. From the repository root, create and activate a virtual environment, then install the pinned dependencies:

```shell
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Place the dataset at `data/finance_credit_risk.csv`, then run the notebook(s) from the repository root:

```shell
jupyter notebook notebooks/finance_ML_Project_SOLUTION.ipynb
jupyter notebook notebooks/extra_experiments.ipynb
```

To open the dashboard:

```shell
streamlit run app/app.py
```

## Limitations

- The available columns have little predictive signal; all stated project targets remain unmet.
- Income values mix currencies (including USD and INR) without a conversion rate.
- The data is synthetic and noisy; results should not be generalized to real applicants.
- Fairness across demographic groups has not been evaluated.
- More useful future inputs would include repayment history, verified income in a consistent currency, and existing debt balances.
