from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
clf = joblib.load(ROOT / "models/classifier.pkl")
reg = joblib.load(ROOT / "models/regressor.pkl")

st.set_page_config(
    page_title="CreditScope | Loan Risk Intelligence",
    page_icon="CS",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --ink: #171710;
        --muted: #6f6a62;
        --cream: #fffdf7;
        --line: #e8e4d8;
        --gold: #d48b29;
        --gold-light: #f1d47e;
        --violet: #7657f4;
        --blue: #5d86ec;
    }

    html, body, [class*="css"] {
        font-family: "DM Sans", sans-serif;
        color: var(--ink);
    }

    .stApp {
        background:
            radial-gradient(circle at 5% 12%, rgba(245, 189, 105, 0.14), transparent 24rem),
            linear-gradient(135deg, #fffefa 0%, #fffdf7 58%, #fff 100%);
    }

    [data-testid="stHeader"] {
        background: transparent;
        height: 0;
    }

    [data-testid="stToolbar"] { display: none; }
    [data-testid="stSidebar"] { display: none; }
    .block-container {
        max-width: 1180px;
        padding: 1.2rem 2.5rem 4rem;
    }

    .topbar {
        height: 64px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-bottom: 1px solid rgba(232, 228, 216, 0.75);
        margin-bottom: 42px;
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 11px;
        font-family: "Manrope", sans-serif;
        font-size: 19px;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .brand-mark {
        width: 40px;
        height: 40px;
        border-radius: 50%;
        display: grid;
        place-items: center;
        background: linear-gradient(135deg, #e6aa3a 0%, #f5cf72 100%);
        color: #1d1b11;
        font-size: 18px;
        box-shadow: 0 8px 18px rgba(211, 160, 61, 0.16);
    }
    .nav-button {
        border: 1px solid #e2ded2;
        background: rgba(255, 255, 255, 0.82);
        border-radius: 999px;
        padding: 12px 20px;
        color: #34332d;
        font-weight: 700;
        font-size: 14px;
    }

    .hero {
        min-height: 470px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        position: relative;
        margin: 0 0 34px;
    }
    .hero:before {
        content: "";
        position: absolute;
        width: 680px;
        height: 680px;
        border: 1px solid rgba(238, 232, 216, 0.48);
        border-radius: 50%;
        z-index: -1;
    }
    .eyebrow {
        border: 1px solid #ddd8c6;
        background: rgba(255, 255, 255, 0.72);
        border-radius: 999px;
        padding: 7px 14px;
        color: #8b671f;
        font-size: 13px;
        font-weight: 600;
        margin-bottom: 26px;
    }
    .hero h1 {
        max-width: 820px;
        margin: 0;
        font-family: "Manrope", sans-serif;
        font-size: clamp(48px, 6vw, 74px);
        line-height: 1.02;
        letter-spacing: -4.8px;
        font-weight: 800;
    }
    .gradient-text {
        background: linear-gradient(90deg, #7954f6 5%, #6e69ee 45%, #3c98df 92%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-copy {
        max-width: 650px;
        margin: 24px auto 28px;
        color: #71694f;
        font-size: 18px;
        line-height: 1.7;
    }

    .feature-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 16px;
        width: 100%;
        margin: 2px 0 18px;
    }
    .feature-card {
        min-height: 118px;
        background: rgba(255, 255, 255, 0.82);
        border: 1px solid #ebe7dc;
        border-radius: 22px;
        padding: 21px 22px;
        display: flex;
        align-items: flex-start;
        gap: 14px;
        text-align: left;
        box-shadow: 0 12px 30px rgba(93, 76, 38, 0.05);
        transition: transform .2s ease, box-shadow .2s ease;
    }
    .feature-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 18px 38px rgba(93, 76, 38, 0.09);
    }
    .feature-icon {
        width: 48px;
        height: 48px;
        flex: 0 0 48px;
        border-radius: 50%;
        display: grid;
        place-items: center;
        background: #f2f0ff;
        color: #735bf2;
        font-size: 20px;
    }
    .feature-card strong {
        display: block;
        font-family: "Manrope", sans-serif;
        font-size: 20px;
        background: linear-gradient(90deg, #7954f6, #4e89e8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .feature-card span {
        display: block;
        color: #716958;
        font-size: 13px;
        margin-top: 5px;
        line-height: 1.45;
    }

    [data-testid="stTabs"] {
        background: rgba(255, 255, 255, 0.72);
        border: 1px solid #ebe7dc;
        border-radius: 24px;
        padding: 8px 16px 20px;
        box-shadow: 0 18px 50px rgba(94, 78, 43, 0.07);
    }
    [data-testid="stTab"] {
        color: #777165;
        font-weight: 700;
        border-radius: 12px;
    }
    [data-testid="stTab"][aria-selected="true"] {
        color: #2a2923;
        background: #f5f1e6;
    }

    .section-card {
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid #ebe7dc;
        border-radius: 18px;
        padding: 18px;
        margin: 6px 0 14px;
    }
    .section-card h3 {
        margin: 0 0 4px;
        font-family: "Manrope", sans-serif;
        font-size: 18px;
    }
    .section-card p {
        margin: 0;
        color: #81796a;
        font-size: 13px;
    }

    [data-testid="stForm"] {
        border: 0;
        background: transparent;
        padding: 4px 0;
    }
    .stNumberInput input, .stSelectbox div[data-baseweb="select"] > div,
    .stTextInput input {
        background: #fff !important;
        border: 1px solid #e7e3d8 !important;
        border-radius: 12px !important;
        min-height: 44px;
    }
    .stButton > button {
        width: 100%;
        min-height: 52px;
        border: 0;
        border-radius: 14px;
        background: linear-gradient(100deg, #b57b25 0%, #ddb34d 52%, #f4d47a 100%);
        color: #1e1b12;
        font-family: "Manrope", sans-serif;
        font-size: 15px;
        font-weight: 800;
        box-shadow: 0 12px 24px rgba(190, 140, 48, 0.18);
        transition: transform .18s ease, box-shadow .18s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 16px 30px rgba(190, 140, 48, 0.25);
        border: 0;
        color: #1e1b12;
    }

    [data-testid="stMetric"] {
        background: #fff;
        border: 1px solid #ebe7dc;
        border-radius: 18px;
        padding: 18px;
        box-shadow: 0 10px 26px rgba(96, 79, 42, 0.06);
    }
    [data-testid="stMetricLabel"] { color: #777166; }
    [data-testid="stMetricValue"] {
        font-family: "Manrope", sans-serif;
        color: #24231e;
    }

    [data-testid="stTable"] {
        border: 1px solid #ebe7dc;
        border-radius: 16px;
        overflow: hidden;
        background: #fff;
    }
    [data-testid="stTable"] thead tr th {
        background: #f7f4ea;
        color: #625d51;
    }

    .demo-warning {
        border: 1px solid #ead9a9;
        background: #fffaf0;
        color: #806b3f;
        border-radius: 14px;
        padding: 12px 14px;
        font-size: 13px;
        margin-bottom: 16px;
    }

    @media (max-width: 900px) {
        .block-container { padding: 1rem 1.2rem 3rem; }
        .topbar { margin-bottom: 20px; }
        .hero { min-height: 410px; }
        .hero h1 { letter-spacing: -3px; }
        .hero:before { width: 430px; height: 430px; }
        .feature-grid { grid-template-columns: 1fr; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="topbar">
      <div class="brand"><div class="brand-mark">CS</div><span>creditscope</span></div>
      <div class="nav-button">Loan risk assessment &nbsp; ↗</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
      <div class="eyebrow">Clear signals. Better decisions.</div>
      <h1>See risk before the <span class="gradient-text">loan happens.</span></h1>
      <p class="hero-copy">CreditScope turns applicant details into a clear default-risk score and an actionable review recommendation.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="feature-grid">
      <div class="feature-card"><div class="feature-icon">◎</div><div><strong>1 smart score</strong><span>one combined view of application risk</span></div></div>
      <div class="feature-card"><div class="feature-icon">≡</div><div><strong>2 model insights</strong><span>default probability and 0–100 risk score</span></div></div>
      <div class="feature-card"><div class="feature-icon">✓</div><div><strong>0 guesswork</strong><span>transparent threshold-based guidance</span></div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="demo-warning"><b>Student demo:</b> model accuracy is limited '
    "(ROC-AUC ~0.63, R² ~0.07). Not for real lending decisions.</div>",
    unsafe_allow_html=True,
)

predict_tab, results_tab = st.tabs(["Risk assessment", "Model results"])

with predict_tab:
    st.markdown(
        '<div class="section-card"><h3>Applicant profile</h3>'
        "<p>Complete the details below, then run a new assessment.</p></div>",
        unsafe_allow_html=True,
    )

    v = {}
    num = [
        ("age", "Age", 18, 100, 45),
        ("years_employed", "Years employed", 0.0, 40.0, 7.0),
        ("annual_income", "Annual income", 1000, 1100000, 53000),
        ("credit_score", "Credit score", 300, 900, 650),
        ("existing_loans_count", "Existing loans", 0, 10, 1),
        ("loan_amount_requested", "Loan amount", 5000, 1100000, 250000),
        ("loan_term_months", "Term (months)", 12, 240, 60),
        ("interest_rate", "Interest rate (%)", 1.0, 40.0, 11.5),
        ("debt_to_income_ratio", "Debt-to-income ratio", 0.0, 1.0, 0.35),
        ("num_credit_inquiries_last_6m", "Inquiries (6 months)", 0, 10, 1),
        ("late_payments_last_12m", "Late payments (12 months)", 0, 10, 1),
        ("collateral_value", "Collateral value", 0, 700000, 180000),
        ("num_dependents", "Dependents", 0, 10, 1),
        ("account_tenure_years", "Account tenure (years)", 0.0, 30.0, 6.0),
        ("macroeconomic_index", "Macroeconomic index", 60.0, 140.0, 100.0),
    ]

    with st.form("risk_form"):
        cols = st.columns(3)
        for i, (key, label, low, high, default) in enumerate(num):
            v[key] = cols[i % 3].number_input(label, min_value=low, max_value=high, value=default)

        st.markdown(
            '<div class="section-card"><h3>Application details</h3>'
            "<p>Employment, location and application history.</p></div>",
            unsafe_allow_html=True,
        )

        cats = {
            "employment_type": ["Retired", "Salaried", "Self-Employed", "Unemployed"],
            "region": ["Central", "East", "North", "South", "West"],
            "marital_status": ["Divorced", "Married", "Single", "Widowed"],
            "education_level": ["Doctorate", "Graduate", "High School", "Post-Graduate"],
            "application_channel": ["Agent", "Branch", "Mobile App", "Online"],
        }
        cat_cols = st.columns(3)
        pick = {}
        for i, (key, options) in enumerate(cats.items()):
            pick[key] = cat_cols[i % 3].selectbox(key.replace("_", " ").title(), options)

        v["previous_default_flag"] = int(
            st.checkbox("Applicant has previously defaulted")
        )

        submitted = st.form_submit_button("Run risk assessment  →")

    if submitted:
        v["income_at_floor"] = int(v["annual_income"] == 3000)
        v["days_since_reference"] = 0
        v["loan_to_income"] = v["loan_amount_requested"] / (v["annual_income"] + 1)
        v["collateral_to_loan"] = v["collateral_value"] / (v["loan_amount_requested"] + 1)
        v["dti_x_inquiries"] = (
            v["debt_to_income_ratio"] * v["num_credit_inquiries_last_6m"]
        )
        for key, value in pick.items():
            v[f"{key}_{value}"] = 1

        X = pd.DataFrame([{column: float(v.get(column, 0)) for column in clf["columns"]}])
        default_probability = clf["model"].predict_proba(X)[0, 1]
        risk_score = float(
            reg["model"].predict(X[reg["columns"]])[0]
        )
        risk_score = min(max(risk_score, 0), 100)
        needs_review = default_probability >= clf["threshold"]

        st.markdown("### Assessment result")
        metric_cols = st.columns(2)
        metric_cols[0].metric(
            "Default model score",
            f"{default_probability:.2f}",
            "Send for review" if needs_review else "Below review threshold",
            delta_color="off",
        )
        metric_cols[1].metric(
            "Estimated risk score",
            f"{risk_score:.1f}",
            "Scale: 0–100",
            delta_color="off",
        )

        status = "Review recommended" if needs_review else "Standard review"
        st.markdown(
            f'<div class="section-card"><h3>{status}</h3>'
            f"<p>Review threshold: {clf['threshold']:.2f}. "
            "The default score is class-weighted and is not a true probability.</p></div>",
            unsafe_allow_html=True,
        )

with results_tab:
    st.markdown(
        '<div class="section-card"><h3>Classification performance</h3>'
        "<p>Held-out test set across the compared classifiers.</p></div>",
        unsafe_allow_html=True,
    )
    st.table(
        pd.DataFrame(
            [
                ["Logistic (balanced, final)", 0.622, 0.283, 0.599, 0.385, 0.632],
                ["Naive Bayes", 0.738, 0.322, 0.295, 0.308, 0.614],
                ["Decision Tree", 0.772, 0.250, 0.078, 0.119, 0.595],
                ["KNN", 0.768, 0.194, 0.055, 0.086, 0.533],
                ["Logistic (default)", 0.801, 0, 0, 0, 0.632],
                ["Random Forest", 0.803, 0, 0, 0, 0.592],
            ],
            columns=["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
        )
    )

    st.markdown(
        '<div class="section-card"><h3>Regression performance</h3>'
        "<p>Risk-score prediction error on the held-out test set.</p></div>",
        unsafe_allow_html=True,
    )
    st.table(
        pd.DataFrame(
            [
                ["Linear", 0.074, 10.86, 8.73],
                ["Random Forest", 0.045, 11.04, 8.88],
                ["Decision Tree", -0.102, 11.85, 9.47],
                ["KNN", -0.126, 11.98, 9.56],
            ],
            columns=["Model", "R²", "RMSE", "MAE"],
        )
    )
