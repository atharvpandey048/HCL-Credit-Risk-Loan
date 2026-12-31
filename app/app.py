from pathlib import Path
import joblib, pandas as pd, streamlit as st
ROOT = Path(__file__).resolve().parents[1]
clf = joblib.load(ROOT/'models/classifier.pkl'); reg = joblib.load(ROOT/'models/regressor.pkl')
st.title('Loan Default Risk')
st.warning('Student demo. Model accuracy is limited (ROC-AUC about 0.63, R² about 0.07). Not for real lending decisions.')
tab1, tab2 = st.tabs(['Predict', 'Model results'])
with tab2:
    st.subheader('Classification (test set)')
    st.table(pd.DataFrame([['Logistic (balanced, final)',.622,.283,.599,.385,.632],['Naive Bayes',.738,.322,.295,.308,.614],['Decision Tree',.772,.250,.078,.119,.595],['KNN',.768,.194,.055,.086,.533],['Logistic (default)',.801,0,0,0,.632],['Random Forest',.803,0,0,0,.592]],columns=['Model','Accuracy','Precision','Recall','F1','ROC-AUC']))
    st.subheader('Regression (test set)')
    st.table(pd.DataFrame([['Linear',.074,10.86,8.73],['Random Forest',.045,11.04,8.88],['Decision Tree',-.102,11.85,9.47],['KNN',-.126,11.98,9.56]],columns=['Model','R²','RMSE','MAE']))
with tab1:
    v = {}
    num = [('age','Age',18,100,45),('years_employed','Years employed',0.0,40.0,7.0),('annual_income','Annual income',1000,1100000,53000),('credit_score','Credit score',300,900,650),
           ('existing_loans_count','Existing loans',0,10,1),('loan_amount_requested','Loan amount',5000,1100000,250000),('loan_term_months','Term (months)',12,240,60),('interest_rate','Interest rate %',1.0,40.0,11.5),
           ('debt_to_income_ratio','Debt-to-income ratio',0.0,1.0,0.35),('num_credit_inquiries_last_6m','Inquiries (6 months)',0,10,1),('late_payments_last_12m','Late payments (12 months)',0,10,1),('collateral_value','Collateral value',0,700000,180000),
           ('num_dependents','Dependents',0,10,1),('account_tenure_years','Account tenure (years)',0.0,30.0,6.0),('macroeconomic_index','Macroeconomic index',60.0,140.0,100.0)]
    cols = st.columns(3)
    for i,(k,label,lo,hi,d) in enumerate(num): v[k] = cols[i%3].number_input(label, lo, hi, d)
    v['previous_default_flag'] = int(cols[0].checkbox('Previously defaulted'))
    cats = {'employment_type':['Retired','Salaried','Self-Employed','Unemployed'],'region':['Central','East','North','South','West'],'marital_status':['Divorced','Married','Single','Widowed'],'education_level':['Doctorate','Graduate','High School','Post-Graduate'],'application_channel':['Agent','Branch','Mobile App','Online']}
    pick = {k: cols[i%3].selectbox(k.replace('_',' ').title(), o) for i,(k,o) in enumerate(cats.items())}
    if st.button('Predict'):
        v['income_at_floor'] = int(v['annual_income']==3000)
        v['days_since_reference'] = 0
        v['loan_to_income'] = v['loan_amount_requested']/(v['annual_income']+1)
        v['collateral_to_loan'] = v['collateral_value']/(v['loan_amount_requested']+1)
        v['dti_x_inquiries'] = v['debt_to_income_ratio']*v['num_credit_inquiries_last_6m']
        for k,val in pick.items(): v[f'{k}_{val}'] = 1
        X = pd.DataFrame([{c: float(v.get(c,0)) for c in clf['columns']}])
        p = clf['model'].predict_proba(X)[0,1]
        a,b = st.columns(2)
        a.metric('Default model score', f'{p:.2f}', 'Send for review' if p>=clf['threshold'] else 'Below review threshold', delta_color='off')
        b.metric('Estimated risk score (0-100)', f"{min(max(reg['model'].predict(X[reg['columns']])[0],0),100):.1f}")
        st.caption(f"Review threshold {clf['threshold']:.2f}. The default score is class-weighted, so it is not a true probability.")
