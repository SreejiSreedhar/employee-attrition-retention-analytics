from pathlib import Path
import pandas as pd
import streamlit as st
from inference import train_demo, cohort_summary

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Employee Retention Intelligence', page_icon='📊', layout='wide')

@st.cache_data
def report(name):
    return pd.read_csv(ROOT / 'reports' / f'{name}.csv')

summary = report('project_summary').set_index('Metric')['Result']
test = report('final_test_evaluation').set_index('Approach')
st.title('Employee Retention Intelligence')
st.caption('Statistical analytics · Cost-sensitive machine learning · Educational portfolio')
st.info('Simulated-data demonstration. Not for individual employment decisions. Costs are hypothetical.')
page = st.sidebar.radio('Explore', ['Overview', 'Model performance', 'Cost simulator', 'Explainability', 'Fictional cohort demo', 'Responsible AI'])
if page == 'Overview':
    a,b,c,d = st.columns(4)
    a.metric('Employee records', summary['Dataset Records'])
    b.metric('Test ROC-AUC', summary['Test ROC AUC'])
    c.metric('Test recall', f"{float(summary['Test Recall']):.2%}")
    d.metric('Test F1', f"{float(summary['Test F1 Score']):.2%}")
    st.subheader('Business objective')
    st.write('Investigate attrition patterns and compare classification strategies under different misclassification costs.')
    st.write('Selected model:', summary['Selected Model'], ' | Decision threshold:', summary['Decision Threshold'])
    st.bar_chart(report('business_cost_analysis').set_index('Strategy')['Hypothetical Cost (£)'])
    st.caption('Held-out test set: 294 records. Costs are illustrative, not realised savings.')
elif page == 'Model performance':
    st.subheader('Training: five-fold cross-validation')
    cv = report('model_comparison').set_index('Model')
    st.bar_chart(cv[['Precision','Recall','F1 Score']], stack=False)
    st.dataframe(cv.round(4))
    st.subheader('Held-out test: threshold comparison')
    st.bar_chart(test[['Precision','Recall','F1 Score']], stack=False)
    st.dataframe(test.round(4))
    st.caption('Development scores may be optimistic because tuning and threshold selection reuse training folds.')
elif page == 'Cost simulator':
    st.subheader('Compare fixed test-set strategies')
    fp = st.slider('Cost per false positive (£)', 0, 3000, 500, 100)
    fn = st.slider('Cost per false negative (£)', 0, 15000, 5000, 500)
    costs = test['False Positives'] * fp + test['False Negatives'] * fn
    positives = int(test.iloc[0]['True Positives'] + test.iloc[0]['False Negatives'])
    negatives = int(test.iloc[0]['True Negatives'] + test.iloc[0]['False Positives'])
    costs.loc['No alerts'] = positives * fn
    costs.loc['Alert everyone'] = negatives * fp
    a,b = st.columns(2)
    a.metric('Default threshold', f"£{costs.iloc[0]:,}")
    b.metric('Optimised threshold', f"£{costs.iloc[1]:,}", delta=f"£{costs.iloc[1]-costs.iloc[0]:,}", delta_color='inverse')
    st.bar_chart(costs)
    st.write('Lowest hypothetical cost among these fixed strategies:', costs.idxmin())
    st.caption('Changing costs does not retrain the model or select a new threshold on test data.')
    st.subheader('Training-only scenario analysis')
    st.dataframe(report('cost_sensitivity_analysis').round(4), hide_index=True)
elif page == 'Explainability':
    st.subheader('Permutation feature importance')
    importance = report('feature_importance').head(15).set_index('Feature')
    st.bar_chart(importance['Importance'], horizontal=True)
    st.dataframe(importance.round(4))
    st.write('Overtime is the strongest feature by this measure. Importance measures model behaviour, not causal effects. SHAP analysis is available in the development notebook.')
elif page == 'Fictional cohort demo':
    st.subheader('Aggregate inference on fictional workforce scenarios')
    st.warning('Independent synthetic model. Do not enter real employee information. Not for employment decisions or causal intervention estimates.')
    @st.cache_resource
    def demo_model():
        return train_demo()
    model, metrics = demo_model()
    overtime = st.slider('Scenario mean weekly overtime hours',0.0,15.0,5.0)
    tenure = st.slider('Scenario mean tenure (years)',0.0,10.0,4.0)
    satisfaction = st.slider('Scenario mean satisfaction (fictional scale)',1.0,5.0,3.0)
    threshold = st.slider('Illustrative score threshold',0.0,1.0,0.5)
    result = cohort_summary(model,overtime,tenure,satisfaction,threshold=threshold)
    st.metric('Mean synthetic model score',f"{result['mean_score']:.1%}")
    st.metric('Sum of scores (200 fictional records)',f"{result['expected_count']:.1f}")
    st.metric('Fictional records above or equal to threshold',result['above_threshold'])
    st.write('Synthetic holdout metrics:',metrics)
    st.caption('Scores reflect the invented data-generating assumptions, not actual attrition probabilities. No individual records or scores are displayed.')
else:
    st.subheader('Demographic subgroup evaluation')
    for label, name in [('Gender','gender_fairness'), ('Age','age_fairness')]:
        st.write(label)
        group = report(name).set_index('Group')
        st.bar_chart(group[['True Positive Rate','False Positive Rate']], stack=False)
        st.dataframe(group.round(4))
    st.warning('Small subgroup counts, demographic inputs and lack of external validation limit conclusions. This is not a fairness or legal compliance certification.')
