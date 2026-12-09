# Employee Attrition & Retention Analytics

An educational portfolio project combining statistical analysis, classification, cost-sensitive decision thresholds and responsible AI.

## Dataset Source and Acknowledgements

- **Dataset:** HR Employee Attrition
- **Kaggle uploader:** itssuru
- **Source:** https://www.kaggle.com/datasets/itssuru/hr-employee-attrition
- **Dataset size:** 1,470 records and 35 columns
- **Licence:** Open Database Licence (ODbL) and Database Contents Licence (DbCL), as listed on the referenced Kaggle dataset page.
- **Database licence:** https://opendatacommons.org/licenses/odbl/1-0/
- **Contents licence:** https://opendatacommons.org/licenses/dbcl/1-0/

- This project uses employee attrition data for educational
and analytical purposes. The data has been processed for
statistical analysis, machine learning, model evaluation
and dashboard visualisation.

The original dataset is not redistributed in this repository.
The published reports contain aggregate analytical results.

### Reference Notebook

- **Title:** Employee Attrition
- **Author:** Marilia Prata
- **Reference:** https://www.kaggle.com/code/mpwolke/employee-attrition

This educational portfolio project extends the employee attrition prediction exercise through AI-assisted development, statistical analysis, machine learning, threshold optimisation, explainable AI, responsible AI evaluation and interactive business intelligence.

The raw dataset is not redistributed in this repository. Financial estimates are hypothetical and do not represent actual business savings.

## Results

1,470 records, 30 input features, stratified 80/20 split. Seven modelling approaches were compared using five-fold cross-validation. Logistic Regression was selected after tuning and training-only threshold selection.

| Held-out metric | Default | Optimised |
|---|---:|---:|
| Threshold | 0.50 | 0.11 |
| Precision | 61.54% | 33.64% |
| Recall | 34.04% | 76.60% |
| F1 | 43.84% | 46.75% |
| False positives | 10 | 71 |
| False negatives | 31 | 11 |
| Hypothetical cost | £160,000 | £90,500 |

Test ROC-AUC: 0.8115; average precision: 0.5836. The cost difference of £69,500 (43.44%) assumes £500 per false positive and £5,000 per false negative. These are not actual savings.

## Methodology

Data quality checks, training-only exploratory analysis, chi-square testing, Cramér's V and relative risk; preprocessing pipelines with imputation, scaling and one-hot encoding; stratified cross-validation, grid search, cost-sensitive threshold selection, held-out evaluation, permutation importance, SHAP and demographic subgroup evaluation.

## Run the dashboard

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The research dashboard reads aggregate exported CSV reports and does not load the original model or score individual employees. A separate fictional cohort demo trains logistic regression on 2,000 independently generated records with a fixed seed and reports aggregate scores for simulated cohorts of 200. Its synthetic holdout metrics are not evidence of real-world performance. Scenario changes are not causal estimates. No real employee inputs are requested. Run automated tests with `python -m unittest test_inference`. AI assistance was used for this extension. The notebook dependencies are recorded separately in `requirements-notebook.txt`.

## Reproduce the Analysis

1. Open `1_Employee_attrition_project.ipynb` in Google Colab.
2. Download the HR Employee Attrition dataset from the Kaggle source listed above, subject to its applicable usage terms.
3. Upload the dataset to Colab as `Employee-Attrition.csv`.
4. Install the required dependencies listed in `requirements-notebook.txt`.
5. Execute the notebook cells in sequence to reproduce the analysis and model evaluation.

The raw dataset is not included in this repository and must be obtained separately.
## Limitations and responsible use

Small simulated dataset; associations are not causal; cost assumptions are hypothetical; scores are not validated real-world probabilities; development estimates may be optimistic because model and threshold selection reuse training folds. Subgroup estimates have small denominators and the model uses demographic features. No external validation. Not intended for automated employment decisions.

## Acknowledgements

AI assistance (ChatGPT) was used to develop code and documentation. The project owner ran the notebook and is responsible for verifying and explaining the results. The referenced Kaggle dataset licence is documented above. The exact provenance of the original supplied dataset has not been independently verified.
## Live demo

[Launch the interactive Streamlit dashboard](https://employee-attrition-retention-analytics.streamlit.app/)
