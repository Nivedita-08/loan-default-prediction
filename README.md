# Loan Default Prediction

Predicting which borrowers are likely to experience serious delinquency (90+ days past due) within two years, so a lender can reduce credit losses while still approving good customers.

![Python](https://img.shields.io/badge/Python-3.x-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-green) ![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)

## Business Problem

Lenders lose money in two ways: approving a borrower who later defaults, and rejecting a borrower who would have repaid. Missing a defaulter is usually the more expensive mistake, but rejecting too many good customers also costs revenue. This project builds a model that ranks borrowers by default risk, explains what drives that risk, and recommends a decision threshold that balances the two errors.

## Dataset

- **Source:** [Give Me Some Credit (Kaggle)](https://www.kaggle.com/c/GiveMeSomeCredit), file `cs-training.csv`
- **Size:** 150,000 borrowers in the raw file, 120024 after cleaning
- **Target:** `SeriousDlqin2yrs` (1 = serious delinquency within 2 years, 0 = no)
- **Features (10):** revolving credit utilization, age, past-due counts (30-59, 60-89, 90+ days), debt ratio, monthly income, number of open credit lines, real estate loans, and dependents
- **Class imbalance:** about 6.7% of borrowers default, so accuracy is a misleading metric (a model predicting "no default" for everyone would score about 93%).

> The dataset is not stored in this repo. Download `cs-training.csv` from Kaggle and place it in the `data/` folder.

## Approach

1. **Data cleaning**
   - Dropped rows with missing values, about 20% of the data (`MonthlyIncome` was missing for 19.8% of borrowers and `NumberOfDependents` for 2.6%). The default rate moved slightly from 6.68% to 6.89%, so class balance was largely preserved, though borrowers with missing income defaulted a little less often.
   - Removed duplicates, ages under 18, and the placeholder codes 96 and 98 in the past-due count columns (these are not real counts).
2. **Train-test split:** stratified 80/20 split, so both sets keep the same default rate. Capping and scaling were done after the split to avoid leakage.
3. **Outlier handling:** `RevolvingUtilizationOfUnsecuredLines`, `DebtRatio` and `MonthlyIncome` were capped at the 99th percentile, calculated on the training set only.
4.**Multicollinearity**: checked with VIF. All features scored below 1.4 (well under the common threshold of 5), so no features were removed.
5. **Class imbalance:** [class weights / scale_pos_weight / SMOTE: WRITE WHAT YOU USED]
6. **Models:** Logistic Regression (baseline, scaled features), Random Forest, and XGBoost tuned with `RandomizedSearchCV` (5-fold stratified cross-validation, scored on ROC-AUC)
7. **Evaluation:** ROC-AUC, PR-AUC, precision and recall on the default class, plus confusion matrices
8. **Explainability:** SHAP values on the tuned XGBoost model
9. **Business layer:** threshold analysis showing the trade-off between defaults caught and customers rejected

## Results

| Model | ROC-AUC | PR-AUC | Recall (default) | Precision (default) |
|---|---|---|---|---|
| Logistic Regression | 0.8477 | 0.3849 | 0.7261 | 0.2149 |
| Random Forest | 0.8541 | 0.3889 | 0.7467 | 0.2139 |
| XGBoost | 0.8555 | 0.3935 | 0.7509 | 0.2171 |
| **XGBoost (tuned)** | **0.8569** | 0.3917 | **0.7612** | 0.2120 |

**Why not accuracy?** With only about 6.7% defaults, accuracy rewards a model that ignores defaulters. ROC-AUC and PR-AUC measure how well the model ranks risky borrowers, and recall on the default class shows how many defaulters are actually caught.

**Takeaway:** All models perform similarly. Gradient boosting improves ROC-AUC by about 0.01 over the logistic regression baseline, so a simple, explainable model stays competitive. The tuned XGBoost model catches the most defaulters (76% recall) at the default threshold, at the cost of lower precision (about 21%), so the decision threshold matters.

### Confusion Matrix (best model)

![Confusion matrix](images/cm_XGBoost_Tuned.png)

### Correlation Heatmap

![Correlation heatmap](images/correlation_heatmap.png)

## Explainability (SHAP)

![SHAP summary](images/shap_summary.png)

The strongest drivers of default risk are credit utilization (RevolvingUtilizationOfUnsecuredLines), 30-59 day late payments and 90+ day late payments. Borrowers who use most of their available credit and have a history of late payments are more likely to default, while older borrowers are less likely to. Income, number of dependents and real estate loans had the smallest influence.

## Business Recommendation

| Threshold | Defaults caught (recall) | Precision | Customers rejected |
|---|---|---|---|
| 0.3 | 88.1% | 14.4% | 42.1% |
| **0.4** | **82.5%** | **17.4%** | **32.7%** |
| 0.5 | 76.1% | 21.2% | 24.7% |

The default 0.5 cutoff is a poor choice for imbalanced data. At a threshold of **[X]**, the model catches **[Y]%** of defaulters while rejecting **[Z]%** of applicants. I chose this point because [REASON]. A real lender would set the threshold using its own cost figures for a loss versus a lost customer.

## Project Structure

```
loan-default-prediction/
├── data/                 # place cs-training.csv here (not included)
├── images/               # charts used in this README
├── notebooks/
│   └── 01_eda_and_modeling.ipynb
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/Nivedita-08/loan-default-prediction.git
cd loan-default-prediction
pip install -r requirements.txt
```

1. Download `cs-training.csv` from [Kaggle](https://www.kaggle.com/c/GiveMeSomeCredit) into `data/`.
2. Open `notebooks/01_eda_and_modeling.ipynb` in Jupyter and run all cells.

## Limitations and Next Steps

- About 20% of rows were dropped for missing income, and those borrowers had a slightly lower default rate (about 5.8% vs 6.9%). Imputing income with the median plus a "missing" flag would keep that data and is a natural next experiment.
- The threshold is chosen from recall and precision. A real deployment would use explicit costs for a missed default and a rejected customer.
- The model is not calibrated, so predicted probabilities should not be read as exact default rates.
- Next: probability calibration, a cost-based threshold, and a small Streamlit app for scoring a single applicant.

## Tech Stack

Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost, SHAP, statsmodels

## Author

**Nivedita Gorain**
[LinkedIn](https://www.linkedin.com/in/nivedita-gorain) | niveditagorain08@gmail.com
