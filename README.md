# loan-default-prediction

Dataset section:

Source: Give Me Some Credit (Kaggle), cs-training.csv
Size: 150,000 borrowers in the raw file, [final rows] after cleaning
Class imbalance: about 6.7% of borrowers default, so accuracy is a misleading metric (a model predicting "no default" for everyone would score about 93%).

Approach, step 1 (cleaning):

Dropped rows with missing values (about 20% of the data: MonthlyIncome was missing for 19.8% of borrowers and NumberOfDependents for 2.6%). The default rate moved slightly from 6.68% to 6.89%, so class balance was largely preserved, though borrowers with missing income defaulted a little less often. Also removed duplicates, ages under 18, and the placeholder codes 96 and 98 in the past-due count columns.

Limitations (first bullet):

About 20% of rows were dropped for missing income, and those borrowers had a slightly lower default rate (about 5.8% vs 6.9%). Imputing income with the median plus a "missing" flag would keep that data and is a natural next experiment.

Results takeaway:

All models perform similarly. Gradient boosting improves ROC-AUC by about 0.01 over the logistic regression baseline, so a simple, explainable model stays competitive. The tuned XGBoost model catches the most defaulters (76% recall) at the default threshold, at the cost of lower precision (about 21%), so the decision threshold matters.
