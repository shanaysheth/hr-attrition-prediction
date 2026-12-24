# HR Employee Attrition Prediction

Predicting which employees leave, using logistic regression, K-Nearest Neighbors and a decision tree, with an exploratory K-Means clustering. The data is **fictional** (created by IBM data scientists), and the results show **association, not cause**.

Logistic regression performed best, with a test ROC-AUC of 0.810.

## Problem

Replacing an employee is costly, so an HR team may want to know which factors go with people leaving. The dataset has 1,470 employees, of whom 16.1% left.

## Approach

1. Exploratory analysis of the target and main features.
2. One-hot encoding and a stratified 80/20 train/test split.
3. Scaling inside a scikit-learn pipeline, so it is fitted on training data only.
4. KNN neighbours and tree depth chosen by 5-fold cross-validation on the training data (F1-score).
5. Final scores on the test set.
6. PCA and K-Means on the scaled features.

## Results

Test set of 294 employees, 47 of whom left. Always predicting "stays" gives an accuracy of 0.840.

| Model | ROC-AUC | Recall | Precision | Accuracy (baseline 0.840) |
|---|---|---|---|---|
| Logistic Regression | 0.810 | 0.340 | 0.640 | 0.864 |
| Logistic Regression (balanced weights) | 0.804 | 0.660 | 0.356 | 0.755 |
| KNN (k=3) | 0.589 | 0.191 | 0.360 | 0.816 |
| Decision Tree (depth=5) | 0.659 | 0.170 | 0.444 | 0.833 |

KNN and the decision tree both score below the 0.840 accuracy baseline, so logistic regression is the only useful model here.

![ROC curves on the test set](images/roc_curves.png)

**The balanced-weights trade-off.** The plain model flags 25 people and finds 16 of the 47 leavers. With balanced class weights it flags 87 and finds 31. Fewer leavers are missed, at the cost of many more false alarms and lower accuracy. The right choice depends on what a missed leaver costs compared with an unnecessary follow-up.

**Associated with leaving:** overtime (30.5% of those working overtime left, against 10.4% of others), frequent business travel, and the Laboratory Technician and Sales Representative roles.

**Clustering:** the clusters are weak (silhouette score 0.114 on all scaled features with k=3). They roughly follow seniority, and the earlier-career group has the highest attrition (21.3%, against 9.9% and 8.5%). k=2 scored higher, and k=3 was kept from the original project.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn, Jupyter.

## How to run

Tested with Python 3.13 on Windows. From the project folder:

```bash
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/ML1_Final_Project_HR_Attrition.ipynb
```

Then run all cells.

## Structure

```
data/       dataset (CSV)
images/     chart used in this README
notebooks/  analysis notebook
```

## Limitations

- The data is fictional, so the findings say nothing about a real company.
- Results show association, not cause.
- One train/test split with 47 leavers in the test set, so test scores are uncertain.
- The test set had already been looked at in the original submission, so it is not completely unseen.
- The clusters are weak and change with how the features are scaled.

## Course context

Solo final project for BUAN302, Machine Learning 1: Introduction, at FLAME University. The project was improved after it was graded: clustering now uses scaled data, model settings are chosen by cross-validation instead of on the test set, and written conclusions were added.

## Data credit and licence

[IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset), created by IBM data scientists and shared on Kaggle by pavansubhash. The database is licensed under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/) and its contents under the [Database Contents License (DbCL) 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). These licences cover the dataset only.
