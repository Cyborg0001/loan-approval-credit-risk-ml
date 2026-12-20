# Automated Loan Approval and Credit Risk Analysis System

**Course:** CSE 404 - Machine Learning Lab (Department of Computer Science and Engineering, Green University of Bangladesh)

A machine learning classification and credit risk evaluation project comparing 7 scikit-learn pipelines across classical models (Logistic Regression, Decision Tree, SVM) and ensemble methods (Random Forest, AdaBoost, Gradient Boosting, and Stacking) on a 120-applicant loan dataset, deployed as a 4-tab Streamlit web application.

---

## Project Links

| Resource | Link |
| :--- | :--- |
| **Live Web App (Streamlit Community Cloud)** | [https://loan-approval-credit-risk-ml.streamlit.app/](https://loan-approval-credit-risk-ml.streamlit.app/) |
| **Project Page (GitHub Pages)** | [https://cyborg0001.github.io/loan-approval-credit-risk-ml/](https://cyborg0001.github.io/loan-approval-credit-risk-ml/) |
| **Training Notebook (Google Colab)** | [Open `train_pipeline.ipynb` in Colab](https://colab.research.google.com/github/Cyborg0001/loan-approval-credit-risk-ml/blob/main/train_pipeline.ipynb) |
| **Dataset** | [Browse `data/` (`loan_approval_dataset.csv`)](https://github.com/Cyborg0001/loan-approval-credit-risk-ml/tree/main/data) |
| **Lab Report (PDF)** | [Read `LAB_REPORT.pdf`](LAB_REPORT.pdf) |

---

## Pipeline Overview

1. **Dataset & Preprocessing (`ColumnTransformer`):**
   - `120` applicant records, `5` features (`age`, `income`, `credit_score`, `employment_type`, `existing_loan`), `0` missing values, target `loan_approved` (`65` Approved / `55` Not Approved).
   - Stratified `80/20` train-test split (`96` train / `24` test, `random_state=42`).
   - `StandardScaler` for numerical features and `OneHotEncoder(handle_unknown="ignore")` for categorical features inside each scikit-learn `Pipeline`.
2. **Trained Models (`scikit-learn==1.7.2`):**
   - Classical: `LogisticRegression`, `DecisionTreeClassifier(max_depth=4)`, `SVC(probability=True)`
   - Ensembles: `RandomForestClassifier(n_estimators=100)`, `AdaBoostClassifier`, `GradientBoostingClassifier`, `StackingClassifier(estimators=[knn, dt, svm], final_estimator=LogisticRegression())`
3. **Streamlit Application (`app.py`):**
   - **Tab 1 - Live Loan Predictor:** Applicant inputs with Low-Risk / Borderline / High-Risk presets, model selector, probability threshold slider (`0.00` to `1.00`), and a 7-model prediction table.
   - **Tab 2 - Dataset & EDA:** Raw preview (`head(5)` or full 120 rows), schema and missing-value summary, `describe()`, and class/feature distributions.
   - **Tab 3 - Model Comparison:** Interactive model and metric filters, formatted metrics table, and grouped comparison bar chart.
   - **Tab 4 - Visual Explainability:** Confusion matrices, combined ROC curves, Decision Tree diagram (`plot_tree`), feature importance charts, and summary observations.

---

## Model Performance Summary (Test Set, n = 24)

Results recorded in [`artifacts/model_comparison_metrics.csv`](artifacts/model_comparison_metrics.csv):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AdaBoost** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **Random Forest** | 0.9583 | 0.9286 | **1.0000** | 0.9630 | **1.0000** |
| **Stacking Classifier** | 0.9167 | 0.8667 | **1.0000** | 0.9286 | 0.9441 |
| **Logistic Regression** | 0.9167 | 0.8667 | **1.0000** | 0.9286 | 0.9371 |
| **Support Vector Machine (SVC)** | 0.9167 | 0.8667 | **1.0000** | 0.9286 | 0.9371 |
| **Gradient Boosting** | 0.8750 | 0.8571 | 0.9231 | 0.8889 | 0.9790 |
| **Decision Tree** | 0.8750 | 0.8571 | 0.9231 | 0.8889 | 0.8706 |

---

## Evaluation Charts

![Model Comparison](artifacts/model_comparison.png)

![Combined ROC Curves](artifacts/roc_curves.png)

![Confusion Matrices](artifacts/confusion_matrices.png)

![Feature Importance](artifacts/feature_importance.png)

![Decision Tree](artifacts/decision_tree.png)

---

## Repository Structure

```text
loan-approval-credit-risk-ml/
├── app.py                     # 4-tab Streamlit web application
├── requirements.txt           # Pinned Python dependencies (scikit-learn==1.7.2)
├── train_pipeline.ipynb       # Training, evaluation, and artifact export notebook
├── README.md                  # Project documentation
├── LAB_REPORT.pdf             # CSE 404 LaTeX lab report (29 pages)
├── data/                      # Course dataset (loan_approval_dataset.csv + data/README.md)
├── artifacts/                 # Saved .joblib pipelines, metrics CSV, test split, EDA summary, charts
├── docs/                      # GitHub Pages static site (index.html, charts, and PDF report)
└── tests/
    └── smoke_test.py          # Model loading, inference, and path verification tests
```

---

## Running Locally

```bash
pip install -r requirements.txt
python tests/smoke_test.py
streamlit run app.py
```
