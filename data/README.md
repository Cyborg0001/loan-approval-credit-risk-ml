# Loan Approval Dataset

## Origin

This directory holds the **CSE-404 Machine Learning Lab** course loan approval dataset used for the **Automated Loan Approval and Credit Risk Analysis System** project (Department of Computer Science and Engineering, Green University of Bangladesh).

## Dataset Summary

- **File:** `loan_approval_dataset.csv`
- **Rows:** `120` applicant records
- **Columns:** `6` (`5` input features + `1` binary target)
- **Missing Values:** `0` across all columns
- **Target Balance:** `65` Approved (`54.2%`) / `55` Not Approved (`45.8%`)

## Feature Schema

| Column | Role | Type | Observed Range / Categories |
| :--- | :--- | :--- | :--- |
| `age` | Input Feature | `int64` | `18` – `60` years (mean `38.37`, std `12.52`) |
| `income` | Input Feature | `int64` | `20,206` – `118,806` (mean `73,952.47`, std `29,307.43`) |
| `credit_score` | Input Feature | `int64` | `301` – `850` (mean `565.25`, std `161.33`) |
| `employment_type` | Input Feature | `object` | `Business` (`22`), `Government` (`23`), `Private` (`48`), `Student` (`15`), `Unemployed` (`12`) |
| `existing_loan` | Input Feature | `object` | `No` (`80`), `Yes` (`40`) |
| `loan_approved` | Binary Target | `int64` | `1` = Approved (`65`, `54.2%`), `0` = Not Approved (`55`, `45.8%`) |

## Usage

```python
import pandas as pd

df = pd.read_csv("data/loan_approval_dataset.csv")
print(df.shape)  # (120, 6)
```

For full preprocessing, modeling, and evaluation details, see the [main repository README](../README.md) and [`train_pipeline.ipynb`](../train_pipeline.ipynb).
