# Financial Risk ML — Credit Risk & Fraud Detection

> **Two production-style ML projects targeting core problems in financial services:**  
> loan default prediction and real-time credit card fraud detection.

Built as a portfolio demonstration of end-to-end data science skills applied to fintech — from raw data through feature engineering, model training, threshold optimization, and SHAP-based explainability.

---

## Projects

### 1. Credit Risk Modeling — Loan Default Prediction
[`notebooks/01_credit_risk_modeling.ipynb`](notebooks/01_credit_risk_modeling.ipynb)

**Problem:** Predict the probability that a loan applicant will default, enabling risk-adjusted lending decisions.

**Approach:**
- Feature engineering: debt-to-income ratio, composite risk score, income-per-dependent
- Benchmarked Logistic Regression → Random Forest → XGBoost
- Threshold tuning calibrated to business cost (FN = missed default >> FP = rejected good applicant)
- SHAP explainability for every prediction — critical for regulatory compliance (Basel III)

**Results:**

| Model | ROC-AUC |
|-------|---------|
| Logistic Regression | ~0.78 |
| Random Forest | ~0.87 |
| **XGBoost** | **~0.91** |

At threshold 0.35 → **~85% of defaults captured** with manageable false positive rate.

---

### 2. Credit Card Fraud Detection
[`notebooks/02_fraud_detection.ipynb`](notebooks/02_fraud_detection.ipynb)

**Problem:** Detect fraudulent transactions in a dataset with extreme class imbalance (~0.17% fraud rate).

**Approach:**
- Compared SMOTE oversampling vs `scale_pos_weight` for imbalance handling
- Evaluated using **Precision-Recall AUC** (not accuracy or ROC-AUC — both misleading for extreme imbalance)
- Business cost matrix: FN ($120 missed fraud) vs FP ($5 customer friction) → data-driven threshold selection
- SHAP summary plots reveal which transaction features most strongly signal fraud

**Results:**

| Model | ROC-AUC | Avg Precision |
|-------|---------|---------------|
| Logistic Regression | ~0.95 | ~0.55 |
| **XGBoost + scale_pos_weight** | **~0.98** | **~0.85** |
| XGBoost + SMOTE | ~0.97 | ~0.82 |

Optimal threshold minimizes total business cost: **~88% fraud caught**, ~3–5 FP per 1,000 legitimate transactions.

---

## Tech Stack

| Category | Tools |
|----------|-------|
| Core ML | scikit-learn, XGBoost |
| Imbalance Handling | imbalanced-learn (SMOTE) |
| Explainability | SHAP (TreeExplainer, summary plots, waterfall) |
| Data & EDA | pandas, NumPy, matplotlib, seaborn |
| Environment | Python 3.10+, Jupyter |

---

## Repository Structure

```
fintech-risk-ml/
├── notebooks/
│   ├── 01_credit_risk_modeling.ipynb    # Loan default prediction
│   └── 02_fraud_detection.ipynb         # Credit card fraud detection
├── outputs/                             # Saved charts and plots
├── models/                              # Serialized model artifacts
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/yourusername/fintech-risk-ml.git
cd fintech-risk-ml
pip install -r requirements.txt
jupyter notebook notebooks/
```

---

## Key Design Decisions

**Why XGBoost over Random Forest?**  
XGBoost's `scale_pos_weight` parameter handles class imbalance natively during training rather than requiring resampling, which can introduce noise. It also supports early stopping and outputs probability calibration useful for threshold tuning.

**Why Precision-Recall over ROC-AUC for fraud?**  
ROC-AUC is dominated by the true negative rate (correctly classifying the 99.83% legitimate transactions), which any model does well. Precision-Recall focuses entirely on the model's ability to separate the rare positive class — which is the actual problem.

**Why SHAP?**  
Regulators (RBI, SEBI, Basel III guidelines) increasingly require financial institutions to explain credit decisions. SHAP provides mathematically grounded, per-prediction explanations that satisfy both internal audit teams and external compliance requirements.

---

## Data Sources

Both notebooks use **synthetically generated data** that mirrors the statistical distributions of:
- [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) (Kaggle)
- [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Kaggle / ULB)

To run on real data: replace the data generation cell with `pd.read_csv('your_file.csv')`.

---

## Author

**Ansh Chauhan** — Data Scientist & AI Engineer  
[LinkedIn](https://linkedin.com) · [GitHub](https://github.com) · ansh90378@gmail.com
