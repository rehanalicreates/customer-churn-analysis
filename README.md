# 📉 Customer Churn Analysis — Telco

## 📌 Business Problem
Telecom companies lose revenue every time a customer leaves.
This project predicts which customers are likely to churn
and estimates the financial impact to support retention strategies.

## 📁 Dataset
Source: [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

| File | Description |
|------|-------------|
| WA_Fn-UseC_-Telco-Customer-Churn.csv | 7,043 customers with service, contract, and churn data |

## ⚙️ Methodology
1. Loaded and explored 7,043 real telecom customer records
2. Fixed TotalCharges column and removed nulls
3. Engineered new features: tenure groups, avg monthly value, service count
4. Encoded categorical variables with LabelEncoder
5. Trained Logistic Regression as baseline model
6. Trained XGBoost as main model
7. Evaluated with ROC-AUC and classification report
8. Calculated estimated monthly and yearly revenue loss
9. Segmented all customers into High / Medium / Low risk

## 🚨 Risk Segments

| Segment | Churn Probability |
|---------|-------------|
| High Risk | 80%+ — immediate action needed |
| Medium Risk | 50–80% — monitor closely |
| Low Risk | Below 50% — stable customers |

## 💰 Revenue Loss Analysis

| Metric | Value |
|--------|-------|
| Churned Customers | 1,869 |
| Avg Monthly Charges | ~$74 |
| Estimated Monthly Loss | ~$138,000 |
| Estimated Yearly Loss | ~$1.6M |

## 📊 Visuals
![Churn by Contract](visuals/churn_by_contract.png)
![Charges vs Churn](visuals/charges_vs_churn.png)
![Tenure vs Churn](visuals/tenure_vs_churn.png)

## 🛠 Tools Used
- Python 3.12
- pandas, numpy
- matplotlib, seaborn
- scikit-learn (LogisticRegression, LabelEncoder)
- xgboost (XGBClassifier)
- joblib

## ▶️ How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib

python load.py
python 2_eda.py
python 3_features.py
python 4_model.py
python 5_revenue.py
python 6_segments.py
python 7_insights.py

```

## 👤 Author
**Rehan Ali** — Data Analyst
[GitHub](https://github.com/rehanalicreates)
