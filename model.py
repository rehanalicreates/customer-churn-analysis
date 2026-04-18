import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib

df = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)

df['tenure_group'] = pd.cut(df['tenure'], bins=[0, 12, 24, 72],
                             labels=['0-12 months', '12-24 months', '24+ months'])
df['avg_monthly_value'] = df['TotalCharges'] / (df['tenure'] + 1)
services = ['PhoneService','MultipleLines','InternetService','OnlineSecurity',
            'OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
df['service_count'] = (df[services] == 'Yes').sum(axis=1)
df = df.drop('customerID', axis=1)

le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])
df['tenure_group'] = le.fit_transform(df['tenure_group'].astype(str))

X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("=== LOGISTIC REGRESSION (Baseline) ===")
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
print(classification_report(y_test, lr.predict(X_test)))

print("=== XGBOOST (Main Model) ===")
xgb = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
xgb.fit(X_train, y_train)
xgb_prob = xgb.predict_proba(X_test)[:, 1]
print(classification_report(y_test, xgb.predict(X_test)))
print(f"ROC-AUC: {roc_auc_score(y_test, xgb_prob):.4f}")

joblib.dump(xgb, 'models/churn_model.pkl')
print("\nModel saved to models/churn_model.pkl")