import pandas as pd
from sklearn.preprocessing import LabelEncoder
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

df_model = df.drop('customerID', axis=1).copy()
le = LabelEncoder()
for col in df_model.select_dtypes(include='object').columns:
    df_model[col] = le.fit_transform(df_model[col])
df_model['tenure_group'] = le.fit_transform(df_model['tenure_group'].astype(str))

X = df_model.drop('Churn', axis=1)

model = joblib.load('models/churn_model.pkl')
df['churn_probability'] = model.predict_proba(X)[:, 1]

def risk_level(prob):
    if prob >= 0.8:
        return 'HIGH RISK'
    elif prob >= 0.5:
        return 'MEDIUM RISK'
    else:
        return 'LOW RISK'

df['risk_segment'] = df['churn_probability'].apply(risk_level)

print(df['risk_segment'].value_counts())
print("\nTop HIGH RISK customers:")
print(df[df['risk_segment'] == 'HIGH RISK'][['MonthlyCharges','tenure','churn_probability']].head(10))

df.to_csv('data/churn_scored.csv', index=False)
print("\nScored data saved to data/churn_scored.csv")