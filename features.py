import pandas as pd

df = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)

df['tenure_group'] = pd.cut(df['tenure'], bins=[0, 12, 24, 72],
                             labels=['0-12 months', '12-24 months', '24+ months'])

df['avg_monthly_value'] = df['TotalCharges'] / (df['tenure'] + 1)

services = ['PhoneService','MultipleLines','InternetService','OnlineSecurity',
            'OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
df['service_count'] = (df[services] == 'Yes').sum(axis=1)

print(df[['tenure_group','avg_monthly_value','service_count']].head(10))
print("\nFeature engineering complete.")