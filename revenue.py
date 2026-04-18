import pandas as pd

df = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)

churned = df[df['Churn'] == 'Yes']

avg_monthly = churned['MonthlyCharges'].mean()
num_churned = len(churned)
monthly_loss = num_churned * avg_monthly

print("=" * 45)
print(f"  Churned Customers:      {num_churned}")
print(f"  Avg Monthly Charges:    ${avg_monthly:.2f}")
print(f"  Estimated Monthly Loss: ${monthly_loss:,.2f}")
print(f"  Estimated Yearly Loss:  ${monthly_loss * 12:,.2f}")
print("=" * 45)