import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)

# Q1: Which contract types churn most?
contract_churn = df.groupby('Contract')['Churn'].value_counts(normalize=True).unstack()
contract_churn['Yes'].plot(kind='bar', color='crimson', title='Churn Rate by Contract Type')
plt.ylabel('Churn Rate')
plt.tight_layout()
plt.savefig('visuals/churn_by_contract.png')
plt.show()
print("INSIGHT: Month-to-month customers churn significantly more")

# Q2: Monthly charges vs churn
plt.figure(figsize=(8,5))
sns.boxplot(x='Churn', y='MonthlyCharges', data=df, palette='Set2')
plt.title('Monthly Charges vs Churn')
plt.tight_layout()
plt.savefig('visuals/charges_vs_churn.png')
plt.show()

# Q3: Tenure vs churn
plt.figure(figsize=(8,5))
sns.histplot(data=df, x='tenure', hue='Churn', bins=30, palette='Set1')
plt.title('Tenure Distribution by Churn')
plt.tight_layout()
plt.savefig('visuals/tenure_vs_churn.png')
plt.show()
print("INSIGHT: Customers with short tenure churn the most")