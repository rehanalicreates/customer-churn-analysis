import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("""
BUSINESS CONTEXT:
Telecom companies lose revenue when customers churn.
This project predicts churn and estimates financial impact
to support retention strategies.
""")

df = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')

print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nChurn distribution:")
print(df['Churn'].value_counts())
print(f"\nChurn rate: {df['Churn'].value_counts(normalize=True)['Yes']*100:.2f}%")