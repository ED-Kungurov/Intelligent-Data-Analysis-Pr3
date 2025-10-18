import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib

df = pd.read_csv("insurance_preprocessed.csv")

num_cols = ['age', 'bmi', 'children', 'charges']
cat_cols = [col for col in df.columns if col not in num_cols]

df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

print(df_encoded.head())

scaler = StandardScaler()

X_num = df_encoded.drop(columns=['charges'])
X_num_scaled = scaler.fit_transform(X_num[num_cols[:-1]])

for i, col in enumerate(num_cols[:-1]):
    X_num[col] = X_num_scaled[:, i]

df_final = pd.concat([X_num, df_encoded['charges']], axis=1)

joblib.dump(scaler, 'scaler.pkl')