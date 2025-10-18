import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from math import sqrt

df = pd.read_csv("insurance_preprocessed.csv")

df_final = df.copy()

X = df_final.drop(columns=['charges'])
y = df_final['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

residuals = y_test - y_pred

plt.figure(figsize=(6,6))
sns.scatterplot(x=y_test, y=y_pred)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linestyle='--')
plt.xlabel('Реальные значения')
plt.ylabel('Предсказанные значения')
plt.title('Предсказанные vs Реальные значения')
plt.show()

plt.figure(figsize=(6,4))
sns.scatterplot(x=y_pred, y=residuals)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Предсказанные значения')
plt.ylabel('Остатки')
plt.title('Остатки vs Предсказанные значения')
plt.show()

plt.figure()
sns.histplot(residuals, bins=30, kde=True)
plt.title("Гистограмма распределения остатков")
plt.xlabel("Остатки")
plt.ylabel("Частота")
plt.show()

coefficients = pd.Series(model.coef_, index=X.columns).sort_values(key=abs, ascending=False)

plt.figure(figsize=(8,6))
coefficients.plot(kind='bar')
plt.title("Коэффициенты модели LinearRegression")
plt.ylabel("Значение коэффициента")
plt.show()

plt.figure(figsize=(8,6))
sns.barplot(x=coefficients.values, y=coefficients.index, palette="viridis")
plt.xlabel("Влияние признака на charges")
plt.ylabel("Признак")
plt.title("Важность признаков")
plt.show()

