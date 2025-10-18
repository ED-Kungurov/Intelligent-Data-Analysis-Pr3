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

df = pd.read_csv("insurance_preprocessed.csv")

df_final = df.copy()

X = df_final.drop(columns=['charges'])
y = df_final['charges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print("\nКоэффициенты модели:")
for col, coef in zip(X.columns, model.coef_):
    print(f"{col}: {coef:.3f}")

print("Размеры выборок:")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)

#Оценка модели на тесте
y_pred = model.predict(X_test)
print("\nМетрики на тестовой выборке:")
print("R2:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

kf = KFold(n_splits=5, shuffle=True, random_state=42)
r2_scores = cross_val_score(model, X, y, cv=kf, scoring='r2')
mse_scores = -cross_val_score(model, X, y, cv=kf, scoring='neg_mean_squared_error')

print("\nКросс-валидация (5 фолдов):")
print("R^2 по фолдам:", r2_scores)
print("Средний R2:", r2_scores.mean())
print("MSE по фолдам:", mse_scores)
print("Средний MSE:", mse_scores.mean())
