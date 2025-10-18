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

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)

residuals = y_test - y_pred

plt.figure(figsize=(6,4))
sns.scatterplot(x=y_pred, y=residuals)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Предсказанные значения')
plt.ylabel('Остатки')
plt.title('График остатков')
plt.show()

plt.figure()
stats.probplot(residuals, dist="norm", plot=plt)
plt.title("QQ остатков")
plt.show()

shapiro_stat, shapiro_p = stats.shapiro(residuals)
print(f"Shapiro Wilk остатков: статистика {shapiro_stat:.3f}, p^{shapiro_p:.3f}")

plt.figure(figsize=(6,4))
sns.scatterplot(x=y_pred, y=np.abs(residuals))
plt.xlabel('Предсказанные значения')
plt.ylabel('Абсолютные остатки')
plt.title('Проверка гомоскедастичности')
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(residuals)
plt.title('Boxplot остатков')
plt.show()

#Остатки это величина насколько сильно модель ошибается при каждом предсказании
#чем выше по y тем сильнее ошиблась 
# по сути видно что она часто незначительно преуменьшает значения. Так же иногда при больших charges она сильно ошибается но это достаточно редко
# как я уже написал она при разных значениях ошибается по разному а значит есть гетероскедастичность
#а вот qq график показывает что она ошибается систематически. а еще то что модель не любит большие charges, точки на краях графика далеко от красной линии