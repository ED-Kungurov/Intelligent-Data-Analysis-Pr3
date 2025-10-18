import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

df = pd.read_csv("insurance_preprocessed.csv")
num_cols = ['age', 'bmi', 'children', 'charges']

for col in num_cols:
    plt.figure()
    plt.hist(df[col], bins=30, color='skyblue', edgecolor='black')
    plt.title(f'гистограмма {col}')
    plt.xlabel(col)
    plt.ylabel('частота')
    plt.show()

for col in num_cols:
    plt.figure()
    stats.probplot(df[col], dist="norm", plot=plt)
    plt.title(f'QQ для {col}')
    plt.show()

for col in num_cols:
    plt.figure()
    sns.kdeplot(df[col], shade=True)
    plt.title(f'KDE {col}')
    plt.show()

plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('корреляционная матрица')
plt.show()

for x in ['age', 'bmi', 'children']:
    plt.figure()
    sns.scatterplot(x=df[x], y=df['charges'])
    plt.title(f'Charges от {x}')
    plt.show()

cat_cols = [col for col in df.columns if df[col].nunique() == 2 or 'region' in col]
for col in cat_cols:
    plt.figure()
    sns.boxplot(x=df[col], y=df['charges'])
    plt.title(f'Boxplot charges от {col}')
    plt.show()

plt.figure()
sns.histplot(df['charges'], bins=30, kde=True)
plt.title('Распределение целевой переменной charges')
plt.show()

