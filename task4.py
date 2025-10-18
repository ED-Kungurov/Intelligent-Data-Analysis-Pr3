import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm

df = pd.read_csv("insurance_preprocessed.csv")
num_cols = ['age', 'bmi', 'children', 'charges']

percentiles = [1, 5, 25, 50, 75, 95, 99]
for col in num_cols:
    print(np.percentile(df[col], percentiles))

for col in num_cols:
    skewness = stats.skew(df[col])
    kurtosis = stats.kurtosis(df[col])
    print(f"\n{col}: асимметрия {skewness:.3f}, эксцесс {kurtosis:.3f}")

for col in num_cols:
    stat, p = stats.shapiro(df[col])
    print(f"\nШапиро уилка{col}: статистика {stat:.3f}, p={p:.3f}")
    if p > 0.05:
        print("Распределение нормальное")
    else:
        print("Распределение не нормальное")

cat_cols = [col for col in df.columns if df[col].nunique() == 2 or 'region' in col]
for i in range(len(cat_cols)):
    for j in range(i+1, len(cat_cols)):
        table = pd.crosstab(df[cat_cols[i]], df[cat_cols[j]])
        chi2, p, dof, expected = stats.chi2_contingency(table)
        print(f"\nChi2 тест {cat_cols[i]} , {cat_cols[j]}: p={p:.3f}")

for col in cat_cols:
    if df[col].nunique() == 2:
        groups = df.groupby(col)['charges'].apply(list)
        t_stat, p_val = stats.ttest_ind(groups.iloc[0], groups.iloc[1])
        print(f"\nTтест charges {col}: t={t_stat:.3f}, p={p_val:.3f}")

for col in cat_cols:
    if df[col].nunique() > 2:
        groups = [df['charges'][df[col]==val] for val in df[col].unique()]
        f_stat, p_val = stats.f_oneway(*groups)
        print(f"\nANOVA charges {col}: F={f_stat:.3f}, p={p_val:.3f}")

X = df.drop(columns=['charges'])
X = X.astype(float)
X = sm.add_constant(X)

vif_data = pd.DataFrame()
vif_data['feature'] = X.columns
vif_data['VIF'] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
print("\nVIF для предикторов")
print(vif_data)

plt.figure(figsize=(8,6))
sns.heatmap(df[num_cols[:-1]].corr(), annot=True, cmap='coolwarm')
plt.title("Корреляция между числовыми предикторами")
plt.show()