import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

df = pd.read_csv("insurance.csv")
num_cols = ['age', 'bmi', 'children', 'charges']
#for col in num_cols:
#    plt.figure()
#    sns.boxplot(x=df[col])
#    plt.title(f'Boxplot для {col}')
#    plt.show()
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"{col}: выбросов = {len(outliers)}")


for col in ['bmi', 'charges']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df = df[(df[col] >= lower) & (df[col] <= upper)]

cat_cols = ['sex', 'smoker', 'region']
for col in cat_cols:
    print(f"\n{col} уникальные значения:\n", df[col].value_counts())
    

df = pd.get_dummies(df, drop_first=True)

df.to_csv("insurance_preprocessed.csv", index=False)

ndf = pd.read_csv("insurance_preprocessed.csv")
sns.boxplot(data=ndf[['bmi', 'charges']])
plt.show()#да оно так же выводит и показывает выбросы, но как я понял они образуются из за того что данные в принципе сильно отличаются, и даннныечто раньше были нормой стали выбросами. 