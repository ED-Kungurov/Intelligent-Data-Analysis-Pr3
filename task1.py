import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

df = pd.read_csv("insurance.csv")

print("Размерность данных:", df.shape)
print("\nПервые 5 строк:\n", df.head())
print("\nТипы данных:\n", df.dtypes)
print("\nПропущенные значения:\n", df.isnull().sum())
print("\nОсновные статистические характеристики:\n", df.describe())
