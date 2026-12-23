import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'heart.csv')
PLOT_DIR = os.path.join(os.path.dirname(__file__), 'plot')

os.makedirs(PLOT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print('dataset with headings')
print(df.head())
df.info()

print('Explorative Data Analysis')
print(df.describe())
print(df.isnull().sum())

print('Data visualization')
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.savefig(os.path.join(PLOT_DIR, 'correlation_heatmap.png'))
plt.close()

x = df.drop(columns=['target'])
y = df['target']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)