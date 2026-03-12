# ================================
# UNEMPLOYMENT RATE ANALYSIS PROJECT
# ================================

# 1. Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Make plots look better
sns.set_style("whitegrid")

# 2. Load Dataset (Path kept same as yours)
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "Unemployment in India.csv")

df = pd.read_csv(csv_path)


# 3. Basic Information
print("First 5 Rows:\n", df.head())
print("\nDataset Info:\n")
print(df.info())
print("\nStatistical Summary:\n", df.describe())

# 4. Data Cleaning
df = df.dropna()

# Remove extra spaces in column names
df.columns = df.columns.str.strip()
print("\nColumns in dataset:\n", df.columns)

# Convert Date column properly
df['Date'] = pd.to_datetime(df['Date'])

# Sort by Date
df = df.sort_values(by='Date')

print("\nMissing Values After Cleaning:\n", df.isnull().sum())

# ================================
# 5. Overall Unemployment Trend (Improved)
# ================================

# Take average unemployment per date (avoids messy spikes)
df_avg = df.groupby('Date')['Estimated Unemployment Rate (%)'].mean()

plt.figure(figsize=(14,6))
plt.plot(df_avg.index, df_avg.values, linewidth=2)

plt.title("Average Unemployment Rate Over Time", fontsize=16)
plt.xlabel("Date", fontsize=12)
plt.ylabel("Unemployment Rate (%)", fontsize=12)

plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.show()

# ================================
# 6. Covid Impact Analysis
# ================================

covid_start = pd.to_datetime("2020-03-01")

before_covid = df[df['Date'] < covid_start]
during_covid = df[df['Date'] >= covid_start]

print("\nAverage Unemployment Before Covid:",
      before_covid['Estimated Unemployment Rate (%)'].mean())

print("Average Unemployment During Covid:",
      during_covid['Estimated Unemployment Rate (%)'].mean())

# Boxplot Comparison
plt.figure(figsize=(8,5))
df['Covid_Period'] = df['Date'] >= covid_start

sns.boxplot(x='Covid_Period',
            y='Estimated Unemployment Rate (%)',
            data=df)

plt.title("Before vs During Covid Unemployment", fontsize=14)
plt.xlabel("False = Before Covid | True = During Covid")
plt.ylabel("Unemployment Rate (%)")
plt.tight_layout()
plt.show()

# ================================
# 7. State-wise Analysis
# ================================

if 'Region' in df.columns:
    state_avg = df.groupby("Region")["Estimated Unemployment Rate (%)"].mean().sort_values(ascending=False)

    plt.figure(figsize=(14,6))
    state_avg.head(10).plot(kind='bar')

    plt.title("Top 10 States by Average Unemployment Rate", fontsize=14)
    plt.ylabel("Unemployment Rate (%)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# ================================
# 8. Urban vs Rural Analysis
# ================================

if 'Area' in df.columns:
    plt.figure(figsize=(8,5))
    sns.boxplot(x="Area",
                y="Estimated Unemployment Rate (%)",
                data=df)

    plt.title("Urban vs Rural Unemployment Comparison", fontsize=14)
    plt.xlabel("Area")
    plt.ylabel("Unemployment Rate (%)")
    plt.tight_layout()
    plt.show()

# ================================
# 9. Correlation Matrix
# ================================

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            fmt=".2f",
            cmap='coolwarm')

plt.title("Correlation Matrix", fontsize=14)
plt.tight_layout()
plt.show()

# ================================
# 10. Monthly Trend Analysis
# ================================

df['Month'] = df['Date'].dt.month
monthly_avg = df.groupby('Month')["Estimated Unemployment Rate (%)"].mean()

plt.figure(figsize=(10,5))
monthly_avg.plot(marker='o')

plt.title("Average Monthly Unemployment Trend", fontsize=14)
plt.xlabel("Month")
plt.ylabel("Unemployment Rate (%)")
plt.grid(True)
plt.tight_layout()
plt.show()

# ================================
# 11. Simple Prediction Model
# ================================

df['Time_Index'] = np.arange(len(df))

X = df[['Time_Index']]
y = df['Estimated Unemployment Rate (%)']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel R² Score:", model.score(X_test, y_test))

# Prediction Graph
plt.figure(figsize=(12,6))
plt.scatter(df['Time_Index'], y, alpha=0.5)
plt.plot(df['Time_Index'], model.predict(X), linewidth=2)

plt.title("Unemployment Rate Prediction (Linear Regression)", fontsize=14)
plt.xlabel("Time Index")
plt.ylabel("Unemployment Rate (%)")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nAnalysis Completed Successfully!")