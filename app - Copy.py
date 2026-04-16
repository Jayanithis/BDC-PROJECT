import pandas as pd
import numpy as np
import os

# Load the JHU dataset
df = pd.read_csv("time_series_covid19_confirmed_global.csv")

# Group by country/region
df_grouped = df.groupby("Country/Region").sum(numeric_only=True)
df_grouped = df_grouped.drop(columns=["Lat", "Long"], errors="ignore")

# Create adjacency matrix (simple: connect each country to every other)
countries = df_grouped.index.tolist()
n = len(countries)
A = np.ones((n, n)) - np.eye(n)

# Create feature matrix (daily case counts per country)
X = df_grouped.values

# Normalize features
X = (X - X.min()) / (X.max() - X.min() + 1e-8)

# Save processed data
os.makedirs("dataset", exist_ok=True)
np.save("dataset/features.npy", X)
np.save("dataset/adjacency.npy", A)
np.save("dataset/countries.npy", np.array(countries))

print(" Data preprocessing complete. Files saved in dataset/")
