import pandas as pd
CLEAN_PATH = "data/telescope_clean.csv"
df = pd.read_csv(CLEAN_PATH)
features = df.drop(columns="class")
q1 = features.quantile(0.25)
q3 = features.quantile(0.75)
iqr = q3 - q1
low = q1 - 1.5 * iqr
high = q3 + 1.5 * iqr
outside = (features < low) | (features > high)
print("Outliers per column (count):")
print(outside.sum())
print()
print("Outliers per column (% of rows):")
print((outside.mean() * 100).round(1))
print()
print("fAlpha outside 0-90:", ((df["fAlpha"] < 0) | (df["fAlpha"] > 90)).sum())
print("fConc outside 0-1:", ((df["fConc"] < 0) | (df["fConc"] > 1)).sum())
print("fConc1 outside 0-1:", ((df["fConc1"] < 0) | (df["fConc1"] > 1)).sum())