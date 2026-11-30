import pandas as pd
RAW_PATH = "data/telescope_data.csv"
CLEAN_PATH = "data/telescope_clean.csv"
df = pd.read_csv(RAW_PATH, index_col=0)
rows_before = len(df)
df_clean = df.drop_duplicates().reset_index(drop=True)
rows_after = len(df_clean)
print("Rows before:", rows_before)
print("Rows after:", rows_after)
print("Duplicates removed:", rows_before - rows_after)
print()
print("Class counts after cleaning:")
print(df_clean["class"].value_counts())
df_clean.to_csv(CLEAN_PATH, index=False)
print()
print("Saved to", CLEAN_PATH)