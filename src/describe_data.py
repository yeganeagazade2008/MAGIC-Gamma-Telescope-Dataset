import pandas as pd
CLEAN_PATH = "data/telescope_clean.csv"
df = pd.read_csv(CLEAN_PATH)
pd.set_option("display.width", 200)
print(df.describe().round(2).T)