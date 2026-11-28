# Tree-based models: Decision Tree, Random Forest, XGBoost
import pandas as pd

def load_data(path):
    df = pd.read_csv(path, index_col=0)
    df["class"] = df["class"].map({"g": 1, "h": 0})
    y = df["class"]
    x = df.drop(columns=["class"])
    return x, y