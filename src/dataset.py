"""Shared loading and train/test split for the cleaned MAGIC data."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data" / "telescope_clean.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2
FEATURES = [
    "fLength", "fWidth", "fSize", "fConc", "fConc1",
    "fAsym", "fM3Long", "fM3Trans", "fAlpha", "fDist",
]
TARGET = "class"


def load_clean(path=CLEAN_PATH, encode=True):
    """Read the cleaned CSV. If encode: g -> 1 (gamma), h -> 0 (hadron)."""
    df = pd.read_csv(path)
    if encode:
        unknown = set(df[TARGET].unique()) - {"g", "h"}
        if unknown:
            raise ValueError(f"Unexpected class labels: {unknown}")
        df[TARGET] = (df[TARGET] == "g").astype(int)
    return df


def quality_report(df):
    """Shape, missing values, duplicates and class balance."""
    return {
        "n_rows": int(len(df)),
        "n_features": len(FEATURES),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": {int(k): int(v) for k, v in df[TARGET].value_counts().items()},
        "class_fractions": {int(k): round(float(v), 4)
                            for k, v in df[TARGET].value_counts(normalize=True).items()},
    }


def split_xy(df=None, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Shared stratified split: X_train, X_test, y_train, y_test."""
    if df is None:
        df = load_clean()
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
