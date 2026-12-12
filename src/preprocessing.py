import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    PowerTransformer,
    FunctionTransformer
)
from sklearn.pipeline import Pipeline


LOG_FEATURES = ["fLength", "fWidth"]
POWER_FEATURES = ["fAsym", "fM3Long"]


def add_features(X):
    X = X.copy()

    X["elongation"] = X["fWidth"] / X["fLength"]

    X["ellipse_area"] = (
        np.pi * X["fLength"] * X["fWidth"]
    )

    X["concentration_diff"] = (
        X["fConc"] - X["fConc1"]
    )

    return X


def build_preprocessor(
    use_transformations=False,
    use_feature_engineering=False
):
    steps = []

    if use_feature_engineering:
        steps.append(
            ("feature_engineering",
             FunctionTransformer(add_features))
        )

    if use_transformations:
        transformer = ColumnTransformer(
            transformers=[
                (
                    "log",
                    FunctionTransformer(np.log1p),
                    LOG_FEATURES
                ),
                (
                    "power",
                    PowerTransformer(
                        method="yeo-johnson",
                        standardize=False
                    ),
                    POWER_FEATURES
                )
            ],
            remainder="passthrough"
        )

        steps.append(("transformations", transformer))

    steps.append(("scaler", StandardScaler()))

    return Pipeline(steps)