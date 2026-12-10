# Classical baseline models: Logistic Regression, KNN, Naive Bayes
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from preprocessing import build_preprocessor


def load_data(path: str):
    df = pd.read_csv(path)
    df["class"] = df["class"].map({"g": 1, "h": 0})
    y = df["class"]
    x = df.drop(columns=["class"])
    return x, y


def split_data(x, y):
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    return x_train, x_test, y_train, y_test


def train_logistic_regression(
    x_train, y_train, max_iter=1000, c_value=1.0
):
    model = Pipeline([
        ("preprocessing", build_preprocessor(
            use_transformations=True,
            use_feature_engineering=True
        )),
        ("clf", LogisticRegression(
            C=c_value,
            max_iter=max_iter,
            random_state=42
        ))
    ])

    model.fit(x_train, y_train)
    return model

def train_knn(x_train, y_train, n_neighbors=15):
    model = Pipeline([
        ("preprocessing", build_preprocessor(
            use_transformations=True,
            use_feature_engineering=False
        )),
        ("clf", KNeighborsClassifier(
            n_neighbors=n_neighbors,
            n_jobs=-1
        ))
    ])

    model.fit(x_train, y_train)
    return model


def train_naive_bayes(x_train, y_train):
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", GaussianNB()),
        ]
    )
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


def cross_validate_model(model, x_train, y_train, cv_splits: int = 5):
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    scores = cross_validate(model, x_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    summary = {}
    for metric in scoring:
        values = scores[f"test_{metric}"]
        summary[f"{metric}_mean"] = float(np.mean(values))
        summary[f"{metric}_std"] = float(np.std(values))
    return summary


def save_results(model, name: str, x_test, y_test, output_dir: str = "results"):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    metrics = evaluate_model(model, x_test, y_test)
    pd.DataFrame([metrics]).to_csv(out_path / f"{name}.csv", index=False)

    y_proba = model.predict_proba(x_test)[:, 1]
    np.save(out_path / f"{name}_proba.npy", y_proba)
    return metrics


def main():
    x, y = load_data("data/telescope_clean.csv")
    x_train, x_test, y_train, y_test = split_data(x, y)

    models = {
        "logistic_regression": train_logistic_regression(x_train, y_train),
        "knn": train_knn(x_train, y_train, n_neighbors=15),
        "naive_bayes": train_naive_bayes(x_train, y_train),
    }

    cv_rows = []
    test_rows = []

    for name, model in models.items():
        test_metrics = save_results(model, name, x_test, y_test)
        test_rows.append({"model": name, **test_metrics})

        cv_summary = cross_validate_model(model, x_train, y_train, cv_splits=5)
        cv_rows.append({"model": name, **cv_summary})

        print(f"=== {name} (test) ===")
        for k, v in test_metrics.items():
            print(f"  {k}: {v:.4f}")
        print(
            f"  5-fold CV ROC-AUC: {cv_summary['roc_auc_mean']:.4f} "
            f"+/- {cv_summary['roc_auc_std']:.4f}"
        )

    out_path = Path("results")
    out_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(test_rows).to_csv(out_path / "classical_models_summary.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(out_path / "classical_models_cv.csv", index=False)


if __name__ == "__main__":
    main()