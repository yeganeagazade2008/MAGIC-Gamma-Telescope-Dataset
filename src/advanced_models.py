# Advanced models: SVM and Neural Network

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate

from dataset import load_clean, split_xy

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


def train_svm(X_train, y_train):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    return model


def train_mlp(X_train, y_train):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=500,
            early_stopping=True,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba)
    }

    return metrics, y_proba


def cross_validate_model(model, X_train, y_train, cv_splits=5):
    cv = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    summary = {}

    for metric in scoring:
        values = scores[f"test_{metric}"]
        summary[f"{metric}_mean"] = float(np.mean(values))
        summary[f"{metric}_std"] = float(np.std(values))

    return summary


def save_results(name, metrics, y_proba):
    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([metrics]).to_csv(
        output_dir / f"{name}.csv",
        index=False
    )

    np.save(output_dir / f"{name}_proba.npy", y_proba)


def main():
    df = load_clean()

    X_train, X_test, y_train, y_test = split_xy(df)

    print("Training set:", X_train.shape)
    print("Test set:", X_test.shape)

    print("\nTraining SVM...")
    svm_model = train_svm(X_train, y_train)
    print("SVM training completed")

    svm_metrics, svm_proba = evaluate_model(
        svm_model, X_test, y_test
    )

    print("\nSVM Results:")

    for name, value in svm_metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nTraining MLP...")
    mlp_model = train_mlp(X_train, y_train)
    print("MLP training completed")

    mlp_metrics, mlp_proba = evaluate_model(
        mlp_model, X_test, y_test
    )

    print("\nMLP Results:")

    for name, value in mlp_metrics.items():
        print(f"{name}: {value:.4f}")

    # Save test results
    save_results("svm", svm_metrics, svm_proba)
    save_results("mlp", mlp_metrics, mlp_proba)

    test_summary = pd.DataFrame([
        {"model": "svm", **svm_metrics},
        {"model": "mlp", **mlp_metrics}
    ])

    test_summary.to_csv(
        "results/advanced_models_summary.csv",
        index=False
    )

    # 5-fold Cross-Validation
    print("\nStarting 5-fold Cross-Validation...")

    models = {
        "svm": svm_model,
        "mlp": mlp_model
    }

    cv_rows = []

    for name, model in models.items():
        cv_summary = cross_validate_model(
            model,
            X_train,
            y_train,
            cv_splits=5
        )

        cv_rows.append({
            "model": name,
            **cv_summary
        })

        print(f"\n=== {name.upper()} 5-fold CV ===")

        for metric, value in cv_summary.items():
            print(f"{metric}: {value:.4f}")

    pd.DataFrame(cv_rows).to_csv(
        "results/advanced_models_cv.csv",
        index=False
    )

    print("\nResults saved successfully")


if __name__ == "__main__":
    main()