# Tree-based models: Decision Tree, Random Forest, XGBoost

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate
)

from xgboost import XGBClassifier
from dataset import load_clean, split_xy


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RANDOM_STATE = 42


# Decision Tree
def train_decision_tree(x_train, y_train, max_depth=None):
    model = DecisionTreeClassifier(
        random_state=RANDOM_STATE,
        max_depth=max_depth
    )
    model.fit(x_train, y_train)
    return model


# Random Forest
def train_random_forest(x_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE
    )
    model.fit(x_train, y_train)
    return model


# XGBoost
def train_xgboost(x_train, y_train):
    model = XGBClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=1
    )
    model.fit(x_train, y_train)
    return model


# Evaluation metrics
def evaluate_model(model, x_test, y_test):
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba)
    }


# Save individual results
def save_results(model, name, x_test, y_test):
    metrics = evaluate_model(model, x_test, y_test)

    pd.DataFrame([metrics]).to_csv(
        RESULTS_DIR / f"{name}.csv",
        index=False
    )

    y_proba = model.predict_proba(x_test)[:, 1]

    np.save(
        RESULTS_DIR / f"{name}_proba.npy",
        y_proba
    )

    return metrics


# Cross-validation
def cross_validate_model(model, x_train, y_train):
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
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
        x_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    summary = {}

    for metric in scoring:
        values = scores[f"test_{metric}"]

        summary[f"{metric}_mean"] = float(np.mean(values))
        summary[f"{metric}_std"] = float(np.std(values))

    return summary


# Feature importance
def get_feature_importance(model, x_train):
    importance = pd.Series(
        model.feature_importances_,
        index=x_train.columns
    )

    return importance.sort_values(ascending=False)


# Permutation importance
def get_permutation_importance(model, x_test, y_test):
    result = permutation_importance(
        model,
        x_test,
        y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="roc_auc"
    )

    importance = pd.Series(
        result.importances_mean,
        index=x_test.columns
    )

    return importance.sort_values(ascending=False)


# Plot feature importance
def plot_importance(importance, title, path):
    plt.figure(figsize=(10, 6))

    importance.sort_values().plot(kind="barh")

    plt.title(title)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


# Random Forest hyperparameter search
def random_forest_search():
    param_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [8, 12, 16, None],
        "min_samples_leaf": [1, 2, 5]
    }

    return RandomizedSearchCV(
        RandomForestClassifier(
            random_state=RANDOM_STATE
        ),
        param_distributions=param_dist,
        n_iter=8,
        cv=StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=RANDOM_STATE
        ),
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


# XGBoost hyperparameter search
def xgboost_search():
    param_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.05, 0.1, 0.2],
        "subsample": [0.8, 1.0]
    }

    return RandomizedSearchCV(
        XGBClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1
        ),
        param_distributions=param_dist,
        n_iter=8,
        cv=StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=RANDOM_STATE
        ),
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


def tune_random_forest(x_train, y_train):
    search = random_forest_search()
    search.fit(x_train, y_train)
    return search.best_estimator_


def tune_xgboost(x_train, y_train):
    search = xgboost_search()
    search.fit(x_train, y_train)
    return search.best_estimator_


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Shared dataset and split
    df = load_clean()

    x_train, x_test, y_train, y_test = split_xy(df)

    print("Training set:", x_train.shape)
    print("Test set:", x_test.shape)

    test_results = []
    cv_results = []

    models = {
        "decision_tree": DecisionTreeClassifier(
            max_depth=8,
            random_state=RANDOM_STATE
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE
        ),

        "xgboost": XGBClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=1
        ),

        "random_forest_tuned": random_forest_search(),

        "xgboost_tuned": xgboost_search()
    }

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(x_train, y_train)

        metrics = save_results(
            model,
            name,
            x_test,
            y_test
        )

        test_results.append({
            "model": name,
            **metrics
        })

        print(f"\n{name} Test Results:")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

        print(f"\nStarting Cross-Validation for {name}...")

        cv_metrics = cross_validate_model(
            model,
            x_train,
            y_train
        )

        cv_results.append({
            "model": name,
            **cv_metrics
        })

        for metric, value in cv_metrics.items():
            print(f"{metric}: {value:.4f}")

        if name == "random_forest":

            plot_importance(
                get_feature_importance(model, x_train),
                "Random Forest: Impurity Importance",
                RESULTS_DIR / "rf_importance.png"
            )

            plot_importance(
                get_permutation_importance(
                    model,
                    x_test,
                    y_test
                ),
                "Random Forest: Permutation Importance",
                RESULTS_DIR / "rf_permutation.png"
            )

    pd.DataFrame(test_results).to_csv(
        RESULTS_DIR / "trees_summary.csv",
        index=False
    )

    pd.DataFrame(cv_results).to_csv(
        RESULTS_DIR / "trees_cv.csv",
        index=False
    )

    print("\nAll tree-based model results saved successfully!")


if __name__ == "__main__":
    main()