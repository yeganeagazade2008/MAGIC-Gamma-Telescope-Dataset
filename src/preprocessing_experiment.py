from pathlib import Path

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

from dataset import load_clean, split_xy
from preprocessing import build_preprocessor


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def main():
    df = load_clean()

    X_train, _, y_train, _ = split_xy(df)

    experiments = {
        "baseline": (False, False),
        "transformations": (True, False),
        "feature_engineering": (False, True),
        "combined": (True, True)
    }

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),
        "knn": KNeighborsClassifier(n_neighbors=15, n_jobs=-1)
    }

    cv = StratifiedKFold(
        n_splits=5,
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

    results = []

    for model_name, model in models.items():

        for experiment, settings in experiments.items():

            use_transformations, use_features = settings

            pipeline = Pipeline([
                (
                    "preprocessing",
                    build_preprocessor(
                        use_transformations=use_transformations,
                        use_feature_engineering=use_features
                    )
                ),
                ("model", model)
            ])

            scores = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                error_score="raise"
            )

            row = {
                "model": model_name,
                "experiment": experiment
            }

            for metric in scoring:
                row[f"{metric}_mean"] = (
                    scores[f"test_{metric}"].mean()
                )
                row[f"{metric}_std"] = (
                    scores[f"test_{metric}"].std()
                )

            results.append(row)

            print(
                f"{model_name} | {experiment} | "
                f"ROC-AUC: {row['roc_auc_mean']:.4f}"
            )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        ["model", "roc_auc_mean"],
        ascending=[True, False]
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output = RESULTS_DIR / "preprocessing_experiment.csv"

    results_df.to_csv(output, index=False)

    print("\nPreprocessing Experiment Results:")
    print(results_df.round(4).to_string(index=False))

    print(f"\nResults saved to: {output}")


if __name__ == "__main__":
    main()