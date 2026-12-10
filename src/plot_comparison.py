from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def create_comparison_plot(data, metrics, title, output_path):
    models = data["model"].tolist()
    model_labels = {
    "mlp": "MLP",
    "svm": "SVM",
    "knn": "KNN",
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Naive Bayes",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "random_forest_tuned": "Random Forest Tuned",
    "xgboost_tuned": "XGBoost Tuned"
}

    x = np.arange(len(metrics))
    width = 0.85 / len(models)

    plt.figure(figsize=(22, 9))
    for i, model in enumerate(models):
        values = [
            data.loc[data["model"] == model, metric].iloc[0]
            for metric in metrics
        ]

        positions = x + (i - (len(models) - 1) / 2) * width

        bars = plt.bar(
            positions,
            values,
            width,
            label=model_labels.get(model, model.replace("_", " ").title())        )

        plt.bar_label(
            bars,
            fmt="%.2f",
            fontsize=7,
            padding=2
        )

    plt.title(title, fontsize=15)
    plt.xlabel("Evaluation Metrics")
    plt.ylabel("Score")
    plt.xticks(x, [m.replace("_", "-").upper() for m in metrics])
    plt.ylim(0, 1.12)
    plt.legend(
    title="Models",
    loc="upper left",
    bbox_to_anchor=(1.01, 1)
)    
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.subplots_adjust(right=0.82)

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Graph saved: {output_path}")


def main():
    project_root = Path(__file__).resolve().parent.parent
    results_dir = project_root / "results"
    plots_dir = results_dir / "plots"

    plots_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(
        results_dir / "final_model_comparison.csv"
    )

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    ]

    # Test results
    test_data = data[["model"] + [
        f"test_{metric}" for metric in metrics
    ]].copy()

    test_data.columns = ["model"] + metrics

    create_comparison_plot(
        test_data,
        metrics,
        "Model Performance Comparison - Test Set",
        plots_dir / "test_metrics_comparison.png"
    )

    # Cross-validation results
    cv_data = data[["model"] + [
        f"cv_{metric}_mean" for metric in metrics
    ]].copy()

    cv_data.columns = ["model"] + metrics

    create_comparison_plot(
        cv_data,
        metrics,
        "Model Performance Comparison - 5-Fold Cross-Validation",
        plots_dir / "cv_metrics_comparison.png"
    )

    print("\nAll comparison graphs created successfully!")


if __name__ == "__main__":
    main()