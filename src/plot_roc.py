from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, roc_auc_score
from dataset import load_clean, split_xy


def main():
    project_root = Path(__file__).resolve().parent.parent
    results_dir = project_root / "results"
    plots_dir = results_dir / "plots"

    plots_dir.mkdir(parents=True, exist_ok=True)

    # Load the shared test dataset
    df = load_clean()
    _, _, _, y_test = split_xy(df)

    # Load model comparison
    comparison = pd.read_csv(
        results_dir / "final_model_comparison.csv"
    )

    model_labels = {
        "logistic_regression": "Logistic Regression",
        "knn": "KNN",
        "naive_bayes": "Naive Bayes",
        "decision_tree": "Decision Tree",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost",
        "random_forest_tuned": "Random Forest Tuned",
        "xgboost_tuned": "XGBoost Tuned",
        "svm": "SVM",
        "mlp": "MLP"
    }

    plt.figure(figsize=(12, 9))

    # Plot ROC curve for each model
    for model in comparison["model"]:

        probability_file = results_dir / f"{model}_proba.npy"

        y_proba = np.load(probability_file)

        if len(y_proba) != len(y_test):
            raise ValueError(
                f"Prediction length mismatch for {model}"
            )

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_score = roc_auc_score(y_test, y_proba)

        label = model_labels.get(model, model)

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{label} (AUC = {auc_score:.4f})"
        )

        print(f"{label}: ROC-AUC = {auc_score:.4f}")

    # Random classifier baseline
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random Classifier"
    )

    plt.title("ROC Curves - Model Comparison", fontsize=16)
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)

    plt.xlim(0, 1)
    plt.ylim(0, 1.02)

    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_file = plots_dir / "roc_curves.png"

    plt.savefig(output_file, dpi=300)
    plt.close()

    print(f"\nROC curves saved to: {output_file}")


if __name__ == "__main__":
    main()