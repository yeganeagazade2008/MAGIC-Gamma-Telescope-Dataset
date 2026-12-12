from pathlib import Path
import pandas as pd


def main():
    project_root = Path(__file__).resolve().parent.parent
    results_dir = project_root / "results"

    # Load test results
    classical_test = pd.read_csv(
        results_dir / "classical_models_summary.csv"
    )

    advanced_test = pd.read_csv(
        results_dir / "advanced_models_summary.csv"
    )

    trees_test = pd.read_csv(
        results_dir / "trees_summary.csv"
    )

    # Load cross-validation results
    classical_cv = pd.read_csv(
        results_dir / "classical_models_cv.csv"
    )

    advanced_cv = pd.read_csv(
        results_dir / "advanced_models_cv.csv"
    )

    trees_cv = pd.read_csv(
        results_dir / "trees_cv.csv"
    )

    # Combine test results
    test_results = pd.concat(
        [classical_test, advanced_test, trees_test],
        ignore_index=True
    )

    test_results = test_results.rename(
        columns={
            col: f"test_{col}"
            for col in test_results.columns
            if col != "model"
        }
    )

    # Combine cross-validation results
    cv_results = pd.concat(
        [classical_cv, advanced_cv, trees_cv],
        ignore_index=True
    )

    cv_results = cv_results.rename(
        columns={
            col: f"cv_{col}"
            for col in cv_results.columns
            if col != "model"
        }
    )

    # Check model consistency
    if set(test_results["model"]) != set(cv_results["model"]):
        raise ValueError("Test and CV model names do not match")

    # Merge all results
    final_results = pd.merge(
        test_results,
        cv_results,
        on="model",
        validate="one_to_one"
    )

    # Sort by cross-validation ROC-AUC
    final_results = final_results.sort_values(
        by="cv_roc_auc_mean",
        ascending=False
    )

    # Save final comparison
    output_file = results_dir / "final_model_comparison.csv"

    final_results.to_csv(output_file, index=False)

    print("\nFinal Model Comparison:")
    print(final_results.to_string(index=False))

    print(f"\nTotal models: {len(final_results)}")

    print(f"Best model: {final_results.iloc[0]['model']}")

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()