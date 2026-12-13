CLASSICAL_MODELS = [
    "logistic_regression",
    "knn",
    "naive_bayes"
]

ADVANCED_MODELS = [
    "svm",
    "mlp"
]

TREE_MODELS = [
    "decision_tree",
    "random_forest",
    "xgboost",
    "random_forest_tuned",
    "xgboost_tuned"
]

ALL_MODELS = CLASSICAL_MODELS + ADVANCED_MODELS + TREE_MODELS

EDA_OUTPUTS = [
    "results/eda/describe.csv",
    "results/eda/quality_report.json",
    "results/eda/iqr_outliers.csv",
    "results/eda/class_balance.png",
    "results/eda/boxplots.png",
    "results/eda/histograms.png",
    "results/eda/correlation_heatmap.png"
]

PREPROCESSING_OUTPUTS = [
    "results/preprocessing_experiment.csv"
]

CLASSICAL_OUTPUTS = [
    "results/classical_models_summary.csv",
    "results/classical_models_cv.csv"
] + expand(
    "results/{model}.csv",
    model=CLASSICAL_MODELS
) + expand(
    "results/{model}_proba.npy",
    model=CLASSICAL_MODELS
)

ADVANCED_OUTPUTS = [
    "results/advanced_models_summary.csv",
    "results/advanced_models_cv.csv"
] + expand(
    "results/{model}.csv",
    model=ADVANCED_MODELS
) + expand(
    "results/{model}_proba.npy",
    model=ADVANCED_MODELS
)

TREE_OUTPUTS = [
    "results/trees_summary.csv",
    "results/trees_cv.csv",
    "results/rf_importance.png",
    "results/rf_permutation.png"
] + expand(
    "results/{model}.csv",
    model=TREE_MODELS
) + expand(
    "results/{model}_proba.npy",
    model=TREE_MODELS
)

FINAL_OUTPUTS = [
    "results/final_model_comparison.csv",
    "results/plots/test_metrics_comparison.png",
    "results/plots/cv_metrics_comparison.png",
    "results/plots/roc_curves.png"
]


rule all:
    input:
        EDA_OUTPUTS,
        PREPROCESSING_OUTPUTS,
        CLASSICAL_OUTPUTS,
        ADVANCED_OUTPUTS,
        TREE_OUTPUTS,
        FINAL_OUTPUTS


rule clean_data:
    input:
        raw="data/telescope_data.csv",
        script="src/clean_data.py"
    output:
        "data/telescope_clean.csv"
    shell:
        "python src/clean_data.py"


rule eda:
    input:
        raw="data/telescope_data.csv",
        clean="data/telescope_clean.csv",
        dataset="src/dataset.py",
        script="src/eda.py"
    output:
        EDA_OUTPUTS
    shell:
        "python src/eda.py"


rule preprocessing_experiment:
    input:
        clean="data/telescope_clean.csv",
        dataset="src/dataset.py",
        preprocessing="src/preprocessing.py",
        script="src/preprocessing_experiment.py"
    output:
        PREPROCESSING_OUTPUTS
    shell:
        "python src/preprocessing_experiment.py"


rule classical_models:
    input:
        clean="data/telescope_clean.csv",
        dataset="src/dataset.py",
        preprocessing="src/preprocessing.py",
        preprocessing_experiment="results/preprocessing_experiment.csv",
        script="src/classical_models.py"
    output:
        CLASSICAL_OUTPUTS
    shell:
        "python src/classical_models.py"


rule advanced_models:
    input:
        clean="data/telescope_clean.csv",
        dataset="src/dataset.py",
        script="src/advanced_models.py"
    output:
        ADVANCED_OUTPUTS
    shell:
        "python src/advanced_models.py"


rule trees:
    input:
        clean="data/telescope_clean.csv",
        dataset="src/dataset.py",
        script="src/trees.py"
    output:
        TREE_OUTPUTS
    shell:
        "python src/trees.py"


rule final_comparison:
    input:
        classical_test="results/classical_models_summary.csv",
        classical_cv="results/classical_models_cv.csv",
        advanced_test="results/advanced_models_summary.csv",
        advanced_cv="results/advanced_models_cv.csv",
        trees_test="results/trees_summary.csv",
        trees_cv="results/trees_cv.csv",
        script="src/final_comparison.py"
    output:
        "results/final_model_comparison.csv"
    shell:
        "python src/final_comparison.py"


rule plot_comparison:
    input:
        comparison="results/final_model_comparison.csv",
        script="src/plot_comparison.py"
    output:
        "results/plots/test_metrics_comparison.png",
        "results/plots/cv_metrics_comparison.png"
    shell:
        "python src/plot_comparison.py"


rule plot_roc:
    input:
        comparison="results/final_model_comparison.csv",
        clean="data/telescope_clean.csv",
        dataset="src/dataset.py",
        probabilities=expand(
            "results/{model}_proba.npy",
            model=ALL_MODELS
        ),
        script="src/plot_roc.py"
    output:
        "results/plots/roc_curves.png"
    shell:
        "python src/plot_roc.py"