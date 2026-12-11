# MAGIC Gamma Telescope Dataset

A group project for Computer Science at UFAZ.

## Project Overview

The goal of this project is to compare different machine
learning algorithms for binary classification using the
MAGIC Gamma Telescope Dataset.

The models classify observations into two categories:

- Gamma particles (1)
- Hadron particles (0)

## Dataset

The original dataset contains 19,020 observations
and 10 numerical features.

After removing 115 duplicate observations:

- Total samples: 18,905
- Gamma samples: 12,332 (65.23%)
- Hadron samples: 6,573 (34.77%)
- Training samples: 15,124 (80%)
- Testing samples: 3,781 (20%)
- Missing values: 0

A stratified train-test split with random_state=42
is used for all models.

## Methodology

1. Data cleaning
2. Exploratory Data Analysis (EDA)
3. Data preprocessing
4. Feature engineering
5. Model training
6. Hyperparameter tuning
7. 5-fold stratified cross-validation
8. Model evaluation and comparison
9. Results visualization

## Exploratory Data Analysis

The exploratory data analysis includes:

- Descriptive statistics
- Class distribution
- Missing value analysis
- Duplicate detection
- Outlier detection using the IQR method
- Feature distributions
- Boxplots
- Correlation heatmap
- Skewness analysis

Outliers were retained because extreme observations
may contain useful physical information.

## Data Preprocessing

StandardScaler is used for classical and advanced models.

Additional transformations were investigated to reduce
feature skewness:

- Log1p transformation for fLength and fWidth
- Yeo-Johnson transformation for fAsym and fM3Long

Tree-based models are trained without feature scaling.

Preprocessing is performed inside scikit-learn pipelines
to prevent data leakage during cross-validation.

## Feature Engineering

Three additional features were created:

| Feature | Formula |
|---|---|
| elongation | fWidth / fLength |
| ellipse_area | pi * fLength * fWidth |
| concentration_diff | fConc - fConc1 |

These features represent additional information about
the shape and concentration of telescope observations.

## Preprocessing Experiment

Four preprocessing configurations were compared using
Logistic Regression and KNN with 5-fold cross-validation
on the training set.

| Configuration | Logistic Regression ROC-AUC | KNN ROC-AUC |
|---|---:|---:|
| StandardScaler only | 0.8401 | 0.8968 |
| Transformations | 0.8396 | 0.9018 |
| Feature Engineering | 0.8427 | 0.9008 |
| Combined | 0.8432 | 0.9018 |

Based on these results:

- Logistic Regression uses transformations, feature
  engineering and StandardScaler.
- KNN uses transformations and StandardScaler.
- Naive Bayes, SVM and MLP use StandardScaler.
- Tree-based models use the original numerical features.

The experiment results are available in
`results/preprocessing_experiment.csv`.

## Machine Learning Models

### Classical Models

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Naive Bayes

### Tree-Based Models

- Decision Tree
- Random Forest
- XGBoost
- Tuned Random Forest
- Tuned XGBoost

### Advanced Models

- Support Vector Machine (SVM)
- Multi-Layer Perceptron (MLP)

## Hyperparameter Tuning

Random Forest and XGBoost were optimized using
RandomizedSearchCV.

Nested cross-validation was used to evaluate
the tuned models.

## Evaluation Metrics

All models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Mean ROC-AUC from stratified 5-fold cross-validation
is used as the main model comparison criterion.

## Test Set Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| XGBoost Tuned | 0.8916 | 0.8930 | 0.9473 | 0.9193 | 0.9382 |
| Random Forest Tuned | 0.8807 | 0.8824 | 0.9428 | 0.9116 | 0.9327 |
| Random Forest | 0.8778 | 0.8836 | 0.9359 | 0.9090 | 0.9329 |
| XGBoost | 0.8826 | 0.8874 | 0.9392 | 0.9125 | 0.9338 |
| MLP | 0.8778 | 0.8744 | 0.9489 | 0.9102 | 0.9261 |
| SVM | 0.8715 | 0.8624 | 0.9554 | 0.9065 | 0.9144 |
| KNN | 0.8503 | 0.8319 | 0.9655 | 0.8938 | 0.9029 |
| Decision Tree | 0.8403 | 0.8403 | 0.9323 | 0.8839 | 0.8649 |
| Logistic Regression | 0.8011 | 0.8103 | 0.9075 | 0.8562 | 0.8371 |
| Naive Bayes | 0.7302 | 0.7366 | 0.9128 | 0.8153 | 0.7514 |

## Cross-Validation Results

| Model | Mean Accuracy | Mean F1 | Mean ROC-AUC | ROC-AUC Std |
|---|---:|---:|---:|---:|
| XGBoost Tuned | 0.8802 | 0.9112 | 0.9345 | 0.0008 |
| Random Forest Tuned | 0.8759 | 0.9081 | 0.9342 | 0.0034 |
| Random Forest | 0.8785 | 0.9098 | 0.9334 | 0.0028 |
| XGBoost | 0.8793 | 0.9102 | 0.9319 | 0.0017 |
| MLP | 0.8678 | 0.9026 | 0.9209 | 0.0056 |
| SVM | 0.8676 | 0.9040 | 0.9156 | 0.0036 |
| KNN | 0.8414 | 0.8885 | 0.9018 | 0.0027 |
| Decision Tree | 0.8488 | 0.8890 | 0.8720 | 0.0068 |
| Logistic Regression | 0.8002 | 0.8554 | 0.8432 | 0.0058 |
| Naive Bayes | 0.7274 | 0.8144 | 0.7581 | 0.0105 |

## Visualizations

### Class Distribution

![Class Distribution](results/eda/class_balance.png)

### Correlation Heatmap

![Correlation Heatmap](results/eda/correlation_heatmap.png)

### Test Set Comparison

![Test Metrics](results/plots/test_metrics_comparison.png)

### Cross-Validation Comparison

![Cross-Validation Metrics](results/plots/cv_metrics_comparison.png)

### ROC Curves

![ROC Curves](results/plots/roc_curves.png)

### Random Forest Feature Importance

![Feature Importance](results/rf_importance.png)

### Permutation Importance

![Permutation Importance](results/rf_permutation.png)

## Project Structure

```text
MAGIC-Gamma-Telescope-Dataset/
├── data/
│   ├── telescope_data.csv
│   └── telescope_clean.csv
├── src/
│   ├── clean_data.py
│   ├── dataset.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── preprocessing_experiment.py
│   ├── classical_models.py
│   ├── advanced_models.py
│   ├── trees.py
│   ├── final_comparison.py
│   ├── plot_comparison.py
│   └── plot_roc.py
├── results/
│   ├── eda/
│   ├── plots/
│   ├── preprocessing_experiment.csv
│   ├── classical_models_summary.csv
│   ├── advanced_models_summary.csv
│   ├── trees_summary.csv
│   └── final_model_comparison.csv
├── tests/
├── environment.yml
├── pytest.ini
├── Snakefile
└── README.md
```

## Installation

Create the Conda environment:

```bash
conda env create -f environment.yml
conda activate magic
```

## Running the Project

The complete machine learning workflow is automated
using Snakemake.

Run the project:

```bash
snakemake --cores 1
```

Check the workflow without executing it:

```bash
snakemake --dry-run --cores 1
```

The workflow includes data cleaning, EDA, preprocessing
experiments, model training, cross-validation, final
comparison and visualization.

The complete workflow was successfully executed,
with all 10 Snakemake steps completed.

Execution time depends on the available hardware.

## Testing

Run the automated tests:

```bash
python -m pytest -v
```

## Conclusion

Tuned XGBoost achieved the highest mean cross-validation
ROC-AUC (0.9345) and the highest test ROC-AUC (0.9382).

It also achieved the highest test accuracy (0.8916),
precision (0.8930) and F1-score (0.9193).

KNN achieved the highest test recall (0.9655).

Additional preprocessing improved the observed performance
of Logistic Regression and KNN.

MLP and SVM also demonstrated competitive performance.

Overall, tree-based ensemble models achieved the strongest
ROC-AUC results on this dataset.

However, the differences between the leading models
were small, and statistical significance was not tested.

The same test split was evaluated before and after
preprocessing changes, so the final test results should
not be interpreted as a completely independent evaluation.

## Authors and Contributions

| Team Member | Contribution |
|---|---|
| Gular Hagverdiyeva | Data Cleaning and Exploratory Data Analysis |
| Tovuz Seyidova | Preprocessing and Feature Engineering |
| Elnur Guliyev | Classical Models |
| Yegana Aghazada | Tree-Based Models and Hyperparameter Tuning |
| Nazani Garayeva | SVM, MLP, Additional Preprocessing and Feature Engineering, Final Model Comparison, Visualization and Project Integration |
| Esra Mammadova | Report Writing and Documentation |

Group Machine Learning Project — UFAZ.

## License

The project code is licensed under the MIT License.
The dataset is licensed under CC BY 4.0.
See [LICENSE](LICENSE) and [Data Documentation](data/README.md).
