EDA_OUTPUTS = [
    "results/eda/describe.csv",
    "results/eda/quality_report.json",
    "results/eda/iqr_outliers.csv",
    "results/eda/class_balance.png",
    "results/eda/boxplots.png",
    "results/eda/histograms.png",
    "results/eda/correlation_heatmap.png",
]

rule all:
    input:
        EDA_OUTPUTS

rule eda:
    input:
        raw="data/telescope_data.csv",
        clean="data/telescope_clean.csv",
        script="src/eda.py"
    output:
        EDA_OUTPUTS
    shell:
        "python src/eda.py"
        