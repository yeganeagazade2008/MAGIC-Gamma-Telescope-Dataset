from pathlib import Path
import json
import pandas as pd

EDA_DIR = Path("results/eda")


def test_eda_outputs_exist_and_non_empty():
    expected_files = [
        "boxplots.png",
        "class_balance.png",
        "correlation_heatmap.png",
        "describe.csv",
        "histograms.png",
        "iqr_outliers.csv",
        "quality_report.json",
    ]
    for name in expected_files:
        p = EDA_DIR / name
        assert p.exists(), f"Missing {p}"
        assert p.stat().st_size > 0, f"Empty {p}"

    desc = pd.read_csv(EDA_DIR / "describe.csv")
    assert not desc.empty

    report = json.loads((EDA_DIR / "quality_report.json").read_text(encoding="utf-8"))
    assert isinstance(report, dict)
