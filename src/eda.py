"""EDA on the cleaned MAGIC data: summary, class balance, distributions, correlation."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from dataset import FEATURES, ROOT, TARGET, load_clean, quality_report

OUT = ROOT / "results" / "eda"


def iqr_outliers(df, features=FEATURES, k=1.5):
    """Outlier count and percent per feature using the IQR rule."""
    rows = []
    for f in features:
        q1, q3 = df[f].quantile([0.25, 0.75])
        iqr = q3 - q1
        mask = (df[f] < q1 - k * iqr) | (df[f] > q3 + k * iqr)
        rows.append({"feature": f, "n_outliers": int(mask.sum()),
                     "percent": round(100 * mask.mean(), 2)})
    return pd.DataFrame(rows)


def plot_class_balance(df):
    counts = df[TARGET].value_counts().sort_index()
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.bar(["hadron (0)", "gamma (1)"], values, color=["tab:red", "tab:blue"])
    for i, v in enumerate(values):
        ax.text(i, v, f"{v} ({100 * v / len(df):.1f}%)", ha="center", va="bottom")
    ax.set_ylabel("Sample count")
    ax.set_title("Class balance")
    fig.tight_layout()
    fig.savefig(OUT / "class_balance.png", dpi=200)
    plt.close(fig)


def plot_histograms(df):
    fig, axes = plt.subplots(2, 5, figsize=(18, 7))
    for ax, f in zip(axes.ravel(), FEATURES):
        for label, name in [(1, "gamma"), (0, "hadron")]:
            ax.hist(df.loc[df[TARGET] == label, f], bins=40, alpha=0.5,
                    density=True, label=name)
        ax.set_title(f)
    axes[0, 0].legend()
    fig.suptitle("Feature distributions by class")
    fig.tight_layout()
    fig.savefig(OUT / "histograms.png", dpi=200)
    plt.close(fig)


def plot_boxplots(df):
    fig, axes = plt.subplots(2, 5, figsize=(18, 7))
    for ax, f in zip(axes.ravel(), FEATURES):
        ax.boxplot([df.loc[df[TARGET] == 0, f], df.loc[df[TARGET] == 1, f]])
        ax.set_xticklabels(["hadron", "gamma"])
        ax.set_title(f)
    fig.suptitle("Boxplots by class")
    fig.tight_layout()
    fig.savefig(OUT / "boxplots.png", dpi=200)
    plt.close(fig)


def plot_correlation(df):
    corr = df[FEATURES + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax)
    ax.set_title("Correlation matrix")
    fig.tight_layout()
    fig.savefig(OUT / "correlation_heatmap.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_clean()
    (OUT / "quality_report.json").write_text(json.dumps(quality_report(df), indent=2))
    df[FEATURES].describe().T.to_csv(OUT / "describe.csv")
    iqr_outliers(df).to_csv(OUT / "iqr_outliers.csv", index=False)
    plot_class_balance(df)
    plot_histograms(df)
    plot_boxplots(df)
    plot_correlation(df)
    print("EDA done ->", OUT)


if __name__ == "__main__":
    main()