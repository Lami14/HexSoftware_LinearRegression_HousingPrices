"""
eda_utils.py
Shared helper functions for EDA projects.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ── Style ──────────────────────────────────────────────────────────────────────
def set_style():
    """Apply a consistent plot style across all notebooks."""
    sns.set_theme(style="whitegrid", palette="muted", font_scale=1.2)
    plt.rcParams.update({"figure.dpi": 120, "figure.figsize": (10, 6)})


# ── Overview ───────────────────────────────────────────────────────────────────
def dataset_overview(df: pd.DataFrame) -> None:
    """Print shape, dtypes, missing values, and duplicates."""
    print("=" * 50)
    print(f"Shape       : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"Duplicates  : {df.duplicated().sum()}")
    print("\n── Dtypes & Missing Values ──")
    info = pd.DataFrame({
        "dtype": df.dtypes,
        "missing": df.isna().sum(),
        "missing_%": (df.isna().mean() * 100).round(2),
    })
    print(info.to_string())
    print("=" * 50)


# ── Cleaning ───────────────────────────────────────────────────────────────────
def drop_high_missing(df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Drop columns where missing values exceed *threshold* (0–1)."""
    before = df.shape[1]
    df = df.loc[:, df.isna().mean() < threshold]
    dropped = before - df.shape[1]
    if dropped:
        print(f"Dropped {dropped} column(s) with >{threshold*100:.0f}% missing values.")
    return df


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values:
    - Numeric  → median
    - Categorical → mode
    """
    for col in df.columns:
        if df[col].isna().sum() == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col].fillna(df[col].median(), inplace=True)
        else:
            df[col].fillna(df[col].mode()[0], inplace=True)
    return df


# ── Statistical Summary ────────────────────────────────────────────────────────
def summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive stats for numeric columns including skew & kurtosis."""
    num = df.select_dtypes(include="number")
    stats = num.describe().T
    stats["skew"] = num.skew().round(3)
    stats["kurtosis"] = num.kurtosis().round(3)
    return stats.round(3)


# ── Plots ──────────────────────────────────────────────────────────────────────
def plot_distributions(df: pd.DataFrame, title_prefix: str = "") -> None:
    """Plot histograms + KDE for every numeric column."""
    num_cols = df.select_dtypes(include="number").columns.tolist()
    n = len(num_cols)
    cols = 3
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = axes.flatten()

    for i, col in enumerate(num_cols):
        df[col].dropna().plot.hist(ax=axes[i], bins=30, edgecolor="white",
                                    color=sns.color_palette("muted")[i % 10], alpha=0.85)
        df[col].dropna().plot.kde(ax=axes[i].twinx(), color="black", linewidth=1.5)
        axes[i].set_title(f"{title_prefix}{col}", fontsize=11)
        axes[i].set_xlabel("")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Feature Distributions", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.show()


def plot_correlation_heatmap(df: pd.DataFrame, title: str = "Correlation Matrix") -> None:
    """Plot an annotated heatmap of numeric feature correlations."""
    corr = df.select_dtypes(include="number").corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    plt.figure(figsize=(max(8, len(corr)), max(6, len(corr) - 1)))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", center=0,
        linewidths=0.5, square=True, cbar_kws={"shrink": 0.8},
    )
    plt.title(title, fontsize=14, pad=12)
    plt.tight_layout()
    plt.show()


def plot_categorical_counts(df: pd.DataFrame, columns: list, hue: str = None) -> None:
    """Bar charts for categorical columns, optionally split by *hue*."""
    n = len(columns)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, columns):
        sns.countplot(data=df, x=col, hue=hue, ax=ax, palette="muted")
        ax.set_title(f"Count: {col}", fontsize=12)
        ax.set_xlabel("")
        for p in ax.patches:
            ax.annotate(f"{int(p.get_height())}",
                        (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.show()


def plot_boxplots(df: pd.DataFrame, x: str, y_cols: list) -> None:
    """Boxplots comparing numeric features across a categorical variable."""
    n = len(y_cols)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, y_cols):
        sns.boxplot(data=df, x=x, y=col, ax=ax, palette="muted")
        ax.set_title(f"{col} by {x}", fontsize=12)

    plt.tight_layout()
    plt.show()


def plot_pairplot(df: pd.DataFrame, hue: str = None) -> None:
    """Seaborn pairplot for numeric features."""
    num_cols = df.select_dtypes(include="number").columns.tolist()
    subset = df[num_cols + ([hue] if hue else [])].dropna()
    sns.pairplot(subset, hue=hue, diag_kind="kde",
                 plot_kws={"alpha": 0.6}, palette="muted")
    plt.suptitle("Pairplot", y=1.01, fontsize=14)
    plt.show()
