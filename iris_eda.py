# %% [markdown]
# # Project 1 — EDA on the Iris Dataset
# **Tools:** Python · Pandas · Matplotlib · Seaborn  
# **Dataset:** Iris (built-in via Seaborn / sklearn)

# %% [markdown]
# ## 1. Imports & Setup

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from eda_utils import (
    set_style, dataset_overview, impute_missing,
    summary_stats, plot_distributions, plot_correlation_heatmap,
    plot_categorical_counts, plot_boxplots, plot_pairplot,
)

set_style()

# %% [markdown]
# ## 2. Load Dataset

# %%
iris_raw = load_iris(as_frame=True)
df = iris_raw.frame.copy()
df['species'] = df['target'].map(dict(enumerate(iris_raw.target_names)))
df.drop(columns='target', inplace=True)

print("First 5 rows:")
df.head()

# %% [markdown]
# ## 3. Dataset Overview

# %%
dataset_overview(df)

# %% [markdown]
# ## 4. Handle Missing Values & Duplicates

# %%
# No missing values in Iris, but we apply our standard pipeline
df = impute_missing(df)
df.drop_duplicates(inplace=True)
print(f"Clean dataset shape: {df.shape}")

# %% [markdown]
# ## 5. Statistical Summary

# %%
summary_stats(df)

# %% [markdown]
# ### Key Observations
# - `petal_length` and `petal_width` show high positive skew in the raw dataset
#   because *setosa* has significantly smaller petals.
# - `sepal_width` has slight negative skew.

# %% [markdown]
# ## 6. Feature Distributions

# %%
plot_distributions(df, title_prefix="Iris · ")

# %% [markdown]
# ## 7. Correlation Heatmap

# %%
plot_correlation_heatmap(df, title="Iris — Numeric Feature Correlations")

# %% [markdown]
# ### Findings
# - `petal_length` & `petal_width` are strongly correlated (r ≈ 0.96).
# - `sepal_length` correlates moderately with both petal features.
# - `sepal_width` is weakly (negatively) correlated with others.

# %% [markdown]
# ## 8. Class Distribution

# %%
plot_categorical_counts(df, columns=['species'])

# %% [markdown]
# The dataset is **perfectly balanced** — 50 samples per species.

# %% [markdown]
# ## 9. Feature Distributions by Species

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
features = ['sepal_length_(cm)', 'sepal_width_(cm)', 'petal_length_(cm)', 'petal_width_(cm)']

# rename columns for easier access
df.columns = [c.replace(' (cm)', '_(cm)') for c in df.columns]

for ax, feat in zip(axes.flatten(), df.select_dtypes('number').columns):
    sns.histplot(data=df, x=feat, hue='species', kde=True,
                 ax=ax, palette='muted', alpha=0.6, bins=20)
    ax.set_title(feat, fontsize=12)

plt.suptitle("Feature Distributions by Species", fontsize=14, y=1.01)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 10. Boxplots by Species

# %%
plot_boxplots(df, x='species',
              y_cols=[c for c in df.select_dtypes('number').columns])

# %% [markdown]
# - **Setosa** is clearly separable on petal features.
# - **Versicolor** and **Virginica** overlap slightly on sepal features.

# %% [markdown]
# ## 11. Pairplot

# %%
plot_pairplot(df, hue='species')

# %% [markdown]
# ## 12. Summary & Insights
#
# | Insight | Detail |
# |---------|--------|
# | Separability | Iris setosa is linearly separable using petal features alone |
# | Best features | `petal_length` and `petal_width` have highest discriminative power |
# | Overlap | Versicolor/Virginica overlap on sepal width — harder to classify |
# | Balance | Dataset is perfectly balanced (50 samples/class) |
# | No nulls | No imputation required |
#
# **Next step:** Classification using KNN or SVM would likely achieve >95% accuracy
# on petal features.
