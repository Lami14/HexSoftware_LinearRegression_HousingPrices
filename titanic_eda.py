# %% [markdown]
# # Project 1 — EDA on the Titanic Dataset
# **Tools:** Python · Pandas · Matplotlib · Seaborn  
# **Dataset:** Titanic (via Seaborn built-in)

# %% [markdown]
# ## 1. Imports & Setup

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from eda_utils import (
    set_style, dataset_overview, drop_high_missing, impute_missing,
    summary_stats, plot_distributions, plot_correlation_heatmap,
    plot_categorical_counts, plot_boxplots, plot_pairplot,
)

set_style()

# %% [markdown]
# ## 2. Load Dataset

# %%
df = sns.load_dataset('titanic')
print("Shape:", df.shape)
df.head()

# %% [markdown]
# ## 3. Dataset Overview

# %%
dataset_overview(df)

# %% [markdown]
# ## 4. Data Cleaning

# %%
# Drop redundant / leaky columns
drop_cols = ['alive', 'who', 'adult_male', 'embark_town', 'class', 'deck']
df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

# Drop columns with >50% missing
df = drop_high_missing(df, threshold=0.5)

# Impute remaining missing values
df = impute_missing(df)

# Drop duplicates
df.drop_duplicates(inplace=True)

print(f"\nClean shape: {df.shape}")
print(df.isna().sum())

# %% [markdown]
# ## 5. Feature Engineering

# %%
df['family_size'] = df['sibsp'] + df['parch']
df['is_alone'] = (df['family_size'] == 0).astype(int)

# Bin age into groups
df['age_group'] = pd.cut(df['age'],
                          bins=[0, 12, 18, 35, 60, 100],
                          labels=['Child', 'Teen', 'Young Adult', 'Adult', 'Senior'])

print(df[['age', 'age_group', 'family_size', 'is_alone']].head(10))

# %% [markdown]
# ## 6. Statistical Summary

# %%
summary_stats(df)

# %% [markdown]
# ## 7. Survival Rate Overview

# %%
survived_rate = df['survived'].mean()
print(f"Overall survival rate: {survived_rate:.1%}")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Count
sns.countplot(data=df, x='survived', ax=axes[0], palette=['#e74c3c', '#2ecc71'])
axes[0].set_title("Survival Count", fontsize=13)
axes[0].set_xticklabels(['Did Not Survive', 'Survived'])
for p in axes[0].patches:
    axes[0].annotate(f"{int(p.get_height())}",
                     (p.get_x() + p.get_width() / 2, p.get_height()),
                     ha='center', va='bottom')

# Pie
labels = ['Did Not Survive', 'Survived']
sizes = df['survived'].value_counts().sort_index()
axes[1].pie(sizes, labels=labels, autopct='%1.1f%%',
            colors=['#e74c3c', '#2ecc71'], startangle=90,
            wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[1].set_title("Survival Rate", fontsize=13)

plt.suptitle("Titanic — Survival Overview", fontsize=14)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 8. Feature Distributions

# %%
plot_distributions(df, title_prefix="Titanic · ")

# %% [markdown]
# ## 9. Survival by Key Categorical Features

# %%
cat_features = ['sex', 'pclass', 'embarked', 'age_group']

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, feat in zip(axes.flatten(), cat_features):
    survival_rate = df.groupby(feat)['survived'].mean().sort_values()
    survival_rate.plot(kind='bar', ax=ax,
                       color=[f"#{int(v*200+55):02x}cc{int((1-v)*200+55):02x}" for v in survival_rate],
                       edgecolor='white')
    ax.set_title(f"Survival Rate by {feat.replace('_',' ').title()}", fontsize=12)
    ax.set_ylabel("Survival Rate")
    ax.set_xlabel("")
    ax.set_ylim(0, 1)
    ax.axhline(survived_rate, linestyle='--', color='gray', linewidth=1, label='Overall avg')
    ax.legend()
    ax.tick_params(axis='x', rotation=30)

plt.suptitle("Survival Rate by Categorical Features", fontsize=14)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 10. Age & Fare Distributions by Survival

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, col, label in zip(axes, ['age', 'fare'], ['Age', 'Fare (£)']):
    for survived, color, lbl in [(0, '#e74c3c', 'Did Not Survive'),
                                  (1, '#2ecc71', 'Survived')]:
        subset = df[df['survived'] == survived][col].dropna()
        subset.plot.hist(ax=ax, bins=30, alpha=0.6, color=color, label=lbl, edgecolor='white')
    ax.set_title(f"{label} Distribution by Survival", fontsize=12)
    ax.set_xlabel(label)
    ax.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 11. Correlation Heatmap

# %%
plot_correlation_heatmap(df, title="Titanic — Numeric Feature Correlations")

# %% [markdown]
# ## 12. Family Size vs Survival

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.countplot(data=df, x='family_size', hue='survived',
              palette=['#e74c3c', '#2ecc71'], ax=axes[0])
axes[0].set_title("Family Size vs Survival Count", fontsize=12)
axes[0].legend(labels=['Did Not Survive', 'Survived'])

survival_by_family = df.groupby('family_size')['survived'].mean()
survival_by_family.plot(kind='bar', ax=axes[1], color='steelblue', edgecolor='white')
axes[1].set_title("Survival Rate by Family Size", fontsize=12)
axes[1].set_ylabel("Survival Rate")
axes[1].axhline(survived_rate, linestyle='--', color='gray')

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 13. Pairplot

# %%
numeric_cols = ['age', 'fare', 'family_size', 'survived']
sns.pairplot(df[numeric_cols].dropna(), hue='survived',
             palette={0: '#e74c3c', 1: '#2ecc71'},
             diag_kind='kde', plot_kws={'alpha': 0.5})
plt.suptitle("Titanic Pairplot", y=1.01, fontsize=14)
plt.show()

# %% [markdown]
# ## 14. Summary & Insights
#
# | Insight | Detail |
# |---------|--------|
# | Survival rate | ~38% of passengers survived |
# | Gender | Females had ~74% survival vs ~19% for males ("women and children first") |
# | Class | 1st class survived at ~63% vs ~24% in 3rd class |
# | Age | Children (<12) had higher survival rates |
# | Family size | Solo travelers and large families (>4) had lower survival rates |
# | Fare | Higher fares (1st class) correlated with survival |
# | Embarkation | Cherbourg passengers had the highest survival rate |
#
# **Next step:** Logistic Regression or Random Forest classifier could predict survival
# with ~80%+ accuracy using `sex`, `pclass`, `age`, and `fare` as key features.
