# Project 1 — Exploratory Data Analysis (EDA) on Public Datasets

> **Hex Softwares Data Science Internship · Task 1**

Hands-on EDA covering data preprocessing, statistical analysis, and visualisation on two classic public datasets: **Iris** and **Titanic**.

---

## 📁 Repository Structure

```
eda-public-datasets/
├── notebooks/
│   ├── iris_eda.py        # Iris EDA (run as Jupyter notebook)
│   └── titanic_eda.py     # Titanic EDA (run as Jupyter notebook)
├── src/
│   └── eda_utils.py       # Shared helper functions
├── requirements.txt
└── README.md
```

---

## 📊 Datasets

| Dataset | Source | Records | Features | Target |
|---------|--------|---------|----------|--------|
| Iris | `sklearn.datasets.load_iris` | 150 | 4 numeric | Species (3 classes) |
| Titanic | `seaborn.load_dataset('titanic')` | 891 | 15 mixed | Survived (binary) |

No manual downloads required — both datasets load automatically.

---

## 🔍 What's Covered

### Iris EDA
- Dataset overview (shape, dtypes, missing values)
- Statistical summary (mean, std, skew, kurtosis)
- Feature distributions (histograms + KDE)
- Correlation heatmap
- Class distribution
- Feature distributions by species
- Boxplots per species
- Pairplot with species hue

### Titanic EDA
- Data cleaning (drop redundant columns, impute missing values)
- Feature engineering (family_size, is_alone, age_group)
- Survival rate overview (count + pie chart)
- Survival by sex, class, embarkation, age group
- Age & fare distributions by survival
- Correlation heatmap
- Family size vs survival analysis
- Pairplot

---

## 🛠 Tools & Libraries

- **Python 3.10+**
- `pandas` — data manipulation
- `numpy` — numerical operations
- `matplotlib` — plotting
- `seaborn` — statistical visualisation
- `scikit-learn` — Iris dataset loader
- `jupyter` — interactive notebooks

---

## 🚀 Getting Started

```bash
# 1. Clone the repo
git clone https://github.com/Lami14/eda-public-datasets.git
cd eda-public-datasets

# 2. Install dependencies
pip install -r requirements.txt

# 3. Convert .py notebooks to Jupyter format (optional)
pip install jupytext
jupytext --to notebook notebooks/iris_eda.py
jupytext --to notebook notebooks/titanic_eda.py

# 4. Launch Jupyter
jupyter notebook
```

Or run directly as Python scripts:
```bash
python notebooks/iris_eda.py
python notebooks/titanic_eda.py
```

---

## 💡 Key Findings

### Iris
- `petal_length` and `petal_width` are the strongest discriminators (r ≈ 0.96)
- *Setosa* is linearly separable from the other two species
- *Versicolor* and *Virginica* show slight overlap on sepal features

### Titanic
- Overall survival rate: ~38%
- Females survived at ~74% vs ~19% for males
- 1st class passengers survived at ~63% vs ~24% in 3rd class
- Children had higher survival rates than adults
- Solo travelers and large families (>4 members) had lower survival rates

---

## 👤 Author

**Lamla Mhlana**  
[github.com/Lami14](https://github.com/Lami14) · [linkedin.com/in/lamla-mhlana-461397332](https://linkedin.com/in/lamla-mhlana-461397332)
