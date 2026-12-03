# 📊 Telecom Customer Churn Prediction

An end-to-end Machine Learning and Exploratory Data Analysis (EDA) project aimed at predicting customer churn in the telecom industry using classification algorithms.

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Models Implemented](#-models-implemented)
- [Evaluation Metrics & Visualizations](#-evaluation-metrics--visualizations)
- [Prerequisites & Installation](#-prerequisites--installation)
- [Usage](#-usage)

---

## 🎯 Overview
Customer churn (attrition) is a critical metric for subscription-based businesses, especially in the telecommunications sector. This project analyzes customer behavior, demographics, and service usage from the `telecom_customer_churn.csv` dataset to build and compare multiple predictive models that identify customers at high risk of churning.

---

## 📁 Dataset
- **Source File:** `telecom_customer_churn.csv`
- **Target Variable:** `Customer Status`
  - Mapped to binary classes for modeling:
    - `1` (**Churn**): Customers with status `'Churned'`
    - `0` (**Not Churn**): Customers with status `'Stayed'` or `'Joined'`

---

## ⚙️ Project Workflow

1. **Data Exploration & Summary:**
   - Statistical summary generation (`dtype`, `count`, `unique`, `mean`, `std`, quantiles) and missing value percentage analysis.
   - Distribution analysis of the target variable using interactive Plotly pie charts.
   - Multivariate relationship visualization using Seaborn pairplots for numerical features.

2. **Data Preprocessing & Dimensionality Reduction:**
   - **Train-Test Split:** 80% training and 20% testing (`random_state=5`).
   - **Encoding & Imputation:** Categorical variables encoded via `OneHotEncoder(handle_unknown='ignore')` inside a `ColumnTransformer`, followed by mean imputation (`SimpleImputer`) for missing values.
   - **PCA Visualization:** Principal Component Analysis (`n_components=2`) applied to project high-dimensional features into a 2D interactive scatter plot (`PC1` vs. `PC2`).

3. **Model Training & Feature Importance:**
   - Custom evaluation pipeline (`telecom_churn_prediction`) outputting classification reports, key metrics, top model coefficients/feature importances, and threshold vs. TPR/FPR curves.

4. **Model Comparison & Diagnostics:**
   - Side-by-side comparison of all models across 6 metrics.
   - Visual diagnostics including Confusion Matrices, ROC Curves, and Precision-Recall Curves.

---

## 🤖 Models Implemented
The following 5 classification models are trained and evaluated:
1. **Logistic Regression** (Baseline linear model with L2 regularization)
2. **Decision Tree Classifier** (`max_depth=3`, `min_samples_leaf=10`, visualized via Graphviz)
3. **Random Forest Classifier** (`n_estimators=100`, `max_depth=9`)
4. **Support Vector Classifier - Linear Kernel** (`SVC(kernel='linear')`)
5. **Support Vector Classifier - RBF Kernel** (`SVC(kernel='rbf', C=10.0, gamma=0.1)`)

---

## 📈 Evaluation Metrics & Visualizations
Models are benchmarked using:
- **Accuracy**
- **Precision & Recall**
- **F1-Score**
- **ROC-AUC Score**
- **Cohen's Kappa Score**

Generated visual diagnostics include:
- Interactive Donut & PCA Scatter Plots (`Plotly`)
- Feature Coefficients & Importance Bar Charts (`Seaborn`)
- Decision Tree Structure Diagram (`Graphviz`)
- Multi-model Confusion Matrices, ROC Curves, and Precision-Recall Curves (`Matplotlib` / `Seaborn`)

---

## 🛠 Prerequisites & Installation

Ensure you have Python 3.8+ installed along with the required libraries:

```bash
pip install pandas numpy matplotlib seaborn plotly scikit-learn graphviz ipython
```

> **Note:** For rendering the Decision Tree visualization (`graphviz`), ensure the Graphviz system binaries are also installed on your OS and added to your system PATH.

---

## 🚀 Usage

1. Place `telecom_customer_churn.csv` in the root directory alongside the Jupyter Notebook (`.ipynb`).
2. Launch Jupyter Notebook or JupyterLab:
   ```bash
   jupyter notebook
   ```
3. Open the notebook and run all cells sequentially from top to bottom to reproduce the EDA, preprocessing, model training, and evaluation plots.
