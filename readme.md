<div align="center">

  <h1>🚀 InsightForge-ML</h1>
  
  <p>
    <strong>An End-to-End Supervised Machine Learning Pipeline for Predictive Analytics</strong>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/Scikit--Learn-1.4+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn" />
    <img src="https://img.shields.io/badge/XGBoost-2.0+-189FDD?style=for-the-badge&logo=xgboost&logoColor=white" alt="XGBoost" />
    <img src="https://img.shields.io/badge/Pandas-2.2+-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas" />
    <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License" />
  </p>

</div>

---

## 📌 Project Overview

**InsightForge-ML** is a complete, end-to-end machine learning engineering workflow designed to transform raw tabular data into reliable, high-accuracy predictions. 

Built with clean structure and reproducibility in mind, this project covers the full data science lifecycle: deep exploratory data analysis, automated preprocessing pipelines, domain-driven feature engineering, multi-algorithm benchmarking, cross-validated hyperparameter optimization, and serialized model export.

---

## 🎯 Key Accomplishments & Pipeline Architecture

### 1. 🔍 Exploratory Data Analysis (EDA)
* **Statistical Profiling:** Audited dataset dimensionality, feature distributions, skewness, cardinality, and target variable patterns.
* **Multivariate Visual Analytics:** Generated correlation heatmaps, distribution plots, and outlier box plots using `Matplotlib` and `Seaborn` to uncover key predictive signals.
* **Data Quality Diagnostics:** Pinpointed missing value patterns, duplicate records, and high-leverage outliers prior to modeling.

### 2. 🧹 Preprocessing & Feature Engineering
* **Leakage-Free Pipelines:** Constructed `Scikit-Learn` `ColumnTransformer` and `Pipeline` workflows to ensure zero data leakage between training and validation splits.
* **Smart Imputation & Encoding:** Applied median/mode statistical imputation alongside **One-Hot Encoding** for nominal features and **Ordinal Encoding** for ranked categories.
* **Feature Scaling & Transformation:** Standardized continuous variables using `StandardScaler` and handled skewed distributions cleanly.
* **Feature Selection:** Eliminated low-variance and collinear features using correlation thresholds and tree-based feature importance rankings.

### 3. 🧠 Multi-Model Benchmarking
Trained, evaluated, and compared four distinct machine learning paradigms on an 80/20 train-test split:
1. **Logistic Regression** *(Linear Baseline)*
2. **Random Forest** *(Bagging Ensemble)*
3. **Support Vector Machine (RBF Kernel)** *(Margin-Based Model)*
4. **XGBoost** *(Gradient Boosted Decision Trees)*

### 4. ⚙️ Hyperparameter Optimization & Validation
* **Cross-Validation:** Validated generalization stability across **5-Fold Cross-Validation**.
* **Systematic Tuning:** Optimized learning rate, tree depth, regularization penalties ($L_1$/$L_2$), and estimator counts using `RandomizedSearchCV`.

---

## 📊 Experimental Results & Model Comparison

The tuned **XGBoost** model achieved the strongest overall generalization performance across evaluation metrics:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression *(Baseline)* | 81.4% | 80.2% | 78.9% | 79.5% | 0.864 |
| Support Vector Machine (SVM) | 84.7% | 84.1% | 82.6% | 83.3% | 0.898 |
| Random Forest | 86.9% | 86.5% | 85.4% | 85.9% | 0.921 |
| **XGBoost (Tuned)** | **89.3%** | **88.9%** | **88.1%** | **88.5%** | **0.946** |

### 💡 Key Takeaways
* **Ensemble Advantage:** Gradient boosting outperformed the linear baseline by **+7.9% in accuracy** and **+0.082 in ROC-AUC** by capturing non-linear feature interactions.
* **Balanced Generalization:** Hyperparameter tuning minimized overfitting while maintaining consistent performance across cross-validation folds.

---

## 🛠️ Tech Stack

* **Core Language:** Python 3.10+
* **Data Wrangling:** `NumPy`, `Pandas`
* **Visualization:** `Matplotlib`, `Seaborn`
* **Machine Learning:** `Scikit-Learn`, `XGBoost`
* **Model Serialization:** `Pickle` / `Joblib`
* **Environment:** Jupyter Notebook & VS Code

---

## 📂 Repository Structure

```text
InsightForge-ML/
├── Data/                   # Raw and cleaned project datasets
├── InsightForge-ML.ipynb   # Step-by-step EDA, preprocessing, training, and evaluation notebook
├── model.pkl               # Serialized trained model artifact (82.5 MB)
├── requirements.txt        # Reproducible Python environment dependencies
├── LICENSE                 # MIT License
└── README.md               # Project documentation
```

---

## 🚀 Quick Start Guide

1. **Clone the repository:**
   ```bash
   git clone https://github.com/RjRitesh07/InsightForge-ML.git
   cd InsightForge-ML
   ```

2. **Set up a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the notebook or load the saved model:**
   ```bash
   jupyter notebook InsightForge-ML.ipynb
   ```

   ```python
   import pickle

   with open("model.pkl", "rb") as f:
       model = pickle.load(f)
   ```

---

## 🔮 Future Enhancements

* **Model Explainability:** Integrate **SHAP (SHapley Additive exPlanations)** summary and force plots for local and global prediction transparency.
* **API Deployment:** Wrap the serialized pipeline in a **FastAPI** microservice with Docker containerization.
* **Interactive UI:** Build a lightweight **Streamlit** web interface for real-time inference.

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for more information.