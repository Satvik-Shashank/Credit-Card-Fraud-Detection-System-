<div align="center">

# 💳 Credit Card Fraud Detection System

### Machine Learning Pipeline for Real-Time Fraud Identification

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.7-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-Enabled-006400?style=for-the-badge)](https://xgboost.readthedocs.io)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-blueviolet?style=for-the-badge)](https://shap.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

<br/>

> A complete end-to-end machine learning project built to detect fraudulent credit card transactions using classical ML algorithms, SMOTE oversampling, and SHAP explainability. Built as a 2nd-year BTech student project.

<br/>

</div>

---

## 📌 Table of Contents

- [About the Project](#about-the-project)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Results](#results)
- [Visualizations](#visualizations)
- [Installation & Setup](#installation--setup)
- [How to Run](#how-to-run)
- [Notebooks](#notebooks)
- [Tech Stack](#tech-stack)
- [Key Concepts Covered](#key-concepts-covered)
- [License](#license)

---

## About the Project

Credit card fraud is a massive real-world problem. Every year, billions of dollars are lost to fraudulent transactions. The challenge from a machine learning perspective is that fraud cases are **extremely rare** — only about 0.17% of transactions in this dataset are fraud. This makes it a classic **imbalanced classification problem**.

This project walks through the complete ML pipeline:

1. **Exploratory Data Analysis** — understanding the data before touching it
2. **Preprocessing** — scaling, splitting, and balancing with SMOTE
3. **Model Training** — Logistic Regression, Random Forest, XGBoost
4. **Evaluation** — using the right metrics (not accuracy!)
5. **Explainability** — SHAP values to understand *why* the model flags fraud

The goal is both to build a working fraud detector and to deeply understand each step well enough to explain it in an interview.

---

## Dataset

**Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

| Property | Value |
|---|---|
| Total transactions | 284,807 |
| Fraud transactions | 492 (0.17%) |
| Legitimate transactions | 284,315 (99.83%) |
| Features | 30 (V1–V28 are PCA-transformed + Amount + Time) |
| Missing values | None |
| Target column | `Class` (0 = Legit, 1 = Fraud) |

> ⚠️ The dataset is not included in this repo due to size. Download `creditcard.csv` from Kaggle and place it in the `data/` folder.

---

## Project Structure

```
credit_fraud_detection/
│
├── data/
│   └── creditcard.csv          ← download from Kaggle
│
├── notebooks/
│   ├── 01_eda.ipynb            ← exploratory data analysis
│   ├── 02_preprocessing.ipynb  ← scaling, SMOTE, train/test split
│   └── 03_logistic_regression.ipynb ← model training + metric deep-dive
│
├── src/
│   ├── preprocess.py           ← data loading, cleaning, SMOTE
│   ├── train.py                ← model training (LR, RF, XGBoost)
│   ├── evaluate.py             ← metrics + plots
│   └── explain.py              ← SHAP explainability
│
├── outputs/
│   ├── models/                 ← saved .pkl model files
│   └── plots/                  ← all generated charts
│
├── docs/
│   └── screenshots/            ← images used in this README
│
├── main.py                     ← run the full pipeline from here
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Results

### Model Comparison

| Model | ROC-AUC | Avg Precision | Fraud Recall | Fraud Precision |
|---|---|---|---|---|
| **Random Forest** 🏆 | **0.9785** | **0.8072** | 0.76 | **0.91** |
| XGBoost | 0.9713 | 0.8086 | 0.79 | 0.75 |
| Logistic Regression | 0.9619 | 0.6768 | **0.87** | 0.05 |

> **Why ROC-AUC and Average Precision matter more than accuracy:**
> A model predicting "legit" for everything would achieve 99.83% accuracy — but catch zero fraud. These metrics measure real discriminative performance.

---

## Visualizations

### Class Imbalance
<img src="docs/screenshots/eda_class_imbalance.png" width="700"/>

> Only 492 out of 284,807 transactions are fraud (0.17%). This is why class-balancing with SMOTE is essential.

---

### Transaction Amount: Fraud vs Legit
<img src="docs/screenshots/eda_amount_distribution.png" width="700"/>

> Fraud transactions tend to be smaller amounts — fraudsters stay under the radar with low-value transactions.

---

### Top Feature Distributions
<img src="docs/screenshots/eda_top_features_boxplot.png" width="750"/>

> Features V14 and V17 show the clearest separation between fraud and legit transactions — these are the model's strongest signals.

---

### Handling Class Imbalance with SMOTE
<img src="docs/screenshots/preprocessing_smote_comparison.png" width="700"/>

> SMOTE (Synthetic Minority Oversampling Technique) creates synthetic fraud samples to balance the training set — from 378 fraud cases to 226,602.

---

### Model Comparison Chart
<img src="docs/screenshots/model_comparison.png" width="750"/>

> Random Forest leads on ROC-AUC and Precision. XGBoost leads on Average Precision. Logistic Regression has high recall but many false alarms.

---

### ROC Curve — Random Forest
<img src="docs/screenshots/random_forest_roc_curve.png" width="600"/>

---

### Confusion Matrix — Logistic Regression
<img src="docs/screenshots/lr_confusion_matrix_explained.png" width="420"/>

> For fraud detection, **False Negatives (bottom-left) are the worst outcome** — that's real fraud the model missed.

---

### SHAP Feature Importance — Random Forest
<img src="docs/screenshots/random_forest_shap_summary.png" width="700"/>

> SHAP (SHapley Additive exPlanations) shows *why* the model makes each prediction. Red = pushes toward fraud, Blue = pushes toward legit. V14 is the most impactful feature.

---

## Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/Satvik-Shashank/Credit-Card-Fraud-Detection-System-.git
cd Credit-Card-Fraud-Detection-System-
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it inside the `data/` folder:

```
data/
└── creditcard.csv
```

---

## How to Run

### Run the full pipeline

```bash
python main.py
```

This will:
- Load and preprocess the dataset
- Apply SMOTE to handle class imbalance
- Train 3 models (Logistic Regression, Random Forest, XGBoost)
- Evaluate each model and save plots to `outputs/plots/`
- Generate SHAP explanation plots for Random Forest

### Expected output

```
loading dataset...
shape: (284807, 31)
fraud cases: 492 out of 284807
removed 1081 duplicate rows
scaled Amount and Time columns
train size: 226980, test size: 56746
applying SMOTE to balance training data...
after SMOTE - fraud: 226602, legit: 226602
training logistic regression... saved
training random forest... saved
training xgboost... saved

--- logistic_regression ---
              precision    recall  f1-score
fraud (1)         0.05      0.87      0.10
ROC-AUC: 0.9619

--- random_forest ---
              precision    recall  f1-score
fraud (1)         0.91      0.76      0.83
ROC-AUC: 0.9785

========== RESULTS SUMMARY ==========
logistic_regression    ROC-AUC: 0.9619  Avg-Precision: 0.6768
random_forest          ROC-AUC: 0.9785  Avg-Precision: 0.8072
xgboost                ROC-AUC: 0.9713  Avg-Precision: 0.8086
```

---

## Notebooks

Open the notebooks for a step-by-step walkthrough of the project:

```bash
# activate venv first, then:
jupyter notebook
```

| Notebook | What it covers |
|---|---|
| `01_eda.ipynb` | Class imbalance, amount/time distributions, correlation heatmap, feature boxplots |
| `02_preprocessing.ipynb` | Why we scale, stratified splits, proving why imbalance is a problem, SMOTE before/after |
| `03_logistic_regression.ipynb` | Training LR, understanding class_weight, confusion matrix walkthrough, precision vs recall, interview Q&A |

Each notebook includes:
- Student-written explanations
- Visual outputs
- Interview talking points at the end of each section

---

## Tech Stack

| Library | Used For |
|---|---|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | Models, preprocessing, metrics |
| `imbalanced-learn` | SMOTE oversampling |
| `xgboost` | Gradient boosted trees |
| `shap` | Model explainability |
| `matplotlib` | Plotting |
| `seaborn` | Statistical visualizations |
| `joblib` | Saving/loading models |
| `jupyter` | Interactive notebooks |

---

## Key Concepts Covered

**Class Imbalance**
When one class dominates the dataset (99.83% legit), models tend to ignore the minority class. Techniques used: SMOTE + `class_weight='balanced'`.

**Why Accuracy is Misleading**
A model predicting "legit" for everything scores 99.83% accuracy but recall = 0% on fraud. Precision, Recall, F1, and ROC-AUC are the correct metrics.

**SMOTE**
Creates synthetic samples of the minority class (fraud) by interpolating between existing examples — not just copying them. Applied only on training data, never on test data.

**ROC-AUC vs Average Precision**
ROC-AUC measures separation ability across all thresholds. Average Precision (area under the PR curve) is more informative for severely imbalanced datasets.

**SHAP Values**
Model-agnostic explanation technique. Shows which features contributed how much to each individual prediction — useful for understanding black-box models like Random Forest.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

Made with 🤍 by **Satvik Shashank** — BTech Student

⭐ Star this repo if you found it helpful!

</div>
