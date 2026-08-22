# 🏥 AI Impact on Health Prediction Model

A machine learning classification project that predicts a person's **health risk category** — **Low, Medium, or High** — using an AI and health impact dataset. The project demonstrates a complete machine learning workflow including data ingestion, preprocessing, outlier treatment, feature transformation, class balancing, dimensionality reduction, model training, evaluation, and model serialization.

## 🎯 Project Objective

The objective of this project is to build a classification model capable of identifying health risk categories from health and AI-impact related features.

**Target Variable:** `Risk_Category`

**Classes:** `Low`, `Medium`, `High`

The final **Random Forest Classifier** achieved **97% accuracy** on a 1,500-sample test set.

## 📊 Model Performance

```text
              precision    recall  f1-score   support

High              0.89      0.95      0.92       120
Low               0.99      0.98      0.99       724
Medium            0.97      0.97      0.97       656

accuracy                              0.97      1500
macro avg         0.95      0.97      0.96      1500
weighted avg      0.97      0.97      0.97      1500
```

| Metric               |    Score |
| -------------------- | -------: |
| Accuracy             |  **97%** |
| Macro F1-Score       | **0.96** |
| Weighted F1-Score    | **0.97** |
| High Risk F1-Score   | **0.92** |
| Medium Risk F1-Score | **0.97** |
| Low Risk F1-Score    | **0.99** |

The model demonstrates strong classification performance across all three risk categories.

## 🔄 Machine Learning Workflow

```text
Raw Dataset
    ↓
Data Ingestion
    ↓
Duplicate Handling
    ↓
Outlier Treatment — Winsorization
    ↓
Train/Test Split — 70:30
    ↓
Missing Value Imputation
    ↓
Feature Scaling & Encoding
    ↓
SMOTE Class Balancing
    ↓
PCA — 95% Variance Retention
    ↓
Random Forest Classifier
    ↓
Model Evaluation
    ↓
Model Serialization
```

## 🧹 Data Preprocessing

The preprocessing pipeline includes:

* Duplicate handling
* Numerical outlier treatment using **Winsorization**
* Separation of numerical and categorical features
* **70:30** train-test split
* Median imputation for numerical features
* Most-frequent imputation for categorical features
* **Min-Max Scaling** for numerical variables
* **One-Hot Encoding** for categorical variables
* **SMOTE** for class balancing
* **PCA** with 95% variance retention

## 🤖 Model

The project uses a **Random Forest Classifier** from Scikit-learn.

The model training process:

* Fits the classifier on the preprocessed and balanced training data
* Predicts `Low`, `Medium`, and `High` risk categories
* Generates a classification report
* Calculates feature importances
* Saves the trained model as `models/model.pkl`

## 📈 Why SMOTE and PCA?

### SMOTE

**SMOTE (Synthetic Minority Over-sampling Technique)** is applied to the training data to address class imbalance and help the classifier learn minority classes more effectively.

### PCA

**Principal Component Analysis (PCA)** is applied after preprocessing with `n_components=0.95`. This retains approximately 95% of the variance while reducing the dimensionality of the transformed feature space.

## 📁 Project Structure

```text
Ai_Impact_on_Health_Model/
│
├── data/
│   └── AI_Impact_on_Health_Dataset_5000_Enhanced.csv
│
├── models/
│   └── model.pkl
│
├── research/
│   └── # Research / experimentation files
│
├── src/
│   └── ai_impact_on_health_prediction_model/
│       ├── __init__.py
│       ├── data_ingestion.py
│       ├── data_preprocessing.py
│       └── model_building.py
│
├── main.py
├── pyproject.toml
├── uv.lock
├── .python-version
└── LICENSE.txt
```

## 🛠️ Tech Stack

* **Python 3.13+**
* **Pandas** — data manipulation
* **NumPy** — numerical operations
* **Scikit-learn** — preprocessing, PCA, Random Forest, and evaluation
* **Imbalanced-learn** — SMOTE for class balancing
* **SciPy** — Winsorization for outlier treatment
* **Matplotlib** — visualization
* **Seaborn** — statistical visualization
* **uv** — Python environment and dependency management

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/deveshdubey18/Ai_Impact_on_Health_Model.git
cd Ai_Impact_on_Health_Model
```

### 2. Install Dependencies

This project is configured for **Python 3.13+** and uses `uv` for dependency management.

```bash
uv sync
```

### 3. Run the Project

```bash
uv run python main.py
```

The pipeline loads the dataset, preprocesses the data, balances the training set, applies PCA, trains the Random Forest classifier, prints the evaluation metrics, and saves the trained model.

## 📌 Dataset

The repository includes the following dataset:

```text
data/AI_Impact_on_Health_Dataset_5000_Enhanced.csv
```

The filename indicates a **5,000-record enhanced dataset**. The model uses `Risk_Category` as the target variable.

## 💾 Saved Model

After training, the model is saved as:

```text
models/model.pkl
```

The serialized model can be loaded later for predictions without retraining.

## ⚠️ Important Note

The current `data_ingestion.py` implementation contains a machine-specific Windows file path. To run this project on another computer, update it to a relative or project-based dataset path.

The reported evaluation metrics are based on the provided test output and should be interpreted in the context of this dataset and train-test split.

## 👨‍💻 Author

**Devesh Dubey**

GitHub: [@deveshdubey18](https://github.com/deveshdubey18)

## 📄 License

This project is licensed under the terms provided in [LICENSE.txt](LICENSE.txt).
