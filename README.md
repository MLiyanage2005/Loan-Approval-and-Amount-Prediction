# Loan Approval and Amount Prediction

This project implements a machine learning pipeline to classify loan approval status and predict the maximum allowed loan amount for approved clients. It is designed as part of a machine learning coursework, focusing on data quality, model evaluation, and compliance with specific predictive requirements.

## 📌 Project Overview

The system addresses two main tasks:
1.  **Classification:** Predicting whether a loan application should be **Approved** or **Rejected** based on applicant data.
2.  **Regression:** Estimating the **Maximum Allowed Loan Amount** specifically for clients whose applications are approved.

Key highlights include handling data quality issues (outliers, negative interest rates), avoiding data leakage via separate scaling, and providing a traceable decision path for specific client predictions.

## 🛠️ Tools & Libraries

- **Language:** Python 3.x
- **Data Analysis:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn`
    - Classification: Logistic Regression, Naive Bayes, KNN, Voting Ensemble
    - Regression: Decision Tree Regressor (Pruned and Unpruned)
    - Utilities: GridSearchCV, StandardScaler

## 📁 File Structure

```text
├── ML_CW_W2151920_fixed.py      # Main Python script containing the full pipeline
├── ML_CW_W2151920_fixed.ipynb   # Jupyter Notebook version of the analysis
├── loan_approval_data (1).csv   # Input dataset (Raw)
├── Revised_Analysis_Report.md   # Comprehensive report of findings and methodology
├── outputs/                     # Generated visualizations (PNG files)
│   ├── target_distributions.png
│   ├── base_models_evaluation.png
│   ├── tuning_comparison.png
│   ├── ensemble_evaluation.png
│   ├── ensemble_roc_curves.png
│   ├── dt1_visualization.png
│   └── dt2_visualization.png
└── scripts/                     # Helper scripts for maintenance
    ├── convert.py
    └── fix_script.py
```

## 🚀 How to Run

### 1. Prerequisites
Ensure you have Python installed. Install the required dependencies using pip:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### 2. Running the Main Script
Simply run the fixed Python script. It will process the data, train models, and generate all evaluation plots in the same directory.

```bash
python ML_CW_W2151920_fixed.py
```

### 3. Using the Jupyter Notebook
If you prefer an interactive environment, open the `.ipynb` file in VS Code or Jupyter Lab:

```bash
jupyter notebook ML_CW_W2151920_fixed.ipynb
```

## 📊 Key Results

- **Classification:** An ensemble model (Soft Voting) combining tuned Logistic Regression and KNN achieved the highest Recall, which is critical for identifying potential rejections accurately.
- **Regression:** A pruned Decision Tree (max_depth=4) was selected over the unpruned version to ensure the model generalizes well to new data and avoids overfitting.
- **Client 60256:** The model provides a specific loan amount prediction with a documented decision path, showing exactly how the applicant's attributes led to the final figure.

## 📝 Compliance Notes
- No Neural Networks or Deep Learning models are used (as per coursework constraints).
- Regression is performed strictly on approved loan records.
- Feature scaling is applied separately for classification and regression to prevent data leakage.
