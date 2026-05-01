"""
ML Coursework - Fixed Implementation
Student ID: W2151920
Loan Approval Status Classification & Maximum Loan Amount Regression

This script addresses all issues found in the original notebook:
1. Data quality (outliers, negative interest rates, extreme values)
2. Proper missing value handling (no deprecated inplace on column slices)
3. Separate scalers for classification and regression (no data leakage)
4. Regression uses only approved loans (as per CW requirements)
5. No duplicate/redundant code
6. Client 60256 prediction with proper feature construction
7. Local file path instead of Colab-specific path
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for script execution
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Load dataset (CW requirement: at the top in a simple way)
df = pd.read_csv("loan_approval_data (1).csv")

# ============================================================================
# SECTION 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
print("\n" + "=" * 80)
print("=" * 80)

print(df.dtypes)

print(df.describe())

print(df.isnull().sum())

print(f"loan_approval_status:\n{df['loan_approval_status'].value_counts()}")
print(f"\nApproval rate: {df['loan_approval_status'].mean()*100:.2f}%")

# Distribution plots
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Classification target
df_clean_temp = df.dropna(subset=['loan_approval_status'])
y_clf_temp = df_clean_temp['loan_approval_status'].round().astype(int)
sns.countplot(x=y_clf_temp, hue=y_clf_temp, palette='viridis', legend=False, ax=axes[0])
axes[0].set_title('Distribution of Loan Approval Status')
axes[0].set_xlabel('Loan Approval Status (0 = Rejected, 1 = Approved)')
axes[0].set_ylabel('Count')

# Regression target
sns.histplot(df['max_allowed_loan'], bins=50, kde=True, color='skyblue', ax=axes[1])
axes[1].set_title('Distribution of Max Allowed Loan')
axes[1].set_xlabel('Max Allowed Loan Amount')
axes[1].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig('target_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nTarget distribution plot saved as 'target_distributions.png'")

# ============================================================================
# SECTION 3: DATA CLEANING & PREPARATION
# ============================================================================
print("\n" + "=" * 80)
print("=" * 80)

# --- Issue 1: Drop 'id' column (not a predictive feature) ---
df = df.drop('id', axis=1)
print("Dropped 'id' column (not a predictive feature)")

# --- Issue 2: Handle missing values ---
print(f"Before: {df.isnull().sum().sum()} total missing values")

# Numerical: fill with median (more robust to outliers than mean)
numerical_cols_with_missing = df.select_dtypes(include=['number']).columns[df.select_dtypes(include=['number']).isnull().any()]
for col in numerical_cols_with_missing:
    median_val = df[col].median()
    df[col] = df[col].fillna(median_val)
    print(f"  Filled '{col}' missing values with median: {median_val:.2f}")

# Categorical: fill with mode
categorical_cols_with_missing = df.select_dtypes(include=['object']).columns[df.select_dtypes(include=['object']).isnull().any()]
for col in categorical_cols_with_missing:
    mode_val = df[col].mode()[0]
    df[col] = df[col].fillna(mode_val)
    print(f"  Filled '{col}' missing values with mode: {mode_val}")

print(f"After: {df.isnull().sum().sum()} total missing values")

# --- Issue 3: Handle data quality issues / outliers ---

# 3a: Negative loan interest rates (impossible)
neg_interest = (df['loan_interest_rate'] < 0).sum()
print(f"Negative interest rates found: {neg_interest}")
if neg_interest > 0:
    median_rate = df.loc[df['loan_interest_rate'] >= 0, 'loan_interest_rate'].median()
    df.loc[df['loan_interest_rate'] < 0, 'loan_interest_rate'] = median_rate
    print(f"  -> Replaced with median of valid values: {median_rate:.2f}")

# 3b: Extreme age values (age > 100 is unrealistic)
extreme_age = (df['age'] > 100).sum()
print(f"Extreme age values (>100): {extreme_age}")
if extreme_age > 0:
    age_cap = 100
    df.loc[df['age'] > age_cap, 'age'] = age_cap
    print(f"  -> Capped at {age_cap}")

# 3c: Extreme employment length (>50 is unrealistic for most)
extreme_emp = (df['emplyment_length'] > 50).sum()
print(f"Extreme employment length (>50): {extreme_emp}")
if extreme_emp > 0:
    emp_cap = 50
    df.loc[df['emplyment_length'] > emp_cap, 'emplyment_length'] = emp_cap
    print(f"  -> Capped at {emp_cap}")

print(f"\nCleaned data shape: {df.shape}")
print(f"Cleaned describe:\n{df.describe()}")

# --- Issue 4: Encode categorical features ---

# Binary encode payment_default_on_file
df['payment_default_on_file'] = df['payment_default_on_file'].map({'Y': 1, 'N': 0})
print("Encoded 'payment_default_on_file': Y->1, N->0")

# One-hot encode home_ownership and loan_intent
df = pd.get_dummies(df, columns=['home_ownership', 'loan_intent'], drop_first=True)
# Convert boolean columns to int for sklearn compatibility
bool_cols = df.select_dtypes(include=['bool']).columns
df[bool_cols] = df[bool_cols].astype(int)
print(f"One-hot encoded 'home_ownership' and 'loan_intent'")
print(f"Final columns ({len(df.columns)}): {list(df.columns)}")

# ============================================================================
# SECTION 4: CLASSIFICATION — LOAN APPROVAL STATUS
# ============================================================================
print("\n" + "=" * 80)
print("=" * 80)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                             roc_curve, auc, roc_auc_score, precision_score,
                             recall_score, f1_score)
from sklearn.model_selection import GridSearchCV

def evaluate_classifier(name, y_true, y_pred, model, X_test):
    """Evaluate a classification model and return metrics."""
    y_probs = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc_val = auc(fpr, tpr)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred):.4f}")
    print(f"F1-Score:  {f1_score(y_true, y_pred):.4f}")
    print(f"ROC AUC:   {roc_auc_val:.4f}")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Rejected (0)', 'Approved (1)']))

    return {
        'Model': name,
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1-Score': f1_score(y_true, y_pred),
        'ROC AUC': roc_auc_val,
        'fpr': fpr, 'tpr': tpr, 'cm': cm
    }

# Define features and target
y_classification = df['loan_approval_status'].round().astype(int)
X_clf = df.drop(columns=['loan_approval_status', 'max_allowed_loan'])

print(f"Feature set shape: {X_clf.shape}")
print(f"Feature names: {list(X_clf.columns)}")
print(f"Target distribution:\n{y_classification.value_counts()}")

# Train-test split with stratification
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X_clf, y_classification, test_size=0.2, random_state=42, stratify=y_classification
)
print(f"\nTrain: {X_train_clf.shape}, Test: {X_test_clf.shape}")
print(f"Train target ratio: {y_train_clf.value_counts(normalize=True).to_dict()}")
print(f"Test target ratio:  {y_test_clf.value_counts(normalize=True).to_dict()}")

# Scale numerical features (SEPARATE scaler for classification)
original_numerical_cols = ['age', 'income', 'emplyment_length', 'loan_amount',
                           'loan_interest_rate', 'loan_income_ratio', 'credit_history_length']
numerical_features_to_scale = [c for c in original_numerical_cols if c in X_clf.columns]

scaler_clf = StandardScaler()
X_train_clf_scaled = X_train_clf.copy()
X_test_clf_scaled = X_test_clf.copy()
X_train_clf_scaled[numerical_features_to_scale] = scaler_clf.fit_transform(X_train_clf[numerical_features_to_scale])
X_test_clf_scaled[numerical_features_to_scale] = scaler_clf.transform(X_test_clf[numerical_features_to_scale])
print("Feature scaling applied (classification).")

# --- 4.1 Train Base Models ---

# Logistic Regression
lr_model = LogisticRegression(random_state=42, solver='liblinear', max_iter=1000)
lr_model.fit(X_train_clf_scaled, y_train_clf)
y_pred_lr = lr_model.predict(X_test_clf_scaled)
results_lr = evaluate_classifier("Logistic Regression", y_test_clf, y_pred_lr, lr_model, X_test_clf_scaled)
print("Logistic Regression trained.")

# Naive Bayes
nb_model = GaussianNB()
nb_model.fit(X_train_clf_scaled, y_train_clf)
y_pred_nb = nb_model.predict(X_test_clf_scaled)
results_nb = evaluate_classifier("Naive Bayes", y_test_clf, y_pred_nb, nb_model, X_test_clf_scaled)
print("Naive Bayes trained.")

# KNN
knn_model = KNeighborsClassifier()
knn_model.fit(X_train_clf_scaled, y_train_clf)
y_pred_knn = knn_model.predict(X_test_clf_scaled)
results_knn = evaluate_classifier("KNN (default k=5)", y_test_clf, y_pred_knn, knn_model, X_test_clf_scaled)
print("KNN trained.")

# --- 4.2 Evaluate Base Models ---




# Plot confusion matrices and ROC curves for all 3 base models
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for idx, (result, name_short) in enumerate([(results_lr, 'LR'), (results_nb, 'NB'), (results_knn, 'KNN')]):
    sns.heatmap(result['cm'], annot=True, fmt='d', cmap='Blues', ax=axes[0, idx])
    axes[0, idx].set_title(f'Confusion Matrix - {name_short}')
    axes[0, idx].set_xlabel('Predicted')
    axes[0, idx].set_ylabel('Actual')

    axes[1, idx].plot(result['fpr'], result['tpr'], color='darkorange',
                       label=f'ROC (AUC = {result["ROC AUC"]:.2f})')
    axes[1, idx].plot([0, 1], [0, 1], 'k--')
    axes[1, idx].set_title(f'ROC Curve - {name_short}')
    axes[1, idx].set_xlabel('False Positive Rate')
    axes[1, idx].set_ylabel('True Positive Rate')
    axes[1, idx].legend(loc='lower right')

plt.tight_layout()
plt.savefig('base_models_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nBase model evaluation plots saved as 'base_models_evaluation.png'")

# --- 4.3 Hyperparameter Tuning with GridSearchCV ---
print("\n" + "=" * 80)
print("=" * 80)

# Find best model from base results
base_results = [results_lr, results_nb, results_knn]
base_models = {'Logistic Regression': lr_model, 'Naive Bayes': nb_model, 'KNN (default k=5)': knn_model}

# Tune all three models
param_grid_lr = {
    'C': [0.001, 0.01, 0.1, 1, 10, 100],
    'solver': ['liblinear', 'lbfgs']
}
grid_lr = GridSearchCV(LogisticRegression(random_state=42, max_iter=1000),
                       param_grid_lr, cv=5, scoring='recall', n_jobs=-1)
grid_lr.fit(X_train_clf_scaled, y_train_clf)
print(f"Best LR params: {grid_lr.best_params_}")
print(f"Best LR CV recall: {grid_lr.best_score_:.4f}")

optimal_lr = grid_lr.best_estimator_
y_pred_opt_lr = optimal_lr.predict(X_test_clf_scaled)

param_grid_nb = {'var_smoothing': [1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5]}
grid_nb = GridSearchCV(GaussianNB(), param_grid_nb, cv=5, scoring='recall', n_jobs=-1)
grid_nb.fit(X_train_clf_scaled, y_train_clf)
print(f"Best NB params: {grid_nb.best_params_}")
print(f"Best NB CV recall: {grid_nb.best_score_:.4f}")

optimal_nb = grid_nb.best_estimator_
y_pred_opt_nb = optimal_nb.predict(X_test_clf_scaled)

param_grid_knn = {'n_neighbors': range(1, 31), 'weights': ['uniform', 'distance']}
grid_knn = GridSearchCV(KNeighborsClassifier(), param_grid_knn, cv=5, scoring='recall', n_jobs=-1)
grid_knn.fit(X_train_clf_scaled, y_train_clf)
print(f"Best KNN params: {grid_knn.best_params_}")
print(f"Best KNN CV recall: {grid_knn.best_score_:.4f}")

optimal_knn = grid_knn.best_estimator_
y_pred_opt_knn = optimal_knn.predict(X_test_clf_scaled)

# --- Evaluate tuned models ---
opt_results_lr = evaluate_classifier("Optimal LR", y_test_clf, y_pred_opt_lr, optimal_lr, X_test_clf_scaled)
opt_results_nb = evaluate_classifier("Optimal NB", y_test_clf, y_pred_opt_nb, optimal_nb, X_test_clf_scaled)
opt_results_knn = evaluate_classifier("Optimal KNN", y_test_clf, y_pred_opt_knn, optimal_knn, X_test_clf_scaled)

# Confusion matrices before & after tuning
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Confusion Matrices: Before (top) vs After (bottom) Tuning', fontsize=14)
for idx, (before, after, name) in enumerate([
    (results_lr, opt_results_lr, 'LR'),
    (results_nb, opt_results_nb, 'NB'),
    (results_knn, opt_results_knn, 'KNN')
]):
    sns.heatmap(before['cm'], annot=True, fmt='d', cmap='Blues', ax=axes[0, idx])
    axes[0, idx].set_title(f'Before - {name}')
    axes[0, idx].set_xlabel('Predicted'); axes[0, idx].set_ylabel('Actual')

    sns.heatmap(after['cm'], annot=True, fmt='d', cmap='Greens', ax=axes[1, idx])
    axes[1, idx].set_title(f'After - {name}')
    axes[1, idx].set_xlabel('Predicted'); axes[1, idx].set_ylabel('Actual')

plt.tight_layout()
plt.savefig('tuning_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nTuning comparison plots saved as 'tuning_comparison.png'")

# Summary comparison table
all_results = []
for r in [results_lr, results_nb, results_knn, opt_results_lr, opt_results_nb, opt_results_knn]:
    all_results.append({k: v for k, v in r.items() if k not in ('fpr', 'tpr', 'cm')})
comparison_df = pd.DataFrame(all_results)
print(comparison_df.to_string(index=False))

# Select best model based on Recall (per CW success criteria: predict as many "Reject" as possible)
best_row = comparison_df.loc[comparison_df['Recall'].idxmax()]
print(f"\nBest model (by Recall): {best_row['Model']} with Recall={best_row['Recall']:.4f}")

# ============================================================================
# SECTION 6: ENSEMBLE VOTING CLASSIFIER
# ============================================================================
print("\n" + "=" * 80)
print("=" * 80)

from sklearn.ensemble import VotingClassifier

# Combine best two base learners: LR + KNN (as per notebook choice)
estimators = [
    ('lr', optimal_lr),
    ('knn', optimal_knn)
]
voting_clf = VotingClassifier(estimators=estimators, voting='soft')
voting_clf.fit(X_train_clf_scaled, y_train_clf)
y_pred_ensemble = voting_clf.predict(X_test_clf_scaled)
y_probs_ensemble = voting_clf.predict_proba(X_test_clf_scaled)[:, 1]
print("Ensemble (LR + KNN with soft voting) trained.")

# Evaluate ensemble
ensemble_results = evaluate_classifier("Ensemble (LR+KNN)", y_test_clf, y_pred_ensemble,
                                        voting_clf, X_test_clf_scaled)

# Also evaluate the two base learners used in ensemble
ensemble_comp = []
for r in [opt_results_lr, opt_results_knn, ensemble_results]:
    ensemble_comp.append({k: v for k, v in r.items() if k not in ('fpr', 'tpr', 'cm')})
ensemble_comp_df = pd.DataFrame(ensemble_comp)
print(ensemble_comp_df.to_string(index=False))

# Plot ensemble results
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for idx, (result, name) in enumerate([
    (opt_results_lr, 'Optimal LR'),
    (opt_results_knn, 'Optimal KNN'),
    (ensemble_results, 'Ensemble')
]):
    sns.heatmap(result['cm'], annot=True, fmt='d', cmap='Blues', ax=axes[idx])
    axes[idx].set_title(f'CM - {name}')
    axes[idx].set_xlabel('Predicted'); axes[idx].set_ylabel('Actual')
plt.tight_layout()
plt.savefig('ensemble_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()

# ROC curves for ensemble and base learners
fig, ax = plt.subplots(figsize=(8, 6))
for result in [opt_results_lr, opt_results_knn, ensemble_results]:
    ax.plot(result['fpr'], result['tpr'], label=f"{result['Model']} (AUC={result['ROC AUC']:.2f})")
ax.plot([0, 1], [0, 1], 'k--')
ax.set_title('ROC Curves - Ensemble vs Base Learners')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.legend(loc='lower right')
plt.savefig('ensemble_roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("Ensemble evaluation plots saved.")

# ============================================================================
# SECTION 7: REGRESSION — MAXIMUM LOAN AMOUNT (Approved Loans Only)
# ============================================================================
print("\n" + "=" * 80)
print("=" * 80)

from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# NOTE: Per the data dictionary, loan_approval_status uses encoding:
# 0 = Approved (Credit Application Acceptance: Yes=0)
# 1 = Rejected (Credit Application Acceptance: No=1)
# max_allowed_loan has meaningful values for status=0 (approved) clients.
# NOTE: No Neural Networks or Deep Learning methods are used here, 
# as per coursework constraints. Decision Tree regressors only.

# Prepare regression features (already encoded in df)
# Regression uses ONLY approved loans (loan_approval_status == 0)
df_approved = df[df['loan_approval_status'] == 0].copy()

# Prepare regression features
X_reg = df_approved.drop(columns=['loan_approval_status', 'max_allowed_loan'])
y_reg = df_approved['max_allowed_loan']
print(f"Regression dataset: {len(df_approved)} rows")

print(f"Regression feature set shape: {X_reg.shape}")
print(f"Regression feature names: {list(X_reg.columns)}")
print(f"\nTarget (max_allowed_loan) stats:")
print(y_reg.describe())

# Train-test split for regression
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)
print(f"\nRegression Train: {X_train_reg.shape}, Test: {X_test_reg.shape}")

# Scale numerical features (SEPARATE scaler for regression)
scaler_reg = StandardScaler()
X_train_reg_scaled = X_train_reg.copy()
X_test_reg_scaled = X_test_reg.copy()
X_train_reg_scaled[numerical_features_to_scale] = scaler_reg.fit_transform(X_train_reg[numerical_features_to_scale])
X_test_reg_scaled[numerical_features_to_scale] = scaler_reg.transform(X_test_reg[numerical_features_to_scale])
print("Feature scaling applied (regression).")

# --- DT-1: Fully Grown (Unpruned) Decision Tree ---
dt1 = DecisionTreeRegressor(random_state=42)
dt1.fit(X_train_reg_scaled, y_train_reg)
y_pred_dt1 = dt1.predict(X_test_reg_scaled)
print(f"DT-1 trained. Tree depth: {dt1.get_depth()}, Leaves: {dt1.get_n_leaves()}")

mae_dt1 = mean_absolute_error(y_test_reg, y_pred_dt1)
mse_dt1 = mean_squared_error(y_test_reg, y_pred_dt1)
r2_dt1 = r2_score(y_test_reg, y_pred_dt1)

print(f"MAE:  {mae_dt1:.2f}")
print(f"MSE:  {mse_dt1:.2f}")
print(f"R²:   {r2_dt1:.4f}")

# --- DT-2: Pruned Decision Tree (max_depth=4) ---
dt2 = DecisionTreeRegressor(max_depth=4, random_state=42)
dt2.fit(X_train_reg_scaled, y_train_reg)
y_pred_dt2 = dt2.predict(X_test_reg_scaled)
print(f"DT-2 trained. Tree depth: {dt2.get_depth()}, Leaves: {dt2.get_n_leaves()}")

mae_dt2 = mean_absolute_error(y_test_reg, y_pred_dt2)
mse_dt2 = mean_squared_error(y_test_reg, y_pred_dt2)
r2_dt2 = r2_score(y_test_reg, y_pred_dt2)

print(f"MAE:  {mae_dt2:.2f}")
print(f"MSE:  {mse_dt2:.2f}")
print(f"R²:   {r2_dt2:.4f}")

# --- Regression Comparison Table ---
reg_comparison = pd.DataFrame([
    {'Model': 'DT-1 (Unpruned)', 'MAE': mae_dt1, 'MSE': mse_dt1, 'R²': r2_dt1},
    {'Model': 'DT-2 (Pruned, depth=4)', 'MAE': mae_dt2, 'MSE': mse_dt2, 'R²': r2_dt2}
])
print(reg_comparison.to_string(index=False))

# --- Tree Visualizations ---
# DT-1 (show top 3 levels for readability)
fig, ax = plt.subplots(figsize=(24, 14))
plot_tree(dt1, max_depth=3, feature_names=list(X_reg.columns), filled=True, rounded=True, fontsize=8, ax=ax)
ax.set_title("DT-1: Unpruned Tree (Top 3 Levels Shown)")
plt.savefig('dt1_visualization.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nDT-1 visualization saved as 'dt1_visualization.png'")

# DT-2 (full tree, only 4 levels)
fig, ax = plt.subplots(figsize=(20, 12))
plot_tree(dt2, feature_names=list(X_reg.columns), filled=True, rounded=True, fontsize=8, ax=ax)
ax.set_title("DT-2: Pruned Tree (max_depth=4)")
plt.savefig('dt2_visualization.png', dpi=150, bbox_inches='tight')
plt.close()
print("DT-2 visualization saved as 'dt2_visualization.png'")

# ============================================================================
# SECTION 8: CLIENT 60256 PREDICTION
# ============================================================================
print("\n" + "=" * 80)
print("=" * 80)

# Client 60256 attributes from CW DOCX table:
# Age: 56, Income: 57000, Home Ownership: Rent, Employment Length: 15,
# Loan Intent: Medical, Loan Amount: 25700, Interest Rate: 23%,
# LTI: 0.10, Payment Default: No (0), Credit History: 35, Approved: 1

# Construct feature vector matching the training feature columns
client_data = {}
for col in X_reg.columns:
    client_data[col] = 0  # Initialize all to 0

# Set numerical values
client_data['age'] = 56.0
client_data['income'] = 57000
client_data['emplyment_length'] = 15
client_data['loan_amount'] = 25700
client_data['loan_interest_rate'] = 23.0
client_data['loan_income_ratio'] = 0.10
client_data['payment_default_on_file'] = 0  # No
client_data['credit_history_length'] = 35

# Set one-hot encoded values
# Home Ownership = RENT -> home_ownership_RENT = 1
if 'home_ownership_RENT' in client_data:
    client_data['home_ownership_RENT'] = 1

# Loan Intent = MEDICAL -> loan_intent_MEDICAL = 1
if 'loan_intent_MEDICAL' in client_data:
    client_data['loan_intent_MEDICAL'] = 1

client_df = pd.DataFrame([client_data])

# Apply same scaling as regression training data
client_df_scaled = client_df.copy()
client_df_scaled[numerical_features_to_scale] = scaler_reg.transform(client_df[numerical_features_to_scale])

print("Client 60256 raw features:")
print(client_df.to_string(index=False))

# Predict with DT-2 (pruned - selected as best model for generalization)
prediction_dt2 = dt2.predict(client_df_scaled)
prediction_dt1 = dt1.predict(client_df_scaled)

print(f"DT-1 (Unpruned) predicted max loan amount: £{prediction_dt1[0]:,.2f}")
print(f"DT-2 (Pruned)   predicted max loan amount: £{prediction_dt2[0]:,.2f}")
print(f"\nSelected Model: DT-2 (Pruned, max_depth=4)")
print(f"Predicted Maximum Loan Amount for Client 60256: £{prediction_dt2[0]:,.2f}")

# Trace the decision path for DT-2
node_indicator = dt2.decision_path(client_df_scaled)
feature = dt2.tree_.feature
threshold = dt2.tree_.threshold
node_ids = node_indicator.indices[node_indicator.indptr[0]:node_indicator.indptr[1]]

feature_names = list(X_reg.columns)
for node_id in node_ids:
    if feature[node_id] != -2:  # -2 means leaf node
        feat_name = feature_names[feature[node_id]]
        thresh = threshold[node_id]
        feat_val = client_df_scaled.iloc[0, feature[node_id]]
        direction = "<=" if feat_val <= thresh else ">"
        print(f"  Node {node_id}: {feat_name} = {feat_val:.4f} {direction} {thresh:.4f}")
    else:
        print(f"  Node {node_id}: LEAF -> Predicted value: £{dt2.tree_.value[node_id][0][0]:,.2f}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("=" * 80)

final_clf = pd.DataFrame([
    {k: v for k, v in r.items() if k not in ('fpr', 'tpr', 'cm')}
    for r in [opt_results_lr, opt_results_nb, opt_results_knn, ensemble_results]
])
print(final_clf.to_string(index=False))

# Re-print regression comparison with requested metrics only
print(reg_comparison.to_string(index=False))


print("\n[OK] All tasks completed successfully!")
print("[OK] Plots saved: target_distributions.png, base_models_evaluation.png,")
print("     tuning_comparison.png, ensemble_evaluation.png, ensemble_roc_curves.png,")
print("     dt1_visualization.png, dt2_visualization.png")
