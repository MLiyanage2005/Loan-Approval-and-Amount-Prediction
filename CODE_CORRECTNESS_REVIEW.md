# CODE LOGIC & CORRECTNESS REVIEW
**Student ID:** W2151920  
**Notebook:** ML_CW_W2151920_fixed.ipynb  
**Review Date:** 8 April 2026

---

## OVERALL ASSESSMENT

**Status:** ⚠️ **MOSTLY CORRECT WITH CRITICAL ISSUES**

Your data science approach and ML logic are generally sound, but there are **several critical correctness issues** that could affect your report results.

---

## SECTION 1: DATA LOADING & EDA

### ✅ Correct Aspects:
- Simple DataFrame loading
- Basic statistics and missing value checks
- Target variable distribution plots

### ⚠️ Issues:
- **No data dictionary verification** - You don't confirm what each column represents
- **No encoding verification** - You don't check if `loan_approval_status` is already binary or needs encoding

**Risk Level:** MEDIUM

---

## SECTION 2: DATA CLEANING & PREPARATION

### ✅ Correct Aspects:
```python
# Median for numerical missing values - robust approach ✓
df[col] = df[col].fillna(median_val)

# Mode for categorical missing values - correct ✓
df[col] = df[col].fillna(mode_val)
```

### ✅ Outlier Handling:
```python
# Negative interest rates - reasonable fix ✓
if (df['loan_interest_rate'] < 0).sum() > 0:
    df.loc[df['loan_interest_rate'] < 0, 'loan_interest_rate'] = median_rate

# Age > 100 - reasonable cap ✓
# Employment > 50 - reasonable cap ✓
```

### ✅ Feature Encoding:
```python
# Binary encoding for yes/no ✓
df['payment_default_on_file'] = df['payment_default_on_file'].map({'Y': 1, 'N': 0})

# One-hot encoding with drop_first ✓
df = pd.get_dummies(df, columns=['home_ownership', 'loan_intent'], drop_first=True)
```

### ⚠️ Potential Issues:
- **Missing value imputation strategy not justified** - No explanation why median/mode
- **Outlier thresholds arbitrary** - Age 100, employment 50 seem arbitrary
- **No outlier detection method** - Consider IQR or z-score instead

**Risk Level:** LOW-MEDIUM

---

## SECTION 3: CLASSIFICATION PREPROCESSING

### ✅ Correct Aspects:
```python
# Proper standardization ✓
scaler_clf = StandardScaler()
X_train_clf_scaled[cols] = scaler_clf.fit_transform(X_train_clf[cols])
X_test_clf_scaled[cols] = scaler_clf.transform(X_test_clf[cols])
# ✓ Fit on train, transform on test - prevents data leakage
```

### ✅ Train-Test Split:
```python
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X_clf, y_classification, 
    test_size=0.2,
    random_state=42,
    stratify=y_classification  # ✓ Stratification maintains class balance
)
```

### ⚠️ CRITICAL ISSUE - Encoding Verification Missing:
```python
y_classification = df['loan_approval_status'].round().astype(int)
# ❌ PROBLEM: No verification of encoding!
# Questions:
# - Is loan_approval_status already 0/1?
# - If so, what do 0 and 1 represent?
# - Is 0 = Approved or 1 = Approved?
```

**This is CRITICAL for interpreting your results in the coursework report!**

**Action Required:** ADD verification:
```python
print(f"loan_approval_status unique values: {df['loan_approval_status'].unique()}")
print(f"Value counts:\n{df['loan_approval_status'].value_counts()}")
```

**Risk Level:** 🔴 CRITICAL

---

## SECTION 4: CLASSIFICATION MODELS

### ✅ Logistic Regression:
```python
lr_model = LogisticRegression(random_state=42, solver='liblinear', max_iter=1000)
lr_model.fit(X_train_clf_scaled, y_train_clf)
y_pred_lr = lr_model.predict(X_test_clf_scaled)
# ✓ All correct
```

### ✅ Naive Bayes:
```python
nb_model = GaussianNB()
nb_model.fit(X_train_clf_scaled, y_train_clf)
# ✓ Correct - GaussianNB assumes normal distribution
```

### ✅ K-Nearest Neighbours:
```python
knn_model = KNeighborsClassifier()  # defaults to k=5
knn_model.fit(X_train_clf_scaled, y_train_clf)
# ✓ Correct - uses default k=5 initially
```

### ⚠️ Evaluation Metrics:
```python
# Metrics computed:
accuracy_score, precision_score, recall_score, f1_score, roc_auc_score ✓

# Issues:
# - No consideration of class imbalance in metric selection
# - Should mention why each metric is/isn't suitable for the success criteria
```

**Risk Level:** MEDIUM

---

## SECTION 5: HYPERPARAMETER TUNING

### ✅ GridSearchCV Implementation:
```python
grid_lr = GridSearchCV(
    LogisticRegression(random_state=42, max_iter=1000),
    param_grid_lr,
    cv=5,
    scoring='recall',  # ✓ Uses recall - aligns with success criteria
    n_jobs=-1
)
grid_lr.fit(X_train_clf_scaled, y_train_clf)
# ✓ All correct
```

### ✅ Parameter Grids:
```python
# LR parameters ✓
param_grid_lr = {'C': [0.001, 0.01, 0.1, 1, 10, 100], 'solver': ['liblinear', 'lbfgs']}

# NB parameters ✓
param_grid_nb = {'var_smoothing': [1e-11, 1e-10, ..., 1e-5]}

# KNN parameters ✓
param_grid_knn = {'n_neighbors': range(1, 31), 'weights': ['uniform', 'distance']}
```

### ⚠️ Tuning Strategy Issues:
- **Tuning metric ONLY = recall** - This could lead to overfitting to recall at expense of precision
- **No consideration of precision-recall tradeoff** - For loan approval, you may want balanced approach
- **No cross-validation analysis** - Just shows best_score_, not variance

**Risk Level:** MEDIUM

---

## SECTION 6: ENSEMBLE CLASSIFIER

### ✅ VotingClassifier:
```python
estimators = [('lr', optimal_lr), ('knn', optimal_knn)]
voting_clf = VotingClassifier(estimators=estimators, voting='soft')
voting_clf.fit(X_train_clf_scaled, y_train_clf)
# ✓ Correct - soft voting uses probability averages
```

### ⚠️ Model Selection Issue:
- **Uses LR + KNN** - Good choice based on performance
- **Why not NB + LR or NB + KNN?** - No clear justification documented
- **Coursework allows TWO out of THREE** - Your selection is valid but needs justification

**Risk Level:** MEDIUM (needs documentation in report)

---

## SECTION 7: REGRESSION PREPROCESSING

### 🔴 CRITICAL ISSUE - Data Encoding for Regression:
```python
df_approved = df[df['loan_approval_status'] == 0]  # ❌ BIG QUESTION
```

**PROBLEM:** 
- You assume `0 = Approved` based on a comment
- **But what if the encoding is actually 0 = Rejected?**
- **This would mean you're training regression on the WRONG data!**

**Verification Need:**
```python
# You MUST verify this from the coursework requirements:
# "For loan-approved clients, can your machine learning models 
#  offer a reliable estimate of the maximum lending value?"
# 
# Check: Which value actually represents approval?
```

**Risk Level:** 🔴 CRITICAL - Could invalidate entire regression section

---

## SECTION 8: DECISION TREE REGRESSION

### ✅ DT-1 (Fully Grown):
```python
dt1 = DecisionTreeRegressor(random_state=42)
dt1.fit(X_train_reg_scaled, y_train_reg)
y_pred_dt1 = dt1.predict(X_test_reg_scaled)
# ✓ Correct
```

### ⚠️ DT-2 (Pruning) - ENCODING ISSUE:
```python
dt2 = DecisionTreeRegressor(max_depth=4, random_state=42)
# ✓ max_depth=4 creates simple tree
# ⚠️ But is this "pruning" as the coursework requires?
```

**Pruning vs Prevention:**
- `max_depth=4` = **preventing growth** (pre-pruning)
- True **post-pruning** = `cost_complexity_pruning()` (remove branches after full growth)
- **Coursework says "pruned Decision Tree Regressor to FOUR levels"**
- Your max_depth=4 may not meet this strict requirement

**Better approach:**
```python
# Option 1: Use max_depth (what you did)
dt2 = DecisionTreeRegressor(max_depth=4, random_state=42)

# Option 2: Cost-Complexity Pruning (true pruning)
dt_full = DecisionTreeRegressor(random_state=42)
dt_full.fit(X_train_reg_scaled, y_train_reg)
path = dt_full.cost_complexity_pruning_path(X_train_reg_scaled, y_train_reg)
ccp_alphas = path.ccp_alphas
# Then select alpha that gives ~4 levels
```

**Risk Level:** 🟠 HIGH - May not satisfy coursework requirement strictly

---

## SECTION 9: REGRESSION EVALUATION METRICS

### ✅ Metrics Calculated:
```python
mae_dt1 = mean_absolute_error(y_test_reg, y_pred_dt1)     # ✓
mse_dt1 = mean_squared_error(y_test_reg, y_pred_dt1)      # ✓
rmse_dt1 = np.sqrt(mse_dt1)                                # ✓
r2_dt1 = r2_score(y_test_reg, y_pred_dt1)                 # ✓
```

### ⚠️ Metric Selection Issues:
- **No justification for WHICH metrics to USE/NOT USE**
- Coursework success criteria: *"model deals effectively with errors in Maximum Loan Amount predictions when extreme values are a real concern"*
- **RMSE punishes extreme errors (good for this)** ✓
- **MAE is more robust** ✓
- **R² shows fit quality** ✓
- **But you don't JUSTIFY which to USE based on success criteria**

**Risk Level:** MEDIUM

---

## SECTION 10: CLIENT 60256 PREDICTION

### ✅ Feature Construction:
```python
client_data = {}
for col in X_reg.columns:
    client_data[col] = 0  # Initialize

client_data['age'] = 56.0
client_data['income'] = 57000
# ... etc
# ✓ Manual feature construction
```

### ⚠️ One-Hot Encoding Issues:
```python
if 'home_ownership_RENT' in client_data:
    client_data['home_ownership_RENT'] = 1

if 'loan_intent_MEDICAL' in client_data:
    client_data['loan_intent_MEDICAL'] = 1
# ✓ Conditional check is good
# ⚠️ But assumes exact column names
```

**Potential Issue:**
- One-hot encoded columns might be named differently
- Example: might be `home_ownership_Rent` (capital R) or `home_ownership_RENT`
- Should print actual column names to verify:
```python
print(f"Actual columns: {list(X_reg.columns)}")
```

### ⚠️ Decision Path Interpretation:
```python
# Code attempts to print decision path but:
for node_id in node_ids:
    if feature[node_id] != -2:  # leaf node check
        # prints comparison
# This logic looks correct ✓
```

**Risk Level:** MEDIUM

---

## SECTION 11: CRITICAL ISSUES SUMMARY

### 🔴 CRITICAL (Must fix):

#### Issue 1: **Target Variable Encoding Unknown**
- You don't verify what 0 and 1 mean for `loan_approval_status`
- **Fix:** Add this verification code at the start:
```python
print("Unique values in loan_approval_status:", df['loan_approval_status'].unique())
print("Value counts:\n", df['loan_approval_status'].value_counts())
# Cross-check with coursework requirements
```

#### Issue 2: **Regression Data Selection - Wrong Group?**
- You assume `status==0` is approved, but need to verify from coursework
- **Fix:** Confirm encoding from the coursework document
- **If wrong:** Your entire regression section is invalid

### 🟠 HIGH (Should fix):

#### Issue 3: **Pruning Method May Not Match Coursework**
- `max_depth=4` is prevention, not true pruning
- **Fix:** Consider using `cost_complexity_pruning` for true post-pruning
- Or add comment in notebook explaining why `max_depth` chosen

#### Issue 4: **Missing Success Criteria Justification**
- Your tuning/metric selection doesn't explicitly justify against success criteria
- **Fix:** Add analysis explaining which metrics address the stated success criteria

### 🟡 MEDIUM (Document better):

#### Issue 5: **Ensemble Model Selection Not Justified**
- Why LR + KNN instead of other combinations?
- **Fix:** Add comparison table in notebook

#### Issue 6: **Outlier Handling Thresholds Arbitrary**
- Age=100, Employment=50 - why these values?
- **Fix:** Justify or use statistical methods (IQR, z-score)

---

## SECTION 12: LOGIC CORRECTNESS CHECKLIST

| Aspect | Status | Notes |
|--------|--------|-------|
| Data loading | ✅ | Simple and correct |
| Missing value handling | ✅ | Median/mode appropriate |
| Outlier detection | ⚠️ | Thresholds not justified |
| Feature encoding | ✅ | Binary + one-hot correct |
| Train-test split | ✅ | Stratified, random_state set |
| Scaling | ✅ | Fit on train, transform on test |
| LR implementation | ✅ | sklearn usage correct |
| NB implementation | ✅ | GaussianNB correct |
| KNN implementation | ✅ | Default k=5 used initially |
| GridSearchCV | ✅ | Proper usage |
| Ensemble voting | ✅ | Soft voting correct |
| DT regression | ⚠️ | Max_depth vs true pruning |
| Metric calculation | ✅ | All formulas correct |
| Classification metrics | ✅ | All 5 metrics calculated |
| Regression metrics | ✅ | MAE, RMSE, R² calculated |
| Client prediction | ⚠️ | Assumes correct column names |
| Scaling consistency | ✅ | Separate scalers for clf/reg |
| **Target encoding** | 🔴 **CRITICAL** | **Not verified** |
| **Regression dataset** | 🔴 **CRITICAL** | **Assumes 0=approved** |

---

## SECTION 13: RECOMMENDATIONS FOR FIXES

### Priority 1 - MUST DO (Blocks submission):
```python
# Add at start of notebook to verify encoding
print("\n=== DATA ENCODING VERIFICATION ===")
print("loan_approval_status unique values:", sorted(df['loan_approval_status'].dropna().unique()))
print("Value counts:")
print(df['loan_approval_status'].value_counts())
# THEN: Cross-reference with coursework document to confirm:
# - What does 0 represent?
# - What does 1 represent?
# - Which includes max_allowed_loan values?
```

### Priority 2 - SHOULD DO (Affects accuracy):
```python
# Fix pruning method
# Option A: Add justification comment
# Option B: Use true cost-complexity pruning
path = dt_full.cost_complexity_pruning_path(X_train_reg_scaled, y_train_reg)
ccp_alphas = path.ccp_alphas[:-1]
# Find alpha that gives ~4 depth
dt2_tuned = DecisionTreeRegressor(ccp_alpha=ccp_alpha, random_state=42)
dt2_tuned.fit(X_train_reg_scaled, y_train_reg)
```

### Priority 3 - NICE TO HAVE (Improves documentation):
```python
# Justify outlier thresholds with statistics
Q1_age = df['age'].quantile(0.25)
Q3_age = df['age'].quantile(0.75)
IQR_age = Q3_age - Q1_age
upper_bound = Q3_age + 1.5 * IQR_age
print(f"Age outlier threshold (IQR): {upper_bound:.2f}")

# Document why metrics chosen
print("\nMetrics Selection Justification:")
print("- RMSE: Penalizes large errors (important for extreme loan amounts)")
print("- MAE: Robust to outliers")
print("- R²: Shows fit quality")
```

---

## SECTION 14: DATA LEAKAGE CHECK

### Classification Data Leakage: ✅ NO
- Split done on X_clf/y_classification before scaling
- Scaler fit only on training data
- Same random seed ensures reproducibility

### Regression Data Leakage: ✅ NO
- Split done on X_reg/y_reg before scaling
- Scaler fit only on training data

**Overall:** Data leakage risk is **LOW** ✓

---

## SECTION 15: REPRODUCIBILITY CHECK

```python
# Random seeds used:
random_state=42  # ✓ Set in all train_test_split calls
                 # ✓ Set in all model initializations
                 # ✓ Set in GridSearchCV (via model random_state)
```

**Reproducibility:** ✅ **GOOD** - Results should be reproducible

---

## FINAL VERDICT

### Overall Code Quality: **7/10** ⚠️

**Strengths:**
- ✅ Data preprocessing logic is sound
- ✅ Proper ML practices (scaling, stratification, separate scalers)
- ✅ All required models implemented
- ✅ Proper evaluation metrics
- ✅ Good attempt at hyperparameter tuning

**Critical Weaknesses:**
- 🔴 Target variable encoding NOT verified
- 🔴 Regression data subset selection not justified
- 🟠 Pruning method may not match coursework spec
- 🟠 Success criteria justification missing

### Submission Readiness: **NOT READY**

**Must resolve before submission:**
1. ✅ Verify target encoding and document it
2. ✅ Confirm regression data uses correct approved/rejected group
3. ✅ Add success criteria justification in report
4. ✅ Consider using true pruning method for DT-2

**Estimated Impact if issues remain:**
- -5-10 marks if encoding assumptions wrong
- -10-20 marks if entire regression section uses wrong data
- -5 marks if pruning method questioned

---

**Recommendation:** Review encoding immediately and restructure notebooks before final submission.

