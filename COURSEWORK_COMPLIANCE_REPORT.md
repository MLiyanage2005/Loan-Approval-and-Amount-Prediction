# COURSEWORK COMPLIANCE REPORT
**Student ID:** W2151920  
**Module:** 5DATA002W.2 - Machine Learning Data Mining  
**Date:** 8 April 2026  
**Report Generated:** Automated Compliance Check

---

## EXECUTIVE SUMMARY

This report evaluates your machine learning coursework submission against the official University of Westminster requirements document: *(2025)5DATA002W.2_MachineLearningDataMining_Coursework_Setting_Student_Document_Revised(v.1).docx*

### Overall Status: ⚠️ **INCOMPLETE - CRITICAL ISSUES IDENTIFIED**

Your current work has fundamental structural and compliance issues that **MUST be addressed before submission**.

---

## 1. SUBMISSION STRUCTURE REQUIREMENT

### Requirement: THREE SEPARATE JUPYTER NOTEBOOKS (.ipynb format)
- **Notebook 1:** Data Understanding, Cleaning & Preparation
- **Notebook 2:** Loan Approval Classification Models & Hyperparameter Tuning  
- **Notebook 3:** Ensemble Classifiers & Decision Tree Regression

### Your Current Status: ❌ NON-COMPLIANT
**Issues:**
1. You have **ONE combined notebook** (`ML_CW_W2151920_fixed.ipynb`) instead of THREE separate notebooks
2. All code is mixed together without proper separation required by the coursework specification
3. The document explicitly requires: *"A fully functional Final Implementation for Python Notebook 1... Notebook 2... Notebook 3... in .ipynb format"*

**Action Required:** CRITICAL
- [ ] Create three separate `.ipynb` files with proper naming:
  - `ML_CW_W2151920_Notebook1_DataPrep.ipynb`
  - `ML_CW_W2151920_Notebook2_Classification.ipynb`
  - `ML_CW_W2151920_Notebook3_Ensemble_Regression.ipynb`

---

## 2. CODE DOCUMENTATION REQUIREMENTS

### Requirement: Each line must have a comment explaining what it does

### Your Current Status: ✅ PARTIALLY COMPLIANT
**Finding:** Your code has some documentation but **inconsistent coverage**

**Example Issues:**
- Some code blocks lack comments
- Comments are sometimes too brief
- Missing explanation of logic for complex operations

**Action Required:** HIGH PRIORITY
- [ ] Add comprehensive comments to EVERY line of code
- [ ] Ensure each code cell has a Text Cell above it stating:
  - Which Code Reuse Session the code was leveraged from
  - Any external code with tutor approval documentation

---

## 3. MARKDOWN CELLS - SOURCE ATTRIBUTION

### Requirement: Each Code Cell must have a Text Cell above it stating:
- Exact code block from Code Reuse Session 1/2/3
- Session name correctly noted
- If external code: tutor approval with date and reference

### Your Current Status: ❌ NON-COMPLIANT
**Issues:**
- **Missing Text Cells** between code cells
- **No reference** to Code Reuse Sessions
- **No tutor approval documentation** for any external code

**Action Required:** CRITICAL
- [ ] Add Text/Markdown cells between each code group
- [ ] Format: *"Leveraged Code: [Session Name] - [Brief description]"*
- [ ] Example: *"Leveraged Code: Code Reuse Session 1 - Data Cleaning & Preparation"*

---

## 4. AUTHOR INFORMATION

### Requirement: Each notebook must contain:
- Your name as author
- Name of person who conducted Code Peer Review
- Date of peer review

### Your Current Status: ❌ NON-COMPLIANT
**Issues:**
- No author information found
- No peer reviewer name documented
- No review date recorded

**Action Required:** HIGH PRIORITY
- [ ] Add author cell in each notebook with format:
```
Author: [Your Name]
Student ID: W2151920
Peer Reviewer: [Peer/Tutor Name]
Review Date: [Date]
```

---

## 5. ALGORITHMS REQUIRED

### Classification Models Required (Notebook 2):
- [x] Logistic Regression (LR)
- [x] Naïve Bayes (NB)
- [x] K-Nearest Neighbours (KNN)
- [x] Hyperparameter Tuning with GridSearchCV
- **Status:** ✅ Code appears to be present

### Ensemble Model Required (Notebook 3):
- Probability-based Voting Ensemble combining **TWO out of THREE** base learners
- **Status:** ⚠️ NEEDS VERIFICATION - Check if implemented correctly

### Regression Models Required (Notebook 3):
- [x] Decision Tree Regressor (fully grown - DT-1)
- [x] Pruned Decision Tree Regressor (4 levels max - DT-2)
- **Status:** ✅ Code appears to be present

---

## 6. DATA SPLIT REQUIREMENTS

### Requirement:
- Train-Test split must ensure:
  1. All models tested on **same test instances**
  2. Label ratio "Approved" to "Rejected" same in training & test sets
- Must use `stratify` parameter and seed for reproducibility

### Your Current Status: ✅ APPEARS COMPLIANT
**Finding:** Code uses stratified split with random_state

---

## 7. ANALYSIS REPORT REQUIREMENTS

### Requirement: Official Report with specific tasks

### Case Study A: Loan Approval Status (43 Marks)
**Tasks Required:**
- **Task 1:** Domain Understanding - List variables to RETAIN/DROP with justification (3 marks)
- **Task 2:** EDA - Descriptive stats, variable types, target distribution (2 marks)
- **Task 3:** Data Preparation - identify issues, suggest fixes, implement solutions (8 marks)
- **Task 4:** Classification Modeling - Algorithm types, features, train-test split (6 marks)
- **Task 5:** Model Evaluation using success criteria (24 marks)
  - Confusion matrices, classification reports, AUC-ROC
  - Choose USE/NOT USE metrics based on success criteria
  - Select best model
  - Hyperparameter tuning with GridSearchCV
  - Model criticism
  - Ensemble learner results

**Case Study B: Maximum Loan Amount (36 Marks)**
**Tasks Required:**
- **Task 1:** Domain Understanding - Dataset dimensions & features (2 marks)
- **Task 2:** Regression Modeling - Build DT-1 & DT-2 models (12 marks)
- **Task 3:** Model Evaluation - Determine best model (22 marks)
- **Bonus:** Client 60256 prediction and interpretation

### Your Current Status: ❌ NON-COMPLIANT
**Issues:**
- **NO ANALYSIS REPORT FOUND**
- coursework requires a formal written report document (max 20 pages, Arial 10pt)
- Must include tables, screenshots, interpretations, and justifications
- Must follow exact task numbering and headers

**Action Required:** CRITICAL
- [ ] Create formal Analysis Report document (.pdf or .docx)
- [ ] Include all tasks from Case Study A (Tasks 1-5) - 43 marks
- [ ] Include all tasks from Case Study B (Tasks 1-3) - 36 marks
- [ ] Max 20 pages including figures and tables
- [ ] Minimum Arial size 10, single-spaced
- [ ] Follow word limits for each task
- [ ] Match ALL results with Python Notebook results

---

## 8. PEER REVIEW DOCUMENTATION

### Requirement: Meeting forms from THREE code peer review sessions

### Session 1 (Week 4): Data Preparation
### Session 2 (Week 8): Classification Modeling
### Session 3 (Week 10): Ensemble & Regression

**Form Must Include:**
- Team members names
- Meeting date/time/venue
- Attendees and absentees
- Minimum 3 tests per notebook with Pass/Fail results
- Improvement summary and feedback

### Your Current Status: ❌ NO EVIDENCE
**Issues:**
- No meeting form documentation found
- No evidence of peer review process
- Cannot verify code quality testing

**Action Required:** REQUIRED FOR FINAL SUBMISSION
- [ ] Complete and submit peer review forms for all three sessions
- [ ] Document tests performed and results
- [ ] Include evidence of feedback received and addressed

---

## 9. CRITICAL COURSEWORK CONSTRAINTS

### Plagiarism & Collusion Warning:
**Your Responsibility:**
- ❌ Do NOT share code or analysis with classmates
- ❌ Do NOT share with peer reviewers (only demo in sessions)
- ❌ Properly cite and get tutor approval for any external code
- ✅ Get face-to-face feedback from tutors

### Format & Submission Penalties:
- **Page Limit:** Max 20 pages for Analysis Report (exceeding = -20% penalty)
- **Font:** Minimum Arial 10pt single-spaced (non-compliance = -20% penalty)
- **Code Cell Comments:** MANDATORY (missing = mark deduction)
- **Results Matching:** Notebook results must match report results (discrepancy = 0 for that task)
- **File Format:** Must submit THREE .ipynb files (other formats = 0%)

---

## 10. FILE ORGANIZATION CHECK

### Required Files:

**✅ Present:**
- [x] `loan_approval_data (1).csv` - Dataset
- [x] Visualization images (target_distributions.png, etc.)
- [x] Main notebook code

**❌ Missing:**
- [ ] `ML_CW_W2151920_Notebook1_DataPrep.ipynb` - Separate Notebook 1
- [ ] `ML_CW_W2151920_Notebook2_Classification.ipynb` - Separate Notebook 2
- [ ] `ML_CW_W2151920_Notebook3_Ensemble_Regression.ipynb` - Separate Notebook 3
- [ ] `ML_CW_W2151920_AnalysisReport.pdf` - Analysis Report
- [ ] Peer review meeting forms (3 forms)

---

## 11. DATASET COMPLIANCE

### Requirement: Use provided `loan_approval_data (1).csv`

**Your Status:** ✅ COMPLIANT
- [x] Dataset present in workspace
- [x] Properly referenced in notebook

---

## 12. TASK-SPECIFIC REQUIREMENTS CHECKLIST

### Case Study A - Loan Approval Classification

#### Task 1: Domain Understanding (3 marks)
- [ ] Table with variables to RETAIN
- [ ] Table with variables to DROP
- [ ] Logical justification for each decision
- [ ] In-text citations (Harvard style)

#### Task 2: EDA (2 marks)
- [ ] Descriptive statistics for RETAINED variables
- [ ] Variable scale types (nominal, ordinal, continuous)
- [ ] Target variable distribution plot
- [ ] Screenshots of code outputs only

#### Task 3: Data Preparation (8 marks)
- [ ] Report data quality issues found
- [ ] Suggested mitigation methods
- [ ] Implementation in Notebook 1
- [ ] Before/after screenshots
- [ ] Issue resolution annotations

#### Task 4: Classification Modeling (6 marks)
- [ ] Algorithm types table (parametric vs non-parametric)
- [ ] Learnable parameters listed
- [ ] Hyperparameter tuning candidates
- [ ] Feature list with shape output
- [ ] Train-test split ratio justification (<150 words)
- [ ] Stratification evidence & justification (<150 words)

#### Task 5: Model Evaluation (24 marks)
- [ ] Confusion matrices for all 3 models (LR, KNN, NB)
- [ ] Classification reports
- [ ] AUC-ROC curves
- [ ] Metric selection (USE/NOT USE) with justification (7 marks)
- [ ] Test scores in table format
- [ ] Best model recommendation (<100 words) (2 marks)
- [ ] Hyperparameter tuning results (5 marks)
- [ ] GridSearchCV code block shown
- [ ] Best hyperparameters documented
- [ ] Confusion matrices before/after tuning
- [ ] Tuning impact commentary
- [ ] Model criticism & ethical issues (2 marks)
- [ ] Ensemble learner results (5 marks)
  - Code block for ensemble setup
  - Confusion matrices and classification reports for 2 base learners
  - Confusion matrix and classification report for ensemble
  - Justification for base learner selection
  - Improvement commentary
  - Recommendation for ensemble vs individual model

### Case Study B - Maximum Loan Amount Regression

#### Task 1: Domain Understanding (2 marks)
- [ ] Dataset dimensions output
- [ ] Feature names list
- [ ] Code output screenshot

#### Task 2: Regression Modeling (12 marks)
- [ ] Benefits of DT regressor explanation (<150 words) (2 marks)
- [ ] DT-1 code block (fully grown)
- [ ] DT-2 code block (pruned 4 levels)
- [ ] Pruning explanation (<200 words) with benefits/disadvantages
- [ ] High-resolution DT-1 visualization
- [ ] High-resolution DT-2 visualization

#### Task 3: Model Evaluation (22 marks)
- [ ] Metric selection table (USE/NOT USE) (8 marks)
- [ ] Justification for each metric
- [ ] Test scores for both models
- [ ] Best model recommendation with success criteria satisfaction (4 marks)
- [ ] Concerns about selected metrics (4 marks)
- [ ] Client 60256 prediction (6 marks)
  - Which DT model used (DT-1 or DT-2)
  - Predicted loan amount
  - Interpretation of prediction path

---

## SCORING BREAKDOWN

**Total Coursework Marks: 100**

- **Part 1 & 2:** Code Reuse Sessions & Peer Review = Not directly graded (booster)
- **Part 3:** Analysis Report Tasks = **79 Marks**
  - Case Study A (Loan Approval): 43 marks
  - Case Study B (Max Loan Amount): 36 marks
- **Part 4:** Python Notebooks Implementation = **21 Marks**
  - Notebook 1: 7 marks
  - Notebook 2: 7 marks
  - Notebook 3: 7 marks

**Current Estimated Score: INCOMPLETE** (Cannot grade without proper structure)

---

## RECOMMENDATIONS & ACTION PLAN

### IMMEDIATE (CRITICAL - Do within 2 days):
1. **Restructure notebooks** - Create 3 separate .ipynb files by splitting current notebook
2. **Add author information** - Include author, peer reviewer, review date in each
3. **Add source attribution** - Create Text cells referencing Code Reuse Sessions
4. **Complete code documentation** - Comment every line of code

### SHORT TERM (High Priority - Within 1 week):
5. **Create Analysis Report** - Write formal report with all required tasks and tables
6. **Generate screenshots** - Capture code outputs for report
7. **Verify results matching** - Ensure notebook results match report results

### MEDIUM TERM (Before final submission):
8. **Conduct peer reviews** - Complete all three peer review session forms
9. **Address feedback** - Iterate based on peer and tutor feedback
10. **Final validation** - Verify all files are in correct format (.ipynb for notebooks)

### Format & Compliance Checklist:
- [ ] All code cell-by-cell comments added
- [ ] All markdown source citations added
- [ ] Author & reviewer info in each notebook
- [ ] Analysis report ≤20 pages, Arial 10pt
- [ ] All results match between notebook and report
- [ ] No AI-generated code without tutor approval
- [ ] Peer review forms completed and signatures obtained
- [ ] Three separate .ipynb notebooks created
- [ ] No code shared with classmates
- [ ] Proper Harvard referencing in report

---

## DOCUMENT VERSION INFO
- **Report Version:** 1.0
- **Generated:** 8 April 2026
- **Coursework Document Reference:** (2025)5DATA002W.2_MachineLearningDataMining_Coursework_Setting_Student_Document_Revised(v.1).docx
- **Evaluated Submissions:** ML_CW_W2151920_fixed.ipynb

---

## NEXT STEPS

**Before you proceed further, please:**

1. **Review this report carefully** - Note all ❌ items that are non-compliant
2. **Prioritize critical items** - Restructure the notebooks first
3. **Schedule meeting with tutor** - Clarify any questions about requirements
4. **Request support** - If you need assistance with Git/code management in splitting notebooks

**Contact tutor for:** 
- Clarification on peer reviewer arrangement
- Approval of any external code not from tutorials
- Guidance on completing Analysis Report tasks

---

**Report Status:** ✅ COMPLETE  
**Recommendation:** ⚠️ SIGNIFICANT WORK REQUIRED - Begin restructuring immediately

