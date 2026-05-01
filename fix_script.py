import re

with open('ML_CW_W2151920_fixed.py', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Fix Regression filtering
new_reg_setup = '''
# Regression uses ONLY approved loans (loan_approval_status == 0)
df_approved = df[df['loan_approval_status'] == 0].copy()

# Prepare regression features
X_reg = df_approved.drop(columns=['loan_approval_status', 'max_allowed_loan'])
y_reg = df_approved['max_allowed_loan']
'''

old_reg_setup = '''X_reg = df.drop(columns=['loan_approval_status', 'max_allowed_loan'])
y_reg = df['max_allowed_loan']'''

content = content.replace(old_reg_setup, new_reg_setup.strip())

# 2. Move evaluate_classifier function definition to the TOP of Section 4
evaluate_func_regex = r'def evaluate_classifier\(name, y_true, y_pred, model, X_test\):[\s\S]*?    \}'
match = re.search(evaluate_func_regex, content)
if match:
    func_text = match.group(0)
    # Remove it from old place
    content = content.replace(func_text, '')
    
    # insert at beginning of section 4 after imports
    insert_marker = 'from sklearn.model_selection import GridSearchCV\n'
    content = content.replace(insert_marker, insert_marker + '\n' + func_text + '\n')

# 3. Move evaluations immediately under their models
eval_lr = r'results_lr = evaluate_classifier\("Logistic Regression", y_test_clf, y_pred_lr, lr_model, X_test_clf_scaled\)\n'
eval_nb = r'results_nb = evaluate_classifier\("Naive Bayes", y_test_clf, y_pred_nb, nb_model, X_test_clf_scaled\)\n'
eval_knn = r'results_knn = evaluate_classifier\("KNN \(default k=5\)", y_test_clf, y_pred_knn, knn_model, X_test_clf_scaled\)\n'

content = re.sub(eval_lr, '', content)
content = re.sub(eval_nb, '', content)
content = re.sub(eval_knn, '', content)

content = content.replace('y_pred_lr = lr_model.predict(X_test_clf_scaled)', 'y_pred_lr = lr_model.predict(X_test_clf_scaled)\nresults_lr = evaluate_classifier("Logistic Regression", y_test_clf, y_pred_lr, lr_model, X_test_clf_scaled)')
content = content.replace('y_pred_nb = nb_model.predict(X_test_clf_scaled)', 'y_pred_nb = nb_model.predict(X_test_clf_scaled)\nresults_nb = evaluate_classifier("Naive Bayes", y_test_clf, y_pred_nb, nb_model, X_test_clf_scaled)')
content = content.replace('y_pred_knn = knn_model.predict(X_test_clf_scaled)', 'y_pred_knn = knn_model.predict(X_test_clf_scaled)\nresults_knn = evaluate_classifier("KNN (default k=5)", y_test_clf, y_pred_knn, knn_model, X_test_clf_scaled)')

with open('ML_CW_W2151920_fixed.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Successfully patched fixed.py!')
