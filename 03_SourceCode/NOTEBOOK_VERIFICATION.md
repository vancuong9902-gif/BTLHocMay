# Notebook Verification Report

**Notebook:** `notebooks/02_Modeling_Evaluation_executed.ipynb`  
**Original:** `notebooks/02_Modeling_Evaluation.ipynb` (unchanged)  
**Fixed (pre-execution):** `notebooks/02_Modeling_Evaluation_fixed.ipynb`  
**Kernel:** `BTLHocMay-TV2-Python`  
**Python:** `03_SourceCode\.venv\Scripts\python.exe`  
**Working directory:** `03_SourceCode\notebooks`  
**Date:** 2026-12-04

## Execution Summary

| Metric | Value |
|--------|-------|
| Total cells | 47 |
| Code cells | 32 |
| Markdown cells | 15 |
| Cells executed | 32/32 |
| Execution errors | 0 |
| All cells have execution_count | Yes |

## Fixes Applied

### 1. `class_weight='balanced'` (cells 4, 9, 13, 31)
- **Cell 4:** Baseline Logistic Regression pipeline - `class_weight='balanced'` added to `LogisticRegression()`
- **Cell 9:** Linear SVM pipeline + GridSearchCV param grid - `class_weight='balanced'` added to `LinearSVC()`
- **Cell 13:** RBF SVM pipeline + GridSearchCV param grid - `class_weight='balanced'` added to `SVC()`
- **Cell 31:** RBF SVM validation curve pipeline - `class_weight='balanced'` added to `SVC()`

### 2. `test_key_map` fix (cell 30 / 10.4)
- Fixed `KeyError: 'ROC_AUC'` in model_comparison generation by mapping metric keys to test result dict keys:
  - `roc_auc` -> `'ROC-AUC'`
  - `recall` -> `'Recall'`
  - `f1` -> `'F1-Score'`
  - `precision` -> `'Precision'`
  - `accuracy` -> `'Accuracy'`

### 3. Working directory fix (cell 2 / imports)
- Added `os.chdir` to notebooks directory so relative paths (`../models/results/`, `../models/plots/`, etc.) resolve correctly.

### 4. GridSearchCV execution (cells 13, 18, 23)
- Changed from loading stale pickled artifacts to actually calling `GridSearchCV.fit()` on training data.

## Best Parameters (Task 3)

| Model | Best Params | Best CV ROC-AUC |
|-------|-------------|-----------------|
| Logistic Regression | C=0.1 | ~0.73 |
| k-NN | n_neighbors=21, weights='distance', p=2, metric='minkowski' | 0.6913 |
| Linear SVM | C=0.01 | ~0.73 |
| RBF SVM | C=1, gamma=0.01 | ~0.73 |

All models use `class_weight='balanced'`.

## Generated Output Files

### CSV results (`models/results/`)
- `lr_best_params.csv`
- `knn_best_params.csv`
- `knn_gridsearch_results.csv`
- `cv_comparison.csv`
- `svm_linear_gridsearch_results.csv`
- `svm_linear_best_params.csv`
- `model_comparison.csv`
- `svm_linear_test_metrics.csv`
- `svm_rbf_best_params.csv`
- `test_comparison.csv`
- `svm_rbf_test_metrics.csv`
- `svm_rbf_gridsearch_results.csv`

### Figures (`notebooks/figures/`)
- `knn_validation_curve.png`
- `knn_learning_curve.png`
- `confusion_matrices_all.png`
- `baseline_roc_curve.png`
- `baseline_learning_curve.png`
- `baseline_confusion_matrix.png`
- `roc_curve_comparison.png`
- `svm_linear_learning_curve.png`
- `svm_rbf_learning_curve.png`
- `svm_rbf_validation_curve.png`
- `svm_linear_validation_curve.png`

## Vietnamese Interpretations Updated

### Section 14 (cell 45): Overfitting, Underfitting, and Convergence
- Learning curve analysis for all 4 models
- Validation curve analysis for k-NN, Linear SVM, RBF SVM
- Experimental conclusions

### Section 15 (cell 46): Experimental Conclusions
- Summary of results for all models
- Recommendations for Milestone 3 (Ensemble methods, threshold optimization, calibration, feature selection)

## Verification Status

- [x] All 32 code cells executed successfully
- [x] No execution errors
- [x] All CSV result files generated in `models/results/`
- [x] All figure PNG files generated in `notebooks/figures/`
- [x] `class_weight='balanced'` verified in cells 4, 9, 13, 31
- [x] `test_key_map` fix verified in cell 30
- [x] Vietnamese interpretations updated in cells 45-46
- [x] Executed notebook saved as `02_Modeling_Evaluation_executed.ipynb`
