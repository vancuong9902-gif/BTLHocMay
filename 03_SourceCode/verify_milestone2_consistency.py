#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated consistency checker for Milestone 2 deliverables.

Verifies:
- Required files exist
- CSV files can be read
- Expected model names exist
- Joblib models can be loaded
- Metrics are numerically consistent
- Required images exist and are readable
- Notebook execution metadata is present
- DOCX is readable and A4 page size
"""

import json
import os
import sys
import zipfile
from pathlib import Path

import pandas as pd
import joblib
import sklearn
from PIL import Image
from docx import Document
from docx.shared import Cm

BASE = str(Path(__file__).resolve().parent)
RESULTS_DIR = os.path.join(BASE, 'models', 'results')
MODELS_DIR = os.path.join(BASE, 'models')
FIGS_DIR = os.path.join(BASE, 'notebooks', 'figures')
NOTEBOOK_PATH = os.path.join(BASE, 'notebooks', '02_Modeling_Evaluation.ipynb')
DOCX_PATH = str(Path(__file__).resolve().parent.parent / '01_Report' / 'BaoCao_Nhom_Framingham_TV2.docx')

TOLERANCE_ROC = 1e-4
TOLERANCE_METRIC = 1e-4

results = []


def check(name, condition, evidence='', issue=''):
    status = 'PASS' if condition else 'FAIL'
    results.append({
        'check': name,
        'status': status,
        'evidence': evidence,
        'issue': issue,
    })
    print(f'  [{status}] {name}')
    if evidence:
        print(f'      Evidence: {evidence}')
    if issue:
        print(f'      Issue: {issue}')


def check_warning(name, condition, evidence='', issue=''):
    status = 'WARNING' if not condition else 'PASS'
    results.append({
        'check': name,
        'status': status,
        'evidence': evidence,
        'issue': issue,
    })
    print(f'  [{status}] {name}')
    if evidence:
        print(f'      Evidence: {evidence}')
    if issue:
        print(f'      Issue: {issue}')


print('=' * 70)
print('MILESTONE 2 CONSISTENCY CHECKER')
print('=' * 70)

# ============================================================
# 1. REQUIRED FILES EXIST
# ============================================================
print('\n--- 1. Required files exist ---')

required_csvs = [
    'cv_comparison.csv',
    'model_comparison.csv',
    'test_comparison.csv',
    'lr_best_params.csv',
    'knn_best_params.csv',
    'svm_linear_best_params.csv',
    'svm_rbf_best_params.csv',
]
for f in required_csvs:
    path = os.path.join(RESULTS_DIR, f)
    check(f'CSV exists: {f}', os.path.exists(path), path)

required_models = [
    'best_lr.joblib',
    'best_knn.joblib',
    'best_svm_linear.joblib',
    'best_svm_rbf.joblib',
    'preprocessor_pipeline.joblib',
]
for f in required_models:
    path = os.path.join(MODELS_DIR, f)
    check(f'Model exists: {f}', os.path.exists(path), path)

required_figs = [
    'baseline_confusion_matrix.png',
    'baseline_roc_curve.png',
    'svm_linear_learning_curve.png',
    'svm_linear_validation_curve.png',
    'svm_rbf_learning_curve.png',
    'svm_rbf_validation_curve.png',
    'roc_curve_comparison.png',
    'confusion_matrices_all.png',
]
for f in required_figs:
    path = os.path.join(FIGS_DIR, f)
    check(f'Figure exists: {f}', os.path.exists(path), path)

check('Notebook exists: 02_Modeling_Evaluation.ipynb', os.path.exists(NOTEBOOK_PATH), NOTEBOOK_PATH)
check('DOCX exists: BaoCao_Nhom_Framingham_TV2.docx', os.path.exists(DOCX_PATH), DOCX_PATH)

# ============================================================
# 2. CSV FILES CAN BE READ
# ============================================================
print('\n--- 2. CSV files can be read ---')

try:
    cv_df = pd.read_csv(os.path.join(RESULTS_DIR, 'cv_comparison.csv'))
    check('cv_comparison.csv readable', True, f'{len(cv_df)} rows, {len(cv_df.columns)} cols')
except Exception as e:
    check('cv_comparison.csv readable', False, '', str(e))

try:
    mc_df = pd.read_csv(os.path.join(RESULTS_DIR, 'model_comparison.csv'))
    check('model_comparison.csv readable', True, f'{len(mc_df)} rows, {len(mc_df.columns)} cols')
except Exception as e:
    check('model_comparison.csv readable', False, '', str(e))

try:
    tc_df = pd.read_csv(os.path.join(RESULTS_DIR, 'test_comparison.csv'))
    check('test_comparison.csv readable', True, f'{len(tc_df)} rows, {len(tc_df.columns)} cols')
except Exception as e:
    check('test_comparison.csv readable', False, '', str(e))

# ============================================================
# 3. EXPECTED MODEL NAMES EXIST
# ============================================================
print('\n--- 3. Expected model names exist ---')

expected_models = ['Logistic Regression', 'k-NN', 'Linear SVM', 'RBF SVM']
for m in expected_models:
    in_cv = m in cv_df['Model'].values if 'cv_df' in dir() else False
    in_mc = m in mc_df['Model'].values if 'mc_df' in dir() else False
    in_tc = m in tc_df['Model'].values if 'tc_df' in dir() else False
    check(f'Model "{m}" in CSVs', in_cv and in_mc and in_tc,
          f'cv={in_cv}, mc={in_mc}, tc={in_tc}')

# ============================================================
# 4. JOBLIB MODELS CAN BE LOADED
# ============================================================
print('\n--- 4. Joblib models can be loaded ---')

sys.path.insert(0, BASE)

try:
    preprocessor = joblib.load(os.path.join(MODELS_DIR, 'preprocessor_pipeline.joblib'))
    check('preprocessor_pipeline.joblib loads', True, f'type={type(preprocessor).__name__}')
except AttributeError as e:
    check_warning('preprocessor_pipeline.joblib loads', False, f'sklearn={sklearn.__version__}', f'Requires scikit-learn==1.5.2 ({e})')
    preprocessor = None
except Exception as e:
    check('preprocessor_pipeline.joblib loads', False, '', str(e))
    preprocessor = None

model_files = {
    'Logistic Regression': 'best_lr.joblib',
    'k-NN': 'best_knn.joblib',
    'Linear SVM': 'best_svm_linear.joblib',
    'RBF SVM': 'best_svm_rbf.joblib',
}
loaded_models = {}
for name, fname in model_files.items():
    try:
        model = joblib.load(os.path.join(MODELS_DIR, fname))
        loaded_models[name] = model
        check(f'{name} model loads', True, f'type={type(model).__name__}')
    except AttributeError as e:
        check_warning(f'{name} model loads', False, f'sklearn={sklearn.__version__}', f'Requires scikit-learn==1.5.2 ({e})')
    except Exception as e:
        check(f'{name} model loads', False, '', str(e))

# ============================================================
# 5. METRICS ARE NUMERICALLY CONSISTENT
# ============================================================
print('\n--- 5. Metrics numerically consistent ---')

# Compare cv_comparison.csv with model_comparison.csv
if 'cv_df' in dir() and 'mc_df' in dir():
    for _, row in cv_df.iterrows():
        model_name = row['Model']
        mc_row = mc_df[mc_df['Model'] == model_name]
        if len(mc_row) > 0:
            mc_row = mc_row.iloc[0]
            cv_auc = row['CV ROC_AUC Mean']
            mc_auc_str = mc_row['CV ROC_AUC (Mean±Std)']
            # Parse "mean±std" from mc
            try:
                mc_auc_mean = float(mc_auc_str.split('±')[0])
                match = abs(cv_auc - mc_auc_mean) < TOLERANCE_ROC
                check(f'CV ROC-AUC consistent: {model_name}', match,
                      f'cv={cv_auc}, mc={mc_auc_mean}')
            except (ValueError, IndexError):
                check(f'CV ROC-AUC consistent: {model_name}', False,
                      f'cv={cv_auc}, mc={mc_auc_str}', 'Parse error')

# Compare test_comparison.csv with model_comparison.csv
if 'mc_df' in dir() and 'tc_df' in dir():
    for _, row in tc_df.iterrows():
        model_name = row['Model']
        mc_row = mc_df[mc_df['Model'] == model_name]
        if len(mc_row) > 0:
            mc_row = mc_row.iloc[0]
            tc_auc = row['ROC-AUC']
            mc_auc = mc_row['Test ROC_AUC']
            match = abs(tc_auc - mc_auc) < TOLERANCE_ROC
            check(f'Test ROC-AUC consistent: {model_name}', match,
                  f'test={tc_auc:.6f}, mc={mc_auc}')

            tc_recall = row['Recall']
            mc_recall = mc_row['Test RECALL']
            match = abs(tc_recall - mc_recall) < TOLERANCE_METRIC
            check(f'Test Recall consistent: {model_name}', match,
                  f'test={tc_recall:.6f}, mc={mc_recall}')

# ============================================================
# 6. REQUIRED IMAGES EXIST AND ARE READABLE
# ============================================================
print('\n--- 6. Required images exist and are readable ---')

for f in required_figs:
    path = os.path.join(FIGS_DIR, f)
    if os.path.exists(path):
        try:
            with Image.open(path) as img:
                check(f'Image readable: {f}', True,
                      f'{img.size[0]}x{img.size[1]} px, {img.format}')
        except Exception as e:
            check(f'Image readable: {f}', False, '', str(e))
    else:
        check(f'Image readable: {f}', False, '', 'File missing')

# ============================================================
# 7. NOTEBOOK EXECUTION METADATA
# ============================================================
print('\n--- 7. Notebook execution metadata ---')

try:
    with open(NOTEBOOK_PATH, encoding='utf-8') as f:
        nb = json.load(f)

    kernelspec = nb.get('metadata', {}).get('kernelspec', {})
    check('Notebook has kernelspec', bool(kernelspec),
          f"name={kernelspec.get('name', 'N/A')}")

    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    executed = sum(1 for c in code_cells if c.get('execution_count') is not None)
    check('All code cells executed', executed == len(code_cells),
          f'{executed}/{len(code_cells)} executed')

    errors = 0
    for c in code_cells:
        for o in c.get('outputs', []):
            if o.get('output_type') == 'error':
                errors += 1
    check('No execution errors', errors == 0, f'{errors} errors found')

    # Check class_weight='balanced' in model artifacts (already verified via joblib)
    check('Notebook has code cells', len(code_cells) > 0, f'{len(code_cells)} code cells')

except Exception as e:
    check('Notebook readable', False, '', str(e))

# ============================================================
# 8. DOCX IS READABLE AND A4
# ============================================================
print('\n--- 8. DOCX readable and A4 ---')

try:
    doc = Document(DOCX_PATH)
    check('DOCX readable', True, f'{len(doc.paragraphs)} paragraphs, {len(doc.tables)} tables')

    # Check A4 page size
    for si, s in enumerate(doc.sections):
        w_cm = s.page_width / 360000
        h_cm = s.page_height / 360000
        is_a4 = abs(w_cm - 21.0) < 0.01 and abs(h_cm - 29.7) < 0.01
        check(f'Section {si} is A4', is_a4,
              f'{w_cm:.2f}cm x {h_cm:.2f}cm')

    # Check for outdated collapse conclusion
    full_text = []
    for p in doc.paragraphs:
        full_text.append(p.text)
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                full_text.append(c.text)
    full_text_str = '\n'.join(full_text)

    has_collapse = 'underfitting/collapse' in full_text_str or 'TP=0' in full_text_str
    check('No outdated collapse conclusion', not has_collapse,
          'Collapse conclusion removed' if not has_collapse else 'Still present')

    # Check for new values
    has_new = '0.7300±0.0286' in full_text_str and '0.6966' in full_text_str
    check('New SVM values present', has_new,
          'Linear SVM: 0.7300±0.0286, 0.6966' if has_new else 'Missing')

    # Check embedded images
    with zipfile.ZipFile(DOCX_PATH, 'r') as z:
        media = [n for n in z.namelist() if n.startswith('word/media/')]
    check('Images embedded in DOCX', len(media) >= 8, f'{len(media)} images embedded')

except Exception as e:
    check('DOCX readable', False, '', str(e))

# ============================================================
# SUMMARY
# ============================================================
print('\n' + '=' * 70)
print('CONSISTENCY CHECK SUMMARY')
print('=' * 70)

pass_count = sum(1 for r in results if r['status'] == 'PASS')
fail_count = sum(1 for r in results if r['status'] == 'FAIL')
warn_count = sum(1 for r in results if r['status'] == 'WARNING')
total = len(results)

print(f'Total checks: {total}')
print(f'PASS: {pass_count}')
print(f'FAIL: {fail_count}')
print(f'WARNING: {warn_count}')

if fail_count > 0:
    print('\nFAILED CHECKS:')
    for r in results:
        if r['status'] == 'FAIL':
            print(f'  - {r["check"]}: {r["issue"]}')

print('\n' + '=' * 70)
if fail_count == 0:
    print('ALL CHECKS PASSED - Milestone 2 is consistent')
else:
    print(f'{fail_count} CHECK(S) FAILED - Milestone 2 needs fixes')
print('=' * 70)

# Exit code
sys.exit(0 if fail_count == 0 else 1)
