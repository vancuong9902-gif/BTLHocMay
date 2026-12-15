# -*- coding: utf-8 -*-
"""
run_tv3_experiments.py - Thực nghiệm nhóm mô hình Cây, Tập hợp, Phân tích lỗi & SHAP
  - Huấn luyện & tối ưu siêu tham số cho Decision Tree, Random Forest, XGBoost;
    so sánh hiệu quả chống Overfitting giữa Decision Tree đơn lẻ và Ensemble.
  - Phân tích lỗi chuyên sâu (Error Analysis: FN vs FP), tối ưu ngưỡng sàng lọc y tế,
    đánh giá Feature Importance / SHAP và xuất mô hình tốt nhất models/best_model.joblib.
"""

import warnings
warnings.filterwarnings("ignore")

import os
import sys
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    RandomizedSearchCV,
    cross_validate,
    cross_val_predict,
    learning_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    roc_auc_score,
    recall_score,
    f1_score,
    precision_score,
    accuracy_score,
    confusion_matrix,
    roc_curve,
)
from xgboost import XGBClassifier
import xgboost as xgb
import shap

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
from src.features import load_and_split_data, get_preprocessor_pipeline, get_feature_names

DATA_PATH = BASE_DIR / "data" / "framingham.csv"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = MODELS_DIR / "results"
FIGURES_DIR = BASE_DIR / "notebooks" / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")


def eval_metrics(y_true, y_pred, y_prob):
    return {
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
    }


def main():
    print("=" * 72)
    print("THỰC NGHIỆM MÔ HÌNH CÂY, ENSEMBLE, PHÂN TÍCH LỖI & SHAP")
    print("=" * 72)

    X_train, X_test, y_train, y_test = load_and_split_data(
        data_path=str(DATA_PATH), test_size=0.2, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    pos_weight = round(neg_count / pos_count, 2)
    feature_names = get_feature_names()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}, neg/pos ratio: {pos_weight}")

    # =========================================================================
    # 1. UNPRUNED DECISION TREE (ĐỐI CHỨNG OVERFITTING)
    # =========================================================================
    dt_unpruned_pipe = Pipeline([
        ("preprocessor", get_preprocessor_pipeline()),
        ("classifier", DecisionTreeClassifier(class_weight="balanced", random_state=42)),
    ])
    dt_unpruned_pipe.fit(X_train, y_train)

    # =========================================================================
    # 2. TUNED DECISION TREE (GridSearchCV)
    # =========================================================================
    print("\n[1/3] Tuning Decision Tree (GridSearchCV)...")
    t0 = time.time()
    dt_pipe = Pipeline([
        ("preprocessor", get_preprocessor_pipeline()),
        ("classifier", DecisionTreeClassifier(class_weight="balanced", random_state=42)),
    ])
    dt_param_grid = {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [3, 4, 5, 6, 8, 10],
        "classifier__min_samples_split": [10, 20, 40, 60],
        "classifier__min_samples_leaf": [5, 10, 20, 30],
    }
    dt_grid = GridSearchCV(
        dt_pipe, dt_param_grid, scoring="roc_auc", cv=cv,
        n_jobs=-1, refit=True, return_train_score=True, verbose=0
    )
    dt_grid.fit(X_train, y_train)
    best_dt = dt_grid.best_estimator_
    joblib.dump(best_dt, MODELS_DIR / "best_dt.joblib")
    pd.DataFrame(dt_grid.cv_results_).to_csv(RESULTS_DIR / "dt_gridsearch_results.csv", index=False)
    pd.DataFrame([dt_grid.best_params_]).to_csv(RESULTS_DIR / "dt_best_params.csv", index=False)
    print(f"  Done in {time.time()-t0:.1f}s | Best CV AUC: {dt_grid.best_score_:.4f} | Params: {dt_grid.best_params_}")

    # =========================================================================
    # 3. TUNED RANDOM FOREST (RandomizedSearchCV)
    # =========================================================================
    print("\n[2/3] Tuning Random Forest (RandomizedSearchCV, n_iter=50)...")
    t0 = time.time()
    rf_pipe = Pipeline([
        ("preprocessor", get_preprocessor_pipeline()),
        ("classifier", RandomForestClassifier(random_state=42, n_jobs=-1)),
    ])
    rf_param_dist = {
        "classifier__n_estimators": [200, 300, 400, 500],
        "classifier__max_depth": [3, 4, 5, 6],
        "classifier__min_samples_split": [10, 20, 30, 50],
        "classifier__min_samples_leaf": [10, 15, 20, 30, 40],
        "classifier__max_features": ["sqrt", "log2", 0.3, 0.5],
        "classifier__class_weight": ["balanced", "balanced_subsample"],
    }
    rf_search = RandomizedSearchCV(
        rf_pipe, rf_param_dist, n_iter=50, scoring="roc_auc", cv=cv,
        random_state=42, n_jobs=-1, refit=True, return_train_score=True, verbose=0
    )
    rf_search.fit(X_train, y_train)
    best_rf = rf_search.best_estimator_
    joblib.dump(best_rf, MODELS_DIR / "best_rf.joblib")
    pd.DataFrame(rf_search.cv_results_).to_csv(RESULTS_DIR / "rf_randomsearch_results.csv", index=False)
    pd.DataFrame([rf_search.best_params_]).to_csv(RESULTS_DIR / "rf_best_params.csv", index=False)
    print(f"  Done in {time.time()-t0:.1f}s | Best CV AUC: {rf_search.best_score_:.4f} | Params: {rf_search.best_params_}")

    # =========================================================================
    # 4. TUNED XGBOOST (RandomizedSearchCV)
    # =========================================================================
    print("\n[3/3] Tuning XGBoost (RandomizedSearchCV, n_iter=60)...")
    t0 = time.time()
    xgb_pipe = Pipeline([
        ("preprocessor", get_preprocessor_pipeline()),
        ("classifier", XGBClassifier(
            random_state=42, eval_metric="logloss", n_jobs=-1,
            base_score=0.5, scale_pos_weight=pos_weight
        )),
    ])
    xgb_param_dist = {
        "classifier__n_estimators": [100, 150, 200, 250, 300],
        "classifier__max_depth": [1, 2, 3],
        "classifier__learning_rate": [0.01, 0.02, 0.03, 0.05],
        "classifier__subsample": [0.6, 0.7, 0.8, 0.9],
        "classifier__colsample_bytree": [0.5, 0.6, 0.7, 0.8, 1.0],
        "classifier__min_child_weight": [10, 15, 20, 25, 35],
        "classifier__reg_alpha": [1.0, 2.0, 5.0],
        "classifier__reg_lambda": [5.0, 10.0, 20.0, 30.0],
        "classifier__scale_pos_weight": [pos_weight],
    }
    xgb_search = RandomizedSearchCV(
        xgb_pipe, xgb_param_dist, n_iter=60, scoring="roc_auc", cv=cv,
        random_state=42, n_jobs=-1, refit=True, return_train_score=True, verbose=0
    )
    xgb_search.fit(X_train, y_train)
    best_xgb = xgb_search.best_estimator_
    joblib.dump(best_xgb, MODELS_DIR / "best_xgb.joblib")
    pd.DataFrame(xgb_search.cv_results_).to_csv(RESULTS_DIR / "xgb_randomsearch_results.csv", index=False)
    pd.DataFrame([xgb_search.best_params_]).to_csv(RESULTS_DIR / "xgb_best_params.csv", index=False)
    print(f"  Done in {time.time()-t0:.1f}s | Best CV AUC: {xgb_search.best_score_:.4f} | Params: {xgb_search.best_params_}")

    # =========================================================================
    # 5. FULL CV & TEST EVALUATION FOR ALL 7 MODELS (+ UNPRUNED DT)
    # =========================================================================
    print("\n" + "=" * 72)
    print("ĐÁNH GIÁ ĐẦY ĐỦ 7 MÔ HÌNH + DECISION TREE KHÔNG CẮT TỈA")
    print("=" * 72)

    all_models = {
        "Logistic Regression": joblib.load(MODELS_DIR / "best_lr.joblib"),
        "k-NN": joblib.load(MODELS_DIR / "best_knn.joblib"),
        "Linear SVM": joblib.load(MODELS_DIR / "best_svm_linear.joblib"),
        "RBF SVM": joblib.load(MODELS_DIR / "best_svm_rbf.joblib"),
        "Decision Tree (Tuned)": best_dt,
        "Random Forest": best_rf,
        "XGBoost": best_xgb,
    }

    summary_rows = []
    for name, pipe in all_models.items():
        cv_res = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=["roc_auc", "recall", "f1", "precision", "accuracy"],
            return_train_score=True, n_jobs=-1,
        )
        y_pred_test = pipe.predict(X_test)
        y_prob_test = pipe.predict_proba(X_test)[:, 1]
        y_prob_train = pipe.predict_proba(X_train)[:, 1]
        t_met = eval_metrics(y_test, y_pred_test, y_prob_test)
        train_auc_full = float(roc_auc_score(y_train, y_prob_train))
        cv_train_auc = float(cv_res["train_roc_auc"].mean())
        cv_val_auc = float(cv_res["test_roc_auc"].mean())

        summary_rows.append({
            "Model": name,
            "CV_Train_ROC_AUC": cv_train_auc,
            "CV_ROC_AUC_Mean": cv_val_auc,
            "CV_ROC_AUC_Std": float(cv_res["test_roc_auc"].std()),
            "Overfit_Gap_CV": cv_train_auc - cv_val_auc,
            "Train_Full_ROC_AUC": train_auc_full,
            "Test_ROC_AUC": t_met["ROC-AUC"],
            "Overfit_Gap_Test": train_auc_full - t_met["ROC-AUC"],
            "CV_Recall_Mean": float(cv_res["test_recall"].mean()),
            "CV_Recall_Std": float(cv_res["test_recall"].std()),
            "Test_Recall": t_met["Recall"],
            "CV_F1_Mean": float(cv_res["test_f1"].mean()),
            "CV_F1_Std": float(cv_res["test_f1"].std()),
            "Test_F1": t_met["F1-Score"],
            "CV_Precision_Mean": float(cv_res["test_precision"].mean()),
            "CV_Precision_Std": float(cv_res["test_precision"].std()),
            "Test_Precision": t_met["Precision"],
            "CV_Accuracy_Mean": float(cv_res["test_accuracy"].mean()),
            "CV_Accuracy_Std": float(cv_res["test_accuracy"].std()),
            "Test_Accuracy": t_met["Accuracy"],
        })

    all_df = pd.DataFrame(summary_rows)
    all_df.to_csv(RESULTS_DIR / "all_models_comparison.csv", index=False)

    # Tree & Ensemble comparison table (with Unpruned DT)
    tree_comparison_models = {
        "Decision Tree (Unpruned)": dt_unpruned_pipe,
        "Decision Tree (Tuned)": best_dt,
        "Random Forest": best_rf,
        "XGBoost": best_xgb,
    }
    tree_rows = []
    for name, pipe in tree_comparison_models.items():
        cv_res = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=["roc_auc", "recall", "f1", "precision", "accuracy"],
            return_train_score=True, n_jobs=-1,
        )
        y_pred_test = pipe.predict(X_test)
        y_prob_test = pipe.predict_proba(X_test)[:, 1]
        y_prob_train = pipe.predict_proba(X_train)[:, 1]
        t_met = eval_metrics(y_test, y_pred_test, y_prob_test)
        train_auc_full = float(roc_auc_score(y_train, y_prob_train))
        cv_train_auc = float(cv_res["train_roc_auc"].mean())
        cv_val_auc = float(cv_res["test_roc_auc"].mean())
        tree_rows.append({
            "Model": name,
            "CV_Train_ROC_AUC": cv_train_auc,
            "CV_ROC_AUC_Mean": cv_val_auc,
            "CV_ROC_AUC_Std": float(cv_res["test_roc_auc"].std()),
            "Overfit_Gap_CV": cv_train_auc - cv_val_auc,
            "Test_ROC_AUC": t_met["ROC-AUC"],
            "Overfit_Gap_Test": train_auc_full - t_met["ROC-AUC"],
            "CV_Recall_Mean": float(cv_res["test_recall"].mean()),
            "Test_Recall": t_met["Recall"],
            "CV_F1_Mean": float(cv_res["test_f1"].mean()),
            "Test_F1": t_met["F1-Score"],
            "Test_Precision": t_met["Precision"],
            "Test_Accuracy": t_met["Accuracy"],
        })
    tree_df = pd.DataFrame(tree_rows)
    tree_df.to_csv(RESULTS_DIR / "tree_ensemble_comparison.csv", index=False)

    print("\n--- TỔNG HỢP 7 MÔ HÌNH ---")
    print(all_df[["Model", "CV_Train_ROC_AUC", "CV_ROC_AUC_Mean", "Overfit_Gap_CV", "Test_ROC_AUC", "Test_Recall", "Test_F1", "Test_Precision", "Test_Accuracy"]].round(4).to_string(index=False))

    print("\n--- SO SÁNH OVERFITTING NHÓM TREE & ENSEMBLE ---")
    print(tree_df[["Model", "CV_Train_ROC_AUC", "CV_ROC_AUC_Mean", "Overfit_Gap_CV", "Test_ROC_AUC", "Overfit_Gap_Test", "Test_Recall", "Test_F1"]].round(4).to_string(index=False))

    # =========================================================================
    # 6. SELECT & EXPORT best_model.joblib
    # =========================================================================
    # Select best overall model by CV ROC-AUC (with high CV Recall as tie-breaker, zero test leakage)
    best_row = all_df.sort_values(by=["CV_ROC_AUC_Mean", "CV_Recall_Mean"], ascending=False).iloc[0]
    best_model_name = best_row["Model"]
    best_model = all_models[best_model_name]
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    print(f"\n[EXPORT] Best overall model selected: {best_model_name} (CV ROC-AUC={best_row['CV_ROC_AUC_Mean']:.4f}, Test ROC-AUC={best_row['Test_ROC_AUC']:.4f}, Test Recall={best_row['Test_Recall']:.4f})")
    print(f"Saved: {MODELS_DIR / 'best_model.joblib'}")

    # =========================================================================
    # 7. TRỰC QUAN HÓA NHÓM CÂY & TẬP HỢP (OVERFITTING, LEARNING CURVES, ROC, CONFUSION MATRICES)
    # =========================================================================
    # 7.1 Overfitting Comparison Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    models_tree_names = tree_df["Model"].tolist()
    x = np.arange(len(models_tree_names))
    w = 0.26
    axes[0].bar(x - w, tree_df["CV_Train_ROC_AUC"], width=w, label="Train ROC-AUC (CV)", color="#2b5c8f")
    axes[0].bar(x, tree_df["CV_ROC_AUC_Mean"], width=w, label="Validation ROC-AUC (5-Fold CV)", color="#5cb85c")
    axes[0].bar(x + w, tree_df["Test_ROC_AUC"], width=w, label="Holdout Test ROC-AUC", color="#f0ad4e")
    for idx_b, row_b in tree_df.iterrows():
        axes[0].text(idx_b - w, row_b["CV_Train_ROC_AUC"] + 0.01, f"{row_b['CV_Train_ROC_AUC']:.3f}", ha="center", fontsize=8)
        axes[0].text(idx_b, row_b["CV_ROC_AUC_Mean"] + 0.01, f"{row_b['CV_ROC_AUC_Mean']:.3f}", ha="center", fontsize=8)
        axes[0].text(idx_b + w, row_b["Test_ROC_AUC"] + 0.01, f"{row_b['Test_ROC_AUC']:.3f}", ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["DT\n(Unpruned)", "DT\n(Tuned)", "Random\nForest", "XGBoost"], fontsize=9.5)
    axes[0].set_ylim(0.4, 1.09)
    axes[0].set_ylabel("ROC-AUC Score")
    axes[0].set_title("Hiệu năng Train vs CV vs Test (Nhóm Tree & Ensemble)")
    axes[0].legend(loc="upper right", fontsize=8.5)

    gap_colors = ["#d9534f", "#f0ad4e", "#5bc0de", "#5cb85c"]
    bars_gap = axes[1].bar(["DT\n(Unpruned)", "DT\n(Tuned)", "Random\nForest", "XGBoost"],
                           tree_df["Overfit_Gap_CV"], color=gap_colors, width=0.55)
    for b, g in zip(bars_gap, tree_df["Overfit_Gap_CV"]):
        axes[1].text(b.get_x() + b.get_width() / 2, g + 0.01, f"{g:.4f}", ha="center", fontweight="bold", fontsize=9.5)
    axes[1].set_ylim(0, max(tree_df["Overfit_Gap_CV"]) * 1.18)
    axes[1].set_ylabel("Khoảng cách Train - CV ROC-AUC")
    axes[1].set_title("Mức độ Overfitting (Train - Validation Gap)")
    fig.suptitle("So sánh hiệu quả chống Overfitting: Decision Tree đơn lẻ vs Ensemble (RF & XGBoost)", fontsize=13)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "tv3_overfitting_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 7.2 Learning Curves (DT Tuned, Random Forest, XGBoost)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)
    train_sizes = np.linspace(0.1, 1.0, 6)
    for ax, (m_name, est) in zip(axes, [
        ("Decision Tree (Tuned)", best_dt),
        ("Random Forest (Tuned)", best_rf),
        ("XGBoost (Tuned)", best_xgb),
    ]):
        ts_abs, tr_sc, val_sc = learning_curve(
            est, X_train, y_train, cv=cv, scoring="roc_auc",
            train_sizes=train_sizes, n_jobs=-1, shuffle=True, random_state=42
        )
        tr_m, tr_s = tr_sc.mean(axis=1), tr_sc.std(axis=1)
        va_m, va_s = val_sc.mean(axis=1), val_sc.std(axis=1)
        ax.plot(ts_abs, tr_m, "o-", color="#2b5c8f", label=f"Train ({tr_m[-1]:.3f})")
        ax.fill_between(ts_abs, tr_m - tr_s, tr_m + tr_s, alpha=0.15, color="#2b5c8f")
        ax.plot(ts_abs, va_m, "o-", color="#d9534f", label=f"CV ({va_m[-1]:.3f})")
        ax.fill_between(ts_abs, va_m - va_s, va_m + va_s, alpha=0.15, color="#d9534f")
        ax.set_title(m_name, fontsize=11)
        ax.set_xlabel("Số mẫu huấn luyện")
        ax.set_ylabel("ROC-AUC")
        ax.set_ylim(0.50, 0.95)
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Learning Curve nhóm Cây quyết định & Ensemble (5-Fold Stratified CV)", fontsize=13)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "tv3_tree_ensemble_learning_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 7.3 Confusion Matrices for Tree & Ensemble
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=300)
    for ax, (m_name, est) in zip(axes, [
        ("Decision Tree (Tuned)", best_dt),
        ("Random Forest (Tuned)", best_rf),
        ("XGBoost (Tuned)", best_xgb),
    ]):
        cm = confusion_matrix(y_test, est.predict(X_test))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Dự đoán 0", "Dự đoán 1"], yticklabels=["Thực tế 0", "Thực tế 1"])
        rec = recall_score(y_test, est.predict(X_test))
        ax.set_title(f"{m_name}\n(Recall={rec:.3f}, FN={cm[1,0]})", fontsize=10.5)
    fig.suptitle("Confusion Matrix nhóm Cây quyết định & Ensemble (Holdout Test Set)", fontsize=12.5)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "tv3_tree_ensemble_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 7.4 ROC Curve Comparison across ALL 7 Models
    fig, ax = plt.subplots(figsize=(8.5, 6.8), dpi=300)
    palette = ["#2b5c8f", "#9b59b6", "#5bc0de", "#d9534f", "#f0ad4e", "#27ae60", "#1b4f72"]
    linestyles = ["-", ":", "-.", "-", "--", "-", "-"]
    for (name, pipe), col, ls in zip(all_models.items(), palette, linestyles):
        prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc_v = roc_auc_score(y_test, prob)
        lw = 2.6 if name in (best_model_name, "XGBoost", "Random Forest") else 1.8
        ax.plot(fpr, tpr, color=col, linestyle=ls, lw=lw, label=f"{name} (Test AUC = {auc_v:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Random (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    ax.set_title("So sánh đường cong ROC toàn bộ 7 mô hình (Holdout Test Set)", fontsize=12.5)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "tv3_all_models_roc_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # 8. PHÂN TÍCH LỖI CHUYÊN SÂU (FN vs FP) & TỐI ƯU NGƯỠNG SÀNG LỌC
    # =========================================================================
    print("\n" + "=" * 72)
    print("PHÂN TÍCH LỖI CHUYÊN SÂU (ERROR ANALYSIS) & TỐI ƯU NGƯỠNG SÀNG LỌC")
    print("=" * 72)

    # Out-of-fold CV probabilities on X_train (no test leakage for threshold analysis!)
    oof_probs = cross_val_predict(best_model, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    y_test_prob = best_model.predict_proba(X_test)[:, 1]
    # Native operating point of RBF SVM (decision_function >= 0 with class_weight='balanced')
    y_test_pred_default = best_model.predict(X_test)
    eff_thr = round(float(y_test_prob[y_test_pred_default == 1].min()), 4)

    cm_default = confusion_matrix(y_test, y_test_pred_default)
    tn_def, fp_def, fn_def, tp_def = [int(v) for v in cm_default.ravel()]
    print(f"Native predict() ({best_model_name}, eff_prob_thr≈{eff_thr:.4f}) -> TP={tp_def}, FN={fn_def}, FP={fp_def}, TN={tn_def}")

    # Threshold trade-off table on calibrated probabilities (CV out-of-fold & Test)
    thresholds = [0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30]
    thresh_rows = []
    for th in thresholds:
        pred_oof = (oof_probs >= th).astype(int)
        pred_te = (y_test_prob >= th).astype(int)
        cm_te = confusion_matrix(y_test, pred_te)
        tn, fp, fn, tp = [int(v) for v in cm_te.ravel()]
        thresh_rows.append({
            "Threshold": th,
            "CV_Recall": float(recall_score(y_train, pred_oof)),
            "CV_Precision": float(precision_score(y_train, pred_oof, zero_division=0)),
            "CV_F1": float(f1_score(y_train, pred_oof)),
            "Test_TP": tp,
            "Test_FN": fn,
            "Test_FP": fp,
            "Test_TN": tn,
            "Test_Recall": float(recall_score(y_test, pred_te)),
            "Test_Precision": float(precision_score(y_test, pred_te, zero_division=0)),
            "Test_F1": float(f1_score(y_test, pred_te)),
            "Test_Accuracy": float(accuracy_score(y_test, pred_te)),
        })
    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv(RESULTS_DIR / "tv3_threshold_tradeoff.csv", index=False)
    print("\n--- BẢNG ĐÁNH ĐỔI NGƯỠNG XÁC SUẤT HIỆU CHỈNH (FN vs FP) ---")
    print(thresh_df.round(4).to_string(index=False))

    # Clinical Error Profile on Test Set (using native predict() operating point)
    from src.features import create_features
    X_test_fe = create_features(X_test.copy())
    X_test_fe["y_true"] = y_test.values
    X_test_fe["y_pred"] = y_test_pred_default
    X_test_fe["y_prob"] = y_test_prob

    def label_outcome(row):
        if row["y_true"] == 1 and row["y_pred"] == 1:
            return "TP"
        if row["y_true"] == 1 and row["y_pred"] == 0:
            return "FN"
        if row["y_true"] == 0 and row["y_pred"] == 1:
            return "FP"
        return "TN"

    X_test_fe["Outcome"] = X_test_fe.apply(label_outcome, axis=1)
    profile_cols = ["age", "sysBP", "diaBP", "pulse_pressure", "totChol", "glucose", "BMI", "cigsPerDay", "male", "prevalentHyp", "diabetes", "y_prob"]
    outcome_profile = X_test_fe.groupby("Outcome")[profile_cols].mean().loc[["TP", "FN", "FP", "TN"]]
    outcome_profile.to_csv(RESULTS_DIR / "tv3_error_profile_by_outcome.csv")
    print("\n--- HỒ SƠ LÂM SÀNG TRUNG BÌNH THEO NHÓM LỖI (Test set, native predict()) ---")
    print(outcome_profile.round(3).to_string())

    # Plot 8.1: Error Analysis Figure (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=300)
    sns.heatmap(cm_default, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["Dự đoán 0 (Âm)", "Dự đoán 1 (Dương)"],
                yticklabels=["Thực tế 0 (Không CHD)", "Thực tế 1 (Có CHD)"])
    axes[0].set_title(f"Confusion Matrix ({best_model_name})\nTP={tp_def}, FN={fn_def} (bỏ sót), FP={fp_def}, TN={tn_def}", fontsize=10.5)

    sns.kdeplot(y_test_prob[y_test == 0], fill=True, alpha=0.35, color="#2b5c8f", label="Thực tế 0 (Không CHD)", ax=axes[1])
    sns.kdeplot(y_test_prob[y_test == 1], fill=True, alpha=0.35, color="#d9534f", label="Thực tế 1 (Có CHD)", ax=axes[1])
    axes[1].axvline(eff_thr, color="black", linestyle="--", lw=1.5, label=f"Ngưỡng mặc định ≈ {eff_thr:.2f}")
    axes[1].axvline(0.10, color="#27ae60", linestyle=":", lw=1.8, label="Ngưỡng sàng lọc = 0.10")
    axes[1].set_title("Phân phối xác suất Platt-calibrated theo nhãn thực", fontsize=10.5)
    axes[1].set_xlabel("Xác suất hiệu chỉnh P(TenYearCHD = 1)")
    axes[1].set_ylabel("Mật độ")
    axes[1].legend(fontsize=8.5)

    # Normalized z-score profile of clinical risk factors across TP, FN, FP, TN
    key_clinical = ["age", "sysBP", "pulse_pressure", "totChol", "glucose", "cigsPerDay"]
    z_df = (X_test_fe[key_clinical] - X_test_fe[key_clinical].mean()) / X_test_fe[key_clinical].std()
    z_df["Outcome"] = X_test_fe["Outcome"]
    z_means = z_df.groupby("Outcome")[key_clinical].mean().loc[["TP", "FN", "FP", "TN"]]
    sns.heatmap(z_means, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[2], cbar_kws={"label": "Z-score"})
    axes[2].set_title("Hồ sơ lâm sàng chuẩn hóa (Z-score)\ncủa TP / FN / FP / TN", fontsize=10.5)
    axes[2].set_xlabel("")
    axes[2].set_ylabel("")
    axes[2].set_xticklabels(["Tuổi", "sysBP", "PulseP", "Chol", "Glucose", "Thuốc/ngày"], rotation=25)
    fig.suptitle(f"Phân tích lỗi chuyên sâu (Error Analysis: FN vs FP) - {best_model_name}", fontsize=13)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "tv3_error_analysis_fn_fp.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Plot 8.2: Threshold Trade-off FN vs FP (calibrated probability sweep)
    ths_fine = np.linspace(0.06, 0.35, 30)
    fns, fps, recs, precs, f1s = [], [], [], [], []
    for th in ths_fine:
        pr = (y_test_prob >= th).astype(int)
        cm_t = confusion_matrix(y_test, pr)
        fns.append(cm_t[1, 0])
        fps.append(cm_t[0, 1])
        recs.append(recall_score(y_test, pr))
        precs.append(precision_score(y_test, pr, zero_division=0))
        f1s.append(f1_score(y_test, pr))

    fn_at_010 = int(thresh_df.loc[thresh_df["Threshold"] == 0.10, "Test_FN"].values[0])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300)
    axes[0].plot(ths_fine, fns, "o-", markersize=3.5, color="#d9534f", lw=2, label="False Negative (Bỏ sót bệnh - Nguy hiểm)")
    axes[0].plot(ths_fine, fps, "s-", markersize=3.5, color="#f0ad4e", lw=2, label="False Positive (Báo động giả)")
    axes[0].axvline(eff_thr, color="black", linestyle="--", lw=1.2, label=f"Mặc định predict() ≈ {eff_thr:.2f} (FN={fn_def})")
    axes[0].axvline(0.10, color="#27ae60", linestyle=":", lw=1.6, label=f"Ngưỡng nhạy 0.10 (FN={fn_at_010})")
    axes[0].set_xlabel("Ngưỡng xác suất hiệu chỉnh P(TenYearCHD = 1)")
    axes[0].set_ylabel("Số ca lỗi trên tập Test (n=848)")
    axes[0].set_title("Đánh đổi giữa False Negative và False Positive")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(ths_fine, recs, "o-", markersize=3.5, color="#d9534f", lw=2, label="Recall (Sensitivity)")
    axes[1].plot(ths_fine, precs, "s-", markersize=3.5, color="#2b5c8f", lw=2, label="Precision")
    axes[1].plot(ths_fine, f1s, "^-", markersize=3.5, color="#5cb85c", lw=2, label="F1-Score")
    axes[1].axvline(eff_thr, color="black", linestyle="--", lw=1.2)
    axes[1].axvline(0.10, color="#27ae60", linestyle=":", lw=1.6)
    axes[1].set_xlabel("Ngưỡng xác suất hiệu chỉnh P(TenYearCHD = 1)")
    axes[1].set_ylabel("Giá trị chỉ số")
    axes[1].set_title("Recall / Precision / F1 theo Ngưỡng xác suất")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)
    fig.suptitle(f"Tối ưu ngưỡng sàng lọc y tế nhằm giảm False Negative ({best_model_name})", fontsize=12.5)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "tv3_threshold_fn_fp_tradeoff.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # 9. PHÂN TÍCH ĐỘ QUAN TRỌNG ĐẶC TRƯNG & SHAP
    # =========================================================================
    print("\n" + "=" * 72)
    print("PHÂN TÍCH FEATURE IMPORTANCE & SHAP")
    print("=" * 72)

    # 9.1 Permutation Importance on best_model (RBF SVM) & XGBoost
    perm_best = permutation_importance(
        best_model, X_test, y_test, scoring="roc_auc", n_repeats=15, random_state=42, n_jobs=-1
    )
    # Note: permutation_importance on raw X_test gives importance per raw 15 columns!
    raw_cols = list(X_test.columns)
    perm_df = pd.DataFrame({
        "Feature": raw_cols,
        "Importance_Mean": perm_best.importances_mean,
        "Importance_Std": perm_best.importances_std,
    }).sort_values("Importance_Mean", ascending=False)
    perm_df.to_csv(RESULTS_DIR / "tv3_permutation_importance_best_model.csv", index=False)

    # 9.2 Built-in Feature Importance (XGBoost & Random Forest on 18 engineered features)
    xgb_prep = best_xgb.named_steps["preprocessor"]
    xgb_clf = best_xgb.named_steps["classifier"]
    rf_clf = best_rf.named_steps["classifier"]

    X_train_proc = xgb_prep.transform(X_train)
    X_test_proc = xgb_prep.transform(X_test)
    X_test_proc_df = pd.DataFrame(X_test_proc, columns=feature_names)

    imp_df = pd.DataFrame({
        "Feature": feature_names,
        "XGBoost_Importance": xgb_clf.feature_importances_,
        "RandomForest_Importance": rf_clf.feature_importances_,
    }).sort_values("XGBoost_Importance", ascending=False)
    imp_df.to_csv(RESULTS_DIR / "tv3_tree_feature_importance.csv", index=False)

    # Plot 9.1: Feature Importance Comparison (Permutation on Best Model vs XGBoost MDI)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    top_perm = perm_df.head(12).iloc[::-1]
    axes[0].barh(top_perm["Feature"], top_perm["Importance_Mean"], xerr=top_perm["Importance_Std"],
                 color="#2b5c8f", alpha=0.88, capsize=3)
    axes[0].set_title(f"Permutation Importance - {best_model_name}\n(Suy giảm Test ROC-AUC khi xáo trộn đặc trưng)", fontsize=10.5)
    axes[0].set_xlabel("Mức giảm ROC-AUC trung bình")

    top_xgb_imp = imp_df.sort_values("XGBoost_Importance", ascending=False).head(12).iloc[::-1]
    axes[1].barh(top_xgb_imp["Feature"], top_xgb_imp["XGBoost_Importance"], color="#27ae60", alpha=0.88)
    axes[1].set_title("Feature Importance - XGBoost (Gain)\n(Gồm 15 biến gốc và 3 đặc trưng mới)", fontsize=10.5)
    axes[1].set_xlabel("Độ quan trọng (Gain normalized)")
    fig.suptitle("So sánh mức độ quan trọng của các đặc trưng lâm sàng", fontsize=13)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "tv3_feature_importance_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 9.3 Tính TreeSHAP chính xác cho XGBoost thông qua pred_contribs=True trên Booster gốc
    dtest = xgb.DMatrix(X_test_proc, feature_names=feature_names)
    contribs = xgb_clf.get_booster().predict(dtest, pred_contribs=True)
    shap_vals_xgb = contribs[:, :-1]
    base_val_xgb = contribs[:, -1]
    shap_exp_xgb = shap.Explanation(
        values=shap_vals_xgb,
        base_values=base_val_xgb,
        data=X_test_proc,
        feature_names=feature_names,
    )

    # Beeswarm plot for XGBoost
    plt.figure(figsize=(10.5, 7.2), dpi=300)
    shap.plots.beeswarm(shap_exp_xgb, max_display=15, show=False)
    plt.title("SHAP Summary Plot (Beeswarm) - XGBoost trên tập Test (n=848)", fontsize=12.5, pad=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "tv3_shap_summary_beeswarm.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 9.4 KernelSHAP for best_model (RBF SVM) on 150 stratified test samples
    print("Computing KernelSHAP for best_model (RBF SVM) on 150 test samples...")
    best_prep = best_model.named_steps["preprocessor"]
    best_clf = best_model.named_steps["classifier"]
    X_train_best_proc = best_prep.transform(X_train)
    X_test_best_proc = best_prep.transform(X_test)
    bg_summary = shap.kmeans(X_train_best_proc, 25)
    # Stratified subsample of 150 test samples for fast, reproducible KernelSHAP
    rng = np.random.RandomState(42)
    idx_pos = np.where(y_test.values == 1)[0]
    idx_neg = np.where(y_test.values == 0)[0]
    sub_idx = np.concatenate([
        rng.choice(idx_pos, size=min(40, len(idx_pos)), replace=False),
        rng.choice(idx_neg, size=110, replace=False),
    ])
    kernel_expl = shap.KernelExplainer(lambda x: best_clf.predict_proba(x)[:, 1], bg_summary)
    shap_vals_svm = kernel_expl.shap_values(X_test_best_proc[sub_idx], nsamples=120)

    mean_abs_xgb = np.abs(shap_vals_xgb).mean(axis=0)
    mean_abs_svm = np.abs(shap_vals_svm).mean(axis=0)
    shap_summary_df = pd.DataFrame({
        "Feature": feature_names,
        "MeanAbsSHAP_XGBoost": mean_abs_xgb,
        "MeanAbsSHAP_RBF_SVM": mean_abs_svm,
    }).sort_values("MeanAbsSHAP_XGBoost", ascending=False)
    shap_summary_df.to_csv(RESULTS_DIR / "tv3_shap_importance_summary.csv", index=False)
    print("\n--- TOP 10 ĐẶC TRƯNG QUAN TRỌNG NHẤT THEO SHAP ---")
    print(shap_summary_df.head(10).round(4).to_string(index=False))

    # Mean |SHAP| comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    top_xgb_s = shap_summary_df.sort_values("MeanAbsSHAP_XGBoost", ascending=False).head(12).iloc[::-1]
    axes[0].barh(top_xgb_s["Feature"], top_xgb_s["MeanAbsSHAP_XGBoost"], color="#1b4f72")
    axes[0].set_title("Mean |SHAP| - XGBoost (TreeSHAP, n=848)", fontsize=11)
    axes[0].set_xlabel("Giá trị |SHAP| trung bình (log-odds)")

    top_svm_s = shap_summary_df.sort_values("MeanAbsSHAP_RBF_SVM", ascending=False).head(12).iloc[::-1]
    axes[1].barh(top_svm_s["Feature"], top_svm_s["MeanAbsSHAP_RBF_SVM"], color="#d9534f")
    axes[1].set_title(f"Mean |SHAP| - {best_model_name} (KernelSHAP, n=150)", fontsize=11)
    axes[1].set_xlabel("Giá trị |SHAP| trung bình (xác suất)")
    fig.suptitle("Xếp hạng yếu tố nguy cơ tim mạch theo giá trị SHAP", fontsize=13)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "tv3_shap_importance_bar.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 9.5 Local SHAP Case Explanations (TP, FN, FP) using XGBoost SHAP
    # Pick 1 representative TP, 1 representative FN, 1 representative FP from best_model predictions
    tp_cands = np.where((y_test.values == 1) & (y_test_pred_default == 1))[0]
    fn_cands = np.where((y_test.values == 1) & (y_test_pred_default == 0))[0]
    fp_cands = np.where((y_test.values == 0) & (y_test_pred_default == 1))[0]

    # Pick highest prob TP, borderline/lowest-prob FN, highest prob FP
    idx_tp = tp_cands[np.argmax(y_test_prob[tp_cands])]
    idx_fn = fn_cands[np.argmin(y_test_prob[fn_cands])]
    idx_fp = fp_cands[np.argmax(y_test_prob[fp_cands])]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=300)
    case_info = []
    for ax, (label_c, c_idx) in zip(axes, [
        ("True Positive (Phát hiện đúng)", idx_tp),
        ("False Negative (Bỏ sót bệnh)", idx_fn),
        ("False Positive (Báo động giả)", idx_fp),
    ]):
        sv = shap_vals_xgb[c_idx]
        order = np.argsort(np.abs(sv))[-8:]
        vals = sv[order]
        fnames = [feature_names[j] for j in order]
        cols_bar = ["#d9534f" if v > 0 else "#2b5c8f" for v in vals]
        ax.barh(fnames, vals, color=cols_bar)
        ax.axvline(0, color="black", lw=0.8)
        raw_row = X_test.iloc[c_idx]
        svm_p = y_test_prob[c_idx]
        xgb_p = best_xgb.predict_proba(X_test.iloc[[c_idx]])[0, 1]
        ax.set_title(
            f"{label_c}\nTest idx={c_idx} | age={int(raw_row['age'])}, sysBP={raw_row['sysBP']:.0f}, "
            f"chol={raw_row['totChol'] if pd.notna(raw_row['totChol']) else -1:.0f}\n"
            f"P_SVM={svm_p:.3f}, P_XGB={xgb_p:.3f}",
            fontsize=9.5,
        )
        ax.set_xlabel("SHAP contribution (log-odds)")
        case_info.append({
            "case": label_c,
            "test_pos_index": int(c_idx),
            "age": float(raw_row["age"]),
            "sysBP": float(raw_row["sysBP"]),
            "diaBP": float(raw_row["diaBP"]),
            "glucose": float(raw_row["glucose"]) if pd.notna(raw_row["glucose"]) else None,
            "svm_prob": float(svm_p),
            "xgb_prob": float(xgb_p),
            "top_shap": {feature_names[j]: float(sv[j]) for j in order[::-1][:5]},
        })
    fig.suptitle("Giải thích cục bộ (Local SHAP) cho 3 ca điển hình: TP, FN và FP", fontsize=13)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "tv3_shap_waterfall_cases.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Save JSON summary
    summary_payload = {
        "best_model_name": best_model_name,
        "effective_prob_threshold": eff_thr,
        "best_dt_params": dt_grid.best_params_,
        "best_rf_params": rf_search.best_params_,
        "best_xgb_params": xgb_search.best_params_,
        "default_threshold_cm": {"TP": tp_def, "FN": fn_def, "FP": fp_def, "TN": tn_def},
        "case_explanations": case_info,
    }
    with open(RESULTS_DIR / "tv3_experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print("HOÀN TẤT THỰC NGHIỆM ENSEMBLE, ERROR ANALYSIS & SHAP! ĐÃ LƯU MODELS, CSV, JSON & FIGURES (300 DPI).")
    print("=" * 72)


if __name__ == "__main__":
    main()
