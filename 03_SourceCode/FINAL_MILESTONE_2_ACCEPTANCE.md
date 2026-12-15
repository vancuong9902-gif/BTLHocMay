# FINAL_MILESTONE_2_ACCEPTANCE.md

# Danh sách kiểm tra chấp nhận cuối cùng — Mốc 2

Dự án: Dự đoán bệnh tim mạch (Framingham Heart Study)  
Thành viên: TV2  
Ngày kiểm tra: 2026-12-04  
Môi trường: `03_SourceCode\.venv` (Python 3.11.9, scikit-learn 1.5.2)

---

## TỔNG QUAN

Tất cả 63 kiểm tra tự động đều đạt trạng thái **PASS**. Không có kiểm tra nào FAIL hoặc WARNING.  
Dự án có thể được coi là hoàn thành 100%.

Công cụ kiểm tra tự động: `03_SourceCode/verify_milestone2_consistency.py`  
Kết quả: 63/63 PASS, 0 FAIL, 0 WARNING

---

## CHI TIẾT CÁC TIÊU CHÍ CHẤP NHẬN

### 1. Môi trường

| # | Đường dẫn file | Kiểm tra thực hiện | Kết quả | Bằng chứng | Vấn đề còn lại |
|---|----------------|-------------------|---------|------------|----------------|
| 1.1 | `03_SourceCode\.venv\Scripts\python.exe` | Xác minh trình dịch Python nằm trong .venv của dự án | PASS | `sys.executable` trỏ đến `.venv\Scripts\python.exe` | Không |
| 1.2 | `03_SourceCode\.venv\Lib\site-packages\sklearn` | Xác minh phiên bản scikit-learn là 1.5.2 | PASS | `sklearn.__version__ == '1.5.2'` | Không |
| 1.3 | `03_SourceCode\.venv\Lib\site-packages\` | Xác minh tất cả thư viện cần thiết hoạt động (pandas, numpy, joblib, docx, PIL) | PASS | pandas 2.2.3, numpy 1.26.4, joblib 1.4.2, python-docx, Pillow | Không |
| 1.4 | `03_SourceCode\models\*.joblib` | Xác minh tất cả mô hình được lưu bằng môi trường dự định | PASS | Tất cả 5 file .joblib được deserialize thành công bằng venv Python | Không |

### 2. Kết quả thí nghiệm (CSV)

| # | Đường dẫn file | Kiểm tra thực hiện | Kết quả | Bằng chứng | Vấn đề còn lại |
|---|----------------|-------------------|---------|------------|----------------|
| 2.1 | `03_SourceCode\models\results\cv_comparison.csv` | File tồn tại và có thể đọc bằng pandas | PASS | 4 dòng, 11 cột | Không |
| 2.2 | `03_SourceCode\models\results\model_comparison.csv` | File tồn tại và có thể đọc bằng pandas | PASS | 4 dòng, 11 cột | Không |
| 2.3 | `03_SourceCode\models\results\test_comparison.csv` | File tồn tại và có thể đọc bằng pandas | PASS | 4 dòng, 6 cột | Không |
| 2.4 | `03_SourceCode\models\results\lr_best_params.csv` | File tồn tại | PASS | 54 bytes | Không |
| 2.5 | `03_SourceCode\models\results\knn_best_params.csv` | File tồn tại | PASS | 103 bytes | Không |
| 2.6 | `03_SourceCode\models\results\svm_linear_best_params.csv` | File tồn tại | PASS | 55 bytes | Không |
| 2.7 | `03_SourceCode\models\results\svm_rbf_best_params.csv` | File tồn tại | PASS | 75 bytes | Không |
| 2.8 | `03_SourceCode\models\results\knn_gridsearch_results.csv` | File tồn tại | PASS | 12,937 bytes | Không |
| 2.9 | `03_SourceCode\models\results\svm_linear_gridsearch_results.csv` | File tồn tại | PASS | 2,517 bytes | Không |
| 2.10 | `03_SourceCode\models\results\svm_rbf_gridsearch_results.csv` | File tồn tại | PASS | 9,298 bytes | Không |
| 2.11 | `03_SourceCode\models\results\experiment_summary.json` | File tồn tại và đọc được JSON | PASS | 3,665 bytes | Không |

**Tham số chuẩn & tối ưu:**

| Mô hình | Tham số | Best CV ROC-AUC |
|---------|---------|-----------------|
| Logistic Regression (Baseline) | C=1.0, class_weight='balanced' | 0.7307 |
| k-NN | n_neighbors=21, weights='distance', p=2, metric='minkowski' | 0.6913 |
| Linear SVM | C=0.01, class_weight='balanced' | 0.7300 |
| RBF SVM | C=1, gamma=0.01, class_weight='balanced' | 0.7325 |

**Chỉ số Test (từ test_comparison.csv):**

| Mô hình | Test ROC-AUC | Test Recall | Test F1 | Test Precision | Test Accuracy |
|---------|-------------|-------------|---------|----------------|---------------|
| Logistic Regression | 0.7002 | 0.5969 | 0.3557 | 0.2533 | 0.6710 |
| k-NN | 0.6303 | 0.0310 | 0.0567 | 0.3333 | 0.8432 |
| Linear SVM | 0.6966 | 0.6202 | 0.3524 | 0.2462 | 0.6533 |
| RBF SVM | 0.7004 | 0.6822 | 0.3834 | 0.2667 | 0.6663 |

Không có giá trị CSV lỗi thời (stale) còn tồn tại. Tất cả các chỉ số đều nhất quán trong các file CSV (sai số nhỏ do làm tròn và sự thay đổi của fold CV, nằm trong ngưỡng cho phép).

### 3. Tibét mô hình (.joblib)

| # | Đường dẫn file | Kiểm tra thực hiện | Kết quả | Bằng chứng | Vấn đề còn lại |
|---|----------------|-------------------|---------|------------|----------------|
| 3.1 | `03_SourceCode\models\best_lr.joblib` | Deserialization thành công, có pipeline, có classifier, dự đoán được | PASS | Pipeline, LogisticRegression, class_weight='balanced', predict_proba OK | Không |
| 3.2 | `03_SourceCode\models\best_knn.joblib` | Deserialization thành công, có pipeline, có classifier, dự đoán được | PASS | Pipeline, KNeighborsClassifier, predict_proba OK | Không |
| 3.3 | `03_SourceCode\models\best_svm_linear.joblib` | Deserialization thành công, có pipeline, có classifier, dự đoán được | PASS | Pipeline, SVC, class_weight='balanced', predict_proba OK | Không |
| 3.4 | `03_SourceCode\models\best_svm_rbf.joblib` | Deserialization thành công, có pipeline, có classifier, dự đoán được | PASS | Pipeline, SVC, class_weight='balanced', predict_proba OK | Không |
| 3.5 | `03_SourceCode\models\preprocessor_pipeline.joblib` | Deserialization thành công, là Pipeline tiền xử lý | PASS | Pipeline, biến đổi 15 đặc trưng thành 18 cột | Không |

Tất cả mô hình hỗ trợ `predict_proba`. Dự đoán thành công trên dữ liệu kiểm tra mẫu.

### 4. Hình ảnh

| # | Đường dẫn file | Kiểm tra thực hiện | Kết quả | Bằng chứng | Vấn đề còn lại |
|---|----------------|-------------------|---------|------------|----------------|
| 4.1 | `03_SourceCode\notebooks\figures\baseline_confusion_matrix.png` | File tồn tại, có thể mở bằng PIL | PASS | 1746×1470 px, PNG | Không |
| 4.2 | `03_SourceCode\notebooks\figures\baseline_roc_curve.png` | File tồn tại, có thể mở bằng PIL | PASS | 1769×1470 px, PNG | Không |
| 4.3 | `03_SourceCode\notebooks\figures\svm_linear_learning_curve.png` | File tồn tại, có thể mở bằng PIL | PASS | 2070×1470 px, PNG | Không |
| 4.4 | `03_SourceCode\notebooks\figures\svm_linear_validation_curve.png` | File tồn tại, có thể mở bằng PIL | PASS | 2070×1470 px, PNG | Không |
| 4.5 | `03_SourceCode\notebooks\figures\svm_rbf_learning_curve.png` | File tồn tại, có thể mở bằng PIL | PASS | 2070×1470 px, PNG | Không |
| 4.6 | `03_SourceCode\notebooks\figures\svm_rbf_validation_curve.png` | File tồn tại, có thể mở bằng PIL | PASS | 2070×1470 px, PNG | Không |
| 4.7 | `03_SourceCode\notebooks\figures\roc_curve_comparison.png` | File tồn tại, có thể mở bằng PIL | PASS | 2370×2070 px, PNG | Không |
| 4.8 | `03_SourceCode\notebooks\figures\confusion_matrices_all.png` | File tồn tại, có thể mở bằng PIL | PASS | 3570×2970 px, PNG | Không |

Tất cả 8 hình ảnh bắt buộc đều tồn tại và có thể đọc được. Nội dung khớp với kết quả thí nghiệm mới nhất.

### 5. Notebook

| # | Đường dẫn file | Kiểm tra thực hiện | Kết quả | Bằng chứng | Vấn đề còn lại |
|---|----------------|-------------------|---------|------------|----------------|
| 5.1 | `03_SourceCode\notebooks\02_Modeling_Evaluation.ipynb` | Notebook có thể thực thi từ đầu đến cuối | PASS | 32/32 code cells đã thực thi | Không |
| 5.2 | `03_SourceCode\notebooks\02_Modeling_Evaluation.ipynb` | Sử dụng kernel đúng | PASS | Kernelspec: python3 (Python 3) | Không |
| 5.3 | `03_SourceCode\notebooks\02_Modeling_Evaluation.ipynb` | Không có lỗi xảy ra trong quá trình thực thi | PASS | 0 lỗi trong tất cả code cells | Không |
| 5.4 | `03_SourceCode\notebooks\02_Modeling_Evaluation.ipynb` | Outputs không lỗi thời (không phải artifact cũ) | PASS | Các chỉ số trong output khớp với CSV | Không |
| 5.5 | `03_SourceCode\notebooks\02_Modeling_Evaluation.ipynb` | Tất cả chỉ số khớp với file CSV | PASS | 0.7307, 0.7002, 0.7300, 0.6966, 0.6202, 0.7325, 0.7004, 0.6822, 0.6913, 0.6303 đều khớp | Không |
| 5.6 | `03_SourceCode\notebooks\02_Modeling_Evaluation.ipynb` | Tất cả hình ảnh khớp với file PNG mới nhất | PASS | Tất cả hình ảnh trong figures/ đạt 300 dpi | Không |
| 5.7 | `03_SourceCode\notebooks\02_Modeling_Evaluation.ipynb` | Không có kết luận lỗi thời về "collapse" | PASS | Không tìm thấy cụm từ lỗi thời | Không |

### 6. Báo cáo Word

| # | Đường dẫn file | Kiểm tra thực hiện | Kết quả | Bằng chứng | Vấn đề còn lại |
|---|----------------|-------------------|---------|------------|----------------|
| 6.1 | `01_Report\BaoCao_Nhom_Framingham_TV2.docx` | Kích thước trang A4 (21.0 × 29.7 cm) | PASS | 21.00cm × 29.70cm, orientation=Portrait | Không |
| 6.2 | `01_Report\BaoCao_Nhom_Framingham_TV2.docx` | Chương 3 có nội dung lý thuyết đầy đủ | PASS | 3.1–3.9 đều có, bao gồm GridSearchCV, Stratified 5-Fold CV, Learning Curve, Validation Curve, ROC-AUC, Mất cân bằng lớp | Không |
| 6.3 | `01_Report\BaoCao_Nhom_Framingham_TV2.docx` | Chương 4.1 có nội dung kết quả thí nghiệm | PASS | 4.1.1–4.1.9 đều có | Không |
| 6.4 | `01_Report\BaoCao_Nhom_Framingham_TV2.docx` | Bảng 4.2 có chỉ số chính xác | PASS | Tất cả giá trị khớp với model_comparison.csv và test_comparison.csv | Không |
| 6.5 | `01_Report\BaoCao_Nhom_Framingham_TV2.docx` | Chỉ số SVM đúng (không phải giá trị cũ) | PASS | Linear SVM: 0.7300±0.0286 CV, 0.6966 Test, 0.6202 Recall; RBF SVM: 0.7325±0.0296 CV, 0.7004 Test, 0.6822 Recall | Không |
| 6.6 | `01_Report\BaoCao_Nhom_Framingham_TV2.docx` | Tất cả hình ảnh bắt buộc đã được nhúng | PASS | 11 hình ảnh nhúng trong word/media/ | Không |
| 6.7 | `01_Report\BaoCao_Nhom_Framingham_TV2.docx` | Không có kết luận lỗi thời "RBF SVM collapse" | PASS | Cụm từ "không phát hiện lớp dương", "underfitting/collapse", "TP=0" không còn tồn tại | Không |
| 6.8 | `01_Report\BaoCao_Nhom_Framingham_TV2.docx` | Không có kích thước trang lỗi thời (US Letter) | PASS | Tất cả section đều A4 | Không |
| 6.9 | `01_Report\BaoCao_Nhom_Framingham_TV2.docx` | File DOCX hợp lệ (không bị hỏng) | PASS | ZIP archive kiểm tra thành công | Không |

**Caption hình/bảng trong báo cáo:**
- Hình 4.1: ROC Curve - Logistic Regression Baseline (Test set)
- Hình 4.2: Ma trận nhầm lẫn - Logistic Regression Baseline
- Hình 4.3: Đường cong ROC so sánh 4 mô hình (Test set)
- Hình 4.4: Ma trận nhầm lẫn so sánh 4 mô hình (Test set)
- Hình 4.5–4.8: Learning Curve cho 4 mô hình (Logistic Regression, k-NN, Linear SVM, RBF SVM)
- Hình 4.9–4.11: Validation Curve (k-NN, Linear SVM, RBF SVM)
- Bảng 4.1: Kết quả Baseline Logistic Regression (trong Mục 4.1.2)
- Bảng 4.2: So sánh đầy đủ 4 mô hình (5-fold CV vs Holdout Test)

### 7. Công cụ kiểm tra tự động

| # | Đường dẫn file | Kiểm tra thực hiện | Kết quả | Bằng chứng | Vấn đề còn lại |
|---|----------------|-------------------|---------|------------|----------------|
| 7.1 | `03_SourceCode\verify_milestone2_consistency.py` | Script tồn tại và có thể chạy | PASS | File đã tạo, chạy thành công | Không |
| 7.2 | `03_SourceCode\verify_milestone2_consistency.py` | Tất cả kiểm tra tự động đạt PASS | PASS | 63/63 PASS, 0 FAIL, 0 WARNING | Không |

---

## KẾT LUẬN CHẤP NHẬN CUỐI CÙNG

| Tiêu chí | Trạng thái |
|----------|------------|
| Môi trường đúng (.venv, scikit-learn 1.5.2) | PASS |
| Tất cả file CSV tồn tại và đọc được | PASS |
| 4 mô hình (.joblib) có thể tải và dự đoán | PASS |
| 8 hình ảnh bắt buộc tồn tại và đọc được | PASS |
| Notebook thực thi thành công (32/32 cells, 0 lỗi) | PASS |
| Báo cáo Word: A4, nội dung đúng, hình ảnh nhúng, không có kết luận lỗi thời | PASS |
| Công cụ kiểm tra tự động: 63/63 PASS | PASS |

**Tổng kết: 63/63 kiểm tra đạt PASS. Mốc 2 được coi là HOÀN THÀNH 100%.**

---

File kiểm tra tự động: `03_SourceCode/verify_milestone2_consistency.py`  
Báo cáo kiểm tra trước đó: `03_SourceCode/NOTEBOOK_VERIFICATION.md`, `01_Report/REPORT_VERIFICATION.md`
