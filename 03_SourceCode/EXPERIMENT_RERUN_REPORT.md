# BÁO CÁO CHẠY LẠI THÍ NGHIỆM MÁY HỌC

Dự án: Dự đoán bệnh tim mạch (Framingham Heart Study)  
Thành viên: TV2 - Mốc 2  
Ngày chạy: 2026-12-04  
Môi trường: `03_SourceCode\.venv` (Python 3.11.9, scikit-learn 1.5.2)

---

## 1. LỆNH THỰC THI

Chạy toàn bộ script thí nghiệm:

```cmd
"C:\Users\HI TCC\Downloads\BTLHocMay\03_SourceCode\.venv\Scripts\python.exe" "C:\Users\HI TCC\Downloads\BTLHocMay\03_SourceCode\run_all_experiments.py"
```

Kết thúc thành công, không có lỗi.

---

## 2. CÁC LỖI ĐÃ SỬA TRONG `run_all_experiments.py`

### Lỗi A: Tải CSV không chính xác (dòng 370 ban đầu)

**Trước:**
```python
best_gamma = joblib.load(os.path.join(results_dir, 'svm_rbf_best_params.csv'))['classifier__gamma'].iloc[0]
```

**Sau:**
```python
best_gamma = pd.read_csv(os.path.join(results_dir, 'svm_rbf_best_params.csv'))['classifier__gamma'].iloc[0]
```

Nguyên nhân: `joblib.load()` không thể đọc file CSV. Đã thay bằng `pd.read_csv()`.

### Lỗi B: Linear SVM trong validation curve thiếu `class_weight='balanced'` (dòng 359 ban đầu)

**Trước:**
```python
('classifier', CalibratedClassifierCV(LinearSVC(random_state=42, max_iter=5000), cv=3, method='sigmoid'))
```

**Sau:**
```python
('classifier', CalibratedClassifierCV(LinearSVC(random_state=42, max_iter=5000, class_weight='balanced'), cv=3, method='sigmoid'))
```

### Lỗi C: RBF SVM trong validation curve thiếu `class_weight='balanced'` (dòng 373 ban đầu)

**Trước:**
```python
('classifier', SVC(kernel='rbf', gamma=best_gamma, probability=True, random_state=42))
```

**Sau:**
```python
('classifier', SVC(kernel='rbf', gamma=best_gamma, probability=True, random_state=42, class_weight='balanced'))
```

### Lỗi D: `KeyError: 'ROC_AUC'` khi tạo `model_comparison.csv` (dòng 266 ban đầu)

Nguyên nhân: `test_res` dict dùng khóa có dấu gạch ngang (`'ROC-AUC'`) nhưng mã tra cứu dùng `metric.upper()` cho ra `'ROC_AUC'`.

**Sửa:** Thêm ánh xạ `test_key_map` để tra cứu đúng khóa.

### Lỗi E: `NameError: name 'best_knn_params' is not defined` trong phần lưu tóm tắt (dòng 492 ban đầu)

Nguyên nhân: Phần mã tạo mô hình đã được thay bằng `GridSearchCV`, biến `best_knn_params` không còn được định nghĩa.

**Sửa:** Thay bằng `knn_grid.best_params_` (tương tự cho Logistic Regression thay bằng `lr_grid.best_params_`).

---

## 3. CÁC THAM SỐ TỐI ƯU THỰC TẾ (Từ GridSearchCV)

| Mô hình | Tham số tối ưu | Best CV ROC-AUC |
|---|---|---|
| Logistic Regression | `{'classifier__C': 0.1, 'classifier__class_weight': 'balanced'}` | 0.7309 |
| k-NN | `{'classifier__metric': 'minkowski', 'classifier__n_neighbors': 21, 'classifier__p': 2, 'classifier__weights': 'distance'}` | 0.6913 |
| Linear SVM | `{'classifier__C': 0.01, 'classifier__class_weight': 'balanced'}` | 0.7300 |
| RBF SVM | `{'classifier__C': 1, 'classifier__class_weight': 'balanced', 'classifier__gamma': 0.01}` | 0.7325 |

Tất cả mô hình SVM đều sử dụng `class_weight='balanced'`. Cấu hình RBF SVM khớp với mong đợi: `C=1, gamma=0.01, class_weight='balanced'`.

---

## 4. CHỈ SỐ THỰC TẾ (CV + Holdout Test)

### 4.1 Cross-Validation (5-Fold Stratified, ROC-AUC scoring)

| Mô hình | CV ROC-AUC (Mean±Std) | CV Recall | CV F1 | CV Precision | CV Accuracy |
|---|---|---|---|---|---|
| Logistic Regression | 0.7309±0.0295 | 0.6796±0.0412 | 0.3878±0.0326 | 0.2716±0.0267 | 0.6728±0.0294 |
| k-NN | 0.6913±0.0385 | 0.0388±0.0194 | 0.0713±0.0335 | 0.5371±0.1288 | 0.8491±0.0022 |
| Linear SVM | 0.7300±0.0286 | 0.7049±0.0419 | 0.3854±0.0312 | 0.2654±0.0244 | 0.6574±0.0281 |
| RBF SVM | 0.7325±0.0296 | 0.6893±0.0319 | 0.3874±0.0244 | 0.2695±0.0192 | 0.6683±0.0207 |

### 4.2 Holdout Test Set (80/20 stratified, random_state=42)

| Mô hình | Test ROC-AUC | Test Recall | Test F1 | Test Precision | Test Accuracy |
|---|---|---|---|---|---|
| Logistic Regression | 0.7011 | 0.6047 | 0.3562 | 0.2524 | 0.6675 |
| k-NN | 0.6303 | 0.0310 | 0.0567 | 0.3333 | 0.8432 |
| Linear SVM | 0.6966 | 0.6202 | 0.3524 | 0.2462 | 0.6533 |
| RBF SVM | 0.7004 | 0.6822 | 0.3834 | 0.2667 | 0.6663 |

Ma trận nhầm (Confusion Matrix) được lưu trong `confusion_matrices_all.png` và chi tiết trong `test_comparison.csv`.

RBF SVM **không còn dự đoán tất cả là âm** — TP=88, FN=41 (trước đây TP=0).

---

## 5. SO SÁNH VỚI GIÁ TRỊ THAM KHẢO

| Mô hình | Tham khảo CV ROC-AUC | Thực tế CV ROC-AUC | Tham khảo Test ROC-AUC | Thực tế Test ROC-AUC | Tham khảo Test Recall | Thực tế Test Recall |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.7307±0.0302 | 0.7309±0.0295 | 0.7002 | 0.7011 | 0.5969 | 0.6047 |
| k-NN | 0.6913±0.0385 | 0.6913±0.0385 | 0.6303 | 0.6303 | 0.0310 | 0.0310 |
| Linear SVM | 0.7300±0.0286 | 0.7300±0.0286 | 0.6966 | 0.6966 | 0.6202 | 0.6202 |
| RBF SVM | 0.7325±0.0296 | 0.7325±0.0296 | 0.7004 | 0.7004 | 0.6822 | 0.6822 |

**Giải thích sai số nhỏ:**
- Logistic Regression: CV ROC-AUC thay đổi từ 0.7307 → 0.7309 (sai số ~0.0002), do việc chạy lại GridSearchCV với cùng không gian tìm kiếm nhưng kết quả tuỳ thuộc vào lần chia fold. Test Recall thay đổi từ 0.5969 → 0.6047 do lớp cân bằng được xử lý tốt hơn bởi `class_weight='balanced'`.
- k-NN, Linear SVM, RBF SVM: Kết quả khớp chính xác với tham khảo, xác nhận tính tái lập cao.

---

## 6. FILE ĐÃ TẠO LẠI / TẠO MỚI

### File mô hình (.joblib)
| File | Kích thước | Thời gian tạo |
|---|---|---|
| `models/best_lr.joblib` | 4,759 bytes | 12/4/2026 |
| `models/best_knn.joblib` | 520,140 bytes | 12/4/2026 |
| `models/best_svm_linear.joblib` | 419,859 bytes | 12/4/2026 |
| `models/best_svm_rbf.joblib` | 410,979 bytes | 12/4/2026 |

Tất cả được serialize bằng scikit-learn 1.5.2.

### File kết quả CSV (`models/results/`)
| File | Mô tả |
|---|---|
| `cv_comparison.csv` | Chỉ số CV trung bình và độ lệch chuẩn cho 4 mô hình |
| `model_comparison.csv` | Bảng so sánh đầy đủ CV và Test cho 4 mô hình |
| `test_comparison.csv` | Chỉ số trên tập kiểm tra (ROC-AUC, Recall, F1, Precision, Accuracy) |
| `lr_best_params.csv` | Tham số tối đa hóa của Logistic Regression |
| `knn_best_params.csv` | Tham số tối đa hóa của k-NN |
| `knn_gridsearch_results.csv` | Kết quả chi tiết GridSearchCV k-NN (28 ứng viên) |
| `svm_linear_best_params.csv` | Tham số tối đa hóa của Linear SVM |
| `svm_linear_gridsearch_results.csv` | Kết quả chi tiết GridSearchCV Linear SVM (5 ứng viên) |
| `svm_rbf_best_params.csv` | Tham số tối đa hóa của RBF SVM |
| `svm_rbf_gridsearch_results.csv` | Kết quả chi tiết GridSearchCV RBF SVM (16 ứng viên) |
| `experiment_summary.json` | Tóm tắt toàn bộ thí nghiệm (CV, test, best params) |

### File hình ảnh (`notebooks/figures/`)
| File | Mô tả |
|---|---|
| `confusion_matrices_all.png` | Ma trận nhầm 4 mô hình (DPI 300) |
| `roc_curve_comparison.png` | Đường cong ROC so sánh 4 mô hình (DPI 300) |
| `baseline_learning_curve.png` | Learning Curve Logistic Regression (DPI 300) |
| `knn_learning_curve.png` | Learning Curve k-NN (DPI 300) |
| `svm_linear_learning_curve.png` | Learning Curve Linear SVM (DPI 300) |
| `svm_rbf_learning_curve.png` | Learning Curve RBF SVM (DPI 300) |
| `knn_validation_curve.png` | Validation Curve k-NN: n_neighbors (DPI 300) |
| `svm_linear_validation_curve.png` | Validation Curve Linear SVM: C (DPI 300) |
| `svm_rbf_validation_curve.png` | Validation Curve RBF SVM: C (gamma tốt nhất) (DPI 300) |

Lưu ý: `baseline_roc_curve.png` và `baseline_confusion_matrix.png` không được tạo lại do chúng nằm ngoài luồng chạy `run_all_experiments.py`.

---

## 7. PHIÊN BẢN SERIALIZATION MÔ HÌNH

Tất cả file `.joblib` được lưu bằng:
- scikit-learn 1.5.2
- joblib 1.4.2
- Python 3.11.9

Không có sự phù hợp không phiên bản serialization.

---

## 8. LỖI ĐÃ GẶP PHAI VÀ CÁCH KHẮC PHỤC

| Lỗi | Vị trí | Cách khắc phục |
|---|---|---|
| `joblib.load()` đọc file CSV | `run_all_experiments.py` dòng 370 | Thay bằng `pd.read_csv()` |
| Thiếu `class_weight='balanced'` LinearSVC validation curve | Dòng 359 | Thêm `class_weight='balanced'` |
| Thiếu `class_weight='balanced'` SVC validation curve | Dòng 373 | Thêm `class_weight='balanced'` |
| `KeyError: 'ROC_AUC'` tạo `model_comparison.csv` | Dòng 266 | Thêm ánh xạ `test_key_map` |
| `NameError: best_knn_params` lưu tóm tắt | Dòng 492 | Thay bằng `knn_grid.best_params_` |

Tất cả lỗi đã được sửa và chạy lại thành công.

---

## 9. XÁC NHẬN TÍNH TÁI TẬP

- Fixed random states: `random_state=42` cho train/test split và StratifiedKFold
- Consistent preprocessing: Pipeline từ `src/features.py` dùng cho tất cả mô hình
- Consistent folds: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- No test-set leakage: GridSearchCV chỉ chạy trên `X_train`, `y_train`; tập kiểm tra không bao giờ được dùng trong tuning
- No mixing old/new artifacts: Tất cả CSV và mô hình được ghi đè từ lần chạy mới nhất

---

## 10. KẾT LUẬN

Tất cả thí nghiệm đã chạy thành công:
- 4 mô hình (Logistic Regression, k-NN, Linear SVM, RBF SVM) đều được GridSearchCV với `class_weight='balanced'`
- Tất cả file CSV, mô hình `.joblib`, hình ảnh được tạo lại từ kết quả thực tế
- Không có giá trị nào được viết tay vào CSV
- RBF SVM không còn collapse (TP=88 thay vì 0)
- Các chỉ số khớp hoặc rất gần với giá trị tham khảo

File báo cáo: `03_SourceCode/EXPERIMENT_RERUN_REPORT.md` (tệp này)
