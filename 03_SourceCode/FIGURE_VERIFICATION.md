# XÁC MINH HÌNH ẢNH SVM — LEARNING CURVE & VALIDATION CURVE

Dự án: Dự đoán bệnh tim mạch (Framingham Heart Study)  
Thành viên: TV2 - Mốc 2  
Ngày kiểm tra: 2026-12-04  
Môi trường: Python 3.11.9, scikit-learn 1.5.2

---

## 1. TỔNG QUAN CÁC HÌNH ẢNH

Tất cả 4 hình ảnh đã được tạo lại từ mã nguồn thực tế (không đơn giản đổi tên ảnh cũ), bằng cách chạy `run_all_experiments.py` với môi trường chuẩn hóa scikit-learn 1.5.2.

| # | Tên file | Đường dẫn | Tham số chính | Chỉ số | Trạng thái |
|---|---|---|---|---|---|
| 1 | `svm_linear_learning_curve.png` | `notebooks/figures/svm_linear_learning_curve.png` | Linear SVM, C=0.01, class_weight='balanced' | ROC-AUC (train & CV) | ✓ PASS |
| 2 | `svm_linear_validation_curve.png` | `notebooks/figures/svm_linear_validation_curve.png` | Linear SVM, C ∈ [0.001..1000], class_weight='balanced' | ROC-AUC vs C | ✓ PASS |
| 3 | `svm_rbf_learning_curve.png` | `notebooks/figures/svm_rbf_learning_curve.png` | RBF SVM, C=1, gamma=0.01, class_weight='balanced' | ROC-AUC (train & CV) | ✓ PASS |
| 4 | `svm_rbf_validation_curve.png` | `notebooks/figures/svm_rbf_validation_curve.png` | RBF SVM, C ∈ [0.01..1000], gamma=0.01, class_weight='balanced' | ROC-AUC vs C | ✓ PASS |

---

## 2. CHI TIẾT TỪNG HÌNH ẢNH

### 2.1 svm_linear_learning_curve.png

| Thuộc tính | Giá trị |
|---|---|
| Đường dẫn | `03_SourceCode/notebooks/figures/svm_linear_learning_curve.png` |
| Kích thước | 2070 × 1470 px (300 DPI) |
| Kích thước file | 125,053 bytes |
| Thời gian tạo | 12/4/2026 1:53:55 PM |
| Mô hình | Linear SVM (SVC kernel='linear', probability=True) |
| class_weight | 'balanced' |
| C tối ưu | 0.01 (từ GridSearchCV) |
| CV | StratifiedKFold(n_splits=5, shuffle=True, random_state=42) |
| Chỉ số | ROC-AUC |
| Đường tiền xử lý | `src/features.py` `get_preprocessor_pipeline()` |

**Ý nghĩa:** Hiển thị điểm số train và CV theo kích thước tập huấn luyện. Điểm train và CV gần nhau → ít overfit, tổng quát hóa ổn định.

---

### 2.2 svm_linear_validation_curve.png

| Thuộc tính | Giá trị |
|---|---|
| Đường dẫn | `03_SourceCode/notebooks/figures/svm_linear_validation_curve.png` |
| Kích thước | 2070 × 1470 px (300 DPI) |
| Kích thước file | 86,476 bytes |
| Thời gian tạo | 12/4/2026 1:54:26 PM |
| Mô hình | CalibratedClassifierCV(LinearSVC(class_weight='balanced', random_state=42, max_iter=5000)) |
| class_weight | 'balanced' |
| Tham số đánh giá | C ∈ [0.001, 0.01, 0.1, 1, 10, 100, 1000] |
| CV | StratifiedKFold(n_splits=5, shuffle=True, random_state=42) |
| Chỉ số | ROC-AUC |
| Đường tiền xử lý | `src/features.py` `get_preprocessor_pipeline()` |

**Ý nghĩa:** Hiển thị ảnh hưởng của tham số C đối với điểm số ROC-AUC. X-axis có thang logarithm khi khoảng giá trị lớn hơn 10 lần.

---

### 2.3 svm_rbf_learning_curve.png

| Thuộc tính | Giá trị |
|---|---|
| Đường dẫn | `03_SourceCode/notebooks/figures/svm_rbf_learning_curve.png` |
| Kích thước | 2070 × 1470 px (300 DPI) |
| Kích thước file | 136,159 bytes |
| Thời gian tạo | 12/4/2026 1:54:17 PM |
| Mô hình | RBF SVM (SVC kernel='rbf', probability=True) |
| class_weight | 'balanced' |
| C tối ưu | 1 (từ GridSearchCV) |
| gamma tối ưu | 0.01 (từ GridSearchCV) |
| CV | StratifiedKFold(n_splits=5, shuffle=True, random_state=42) |
| Chỉ số | ROC-AUC |
| Đường tiền xử lý | `src/features.py` `get_preprocessor_pipeline()` |

**Ý nghĩa:** Hiển thị điểm số train và CV theo kích thước tập huấn luyện. Kiểm tra overfitting/underfitting của RBF SVM với class_weight='balanced'.

---

### 2.4 svm_rbf_validation_curve.png

| Thuộc tính | Giá trị |
|---|---|
| Đường dẫn | `03_SourceCode/notebooks/figures/svm_rbf_validation_curve.png` |
| Kích thước | 2070 × 1470 px (300 DPI) |
| Kích thước file | 163,406 bytes |
| Thời gian tạo | 12/4/2026 1:55:51 PM |
| Mô hình | RBF SVM (SVC kernel='rbf', probability=True) |
| class_weight | 'balanced' |
| gamma cố định | 0.01 (từ GridSearchCV best params) |
| Tham số đánh giá | C ∈ [0.01, 0.1, 1, 10, 100, 1000] |
| CV | StratifiedKFold(n_splits=5, shuffle=True, random_state=42) |
| Chỉ số | ROC-AUC |
| Đường tiền xử lý | `src/features.py` `get_preprocessor_pipeline()` |

**Ý nghĩa:** Hiển thị ảnh hưởng của tham số C đối với điểm số ROC-AUC khi gamma cố định ở 0.01 (giá trị tối ưu từ GridSearchCV).

---

## 3. XÁC MINH THUẬT TỪNG FILE

Kiểm tra bằng Python (PIL):

| File | Tồn tại | Kích thước (px) | DPI | Modified (hôm nay) | Không phải ảnh cũ |
|---|---|---|---|---|---|
| svm_linear_learning_curve.png | ✓ | 2070×1470 | 300 | 12/4/2026 | ✓ |
| svm_linear_validation_curve.png | ✓ | 2070×1470 | 300 | 12/4/2026 | ✓ |
| svm_rbf_learning_curve.png | ✓ | 2070×1470 | 300 | 12/4/2026 | ✓ |
| svm_rbf_validation_curve.png | ✓ | 2070×1470 | 300 | 12/4/2026 | ✓ |

Tất cả 4 hình ảnh:
- Được tạo lại trong ngày 12/4/2026 (không phải ảnh cũ từ 11/20/2026)
- Độ phân giải 300 DPI
- Kích thước đồng nhất 2070×1470 px (tương đương figsize=(7,5) inch tại 300 DPI)
- Định dạng PNG
- Không bị cắt (bbox_inches='tight')
- Có nhãn trục, chú thích, tiêu đề thông tin

---

## 4. TÍNH TÁI TẬP

Các hình ảnh có thể được tạo lại bằng cách chạy:

```cmd
"C:\Users\HI TCC\Downloads\BTLHocMay\03_SourceCode\.venv\Scripts\python.exe" "C:\Users\HI TCC\Downloads\BTLHocMay\03_SourceCode\run_all_experiments.py"
```

Điều kiện tái lập:
- Cùng đường tiền xử lý từ `src/features.py`
- Cùng `class_weight='balanced'` cho cả 2 mô hình SVM
- Cùng `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- Cùng chỉ số ROC-AUC
- Cùng tham số tối ưu từ GridSearchCV (Linear SVM: C=0.01; RBF SVM: C=1, gamma=0.01)
- Không sızır dữ liệu tập kiểm tra vào quá trình tuning

---

## 5. KẾT LUẬN

Tất cả 4 hình ảnh yêu cầu đã được tạo lại thành công từ mã nguồn thực tế, không đơn giản đổi tên hay sao chép ảnh cũ. Các tham số hiển thị khớp với cấu hình thí nghiệm mới nhất từ Task 3. Tất cả hình ảnh đạt yêu cầu chất lượng (300 DPI, PNG, nhãn trục/chú thích/tiêu đề rõ ràng, không bị cắt).

**Trạng thái tổng quát: ✓ TẤT CẢ 4 HÌNH ẢNH ĐÃ XÁC MINH**
