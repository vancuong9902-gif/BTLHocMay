# Bài Tập Lớn Học Máy - Dự đoán bệnh tim mạch (Framingham Heart Study)

## 📋 Mô tả dự án
Dự án của **Nhóm 02 (Lớp 69CS1 & 69CS2)** — Giảng viên hướng dẫn: **Đào Cường**, sử dụng bộ dữ liệu **Framingham Heart Study** để xây dựng mô hình học máy dự đoán nguy cơ mắc bệnh tim mạch vành (Coronary Heart Disease - CHD) trong 10 năm.

## 📁 Cấu trúc thư mục
```
BTLHocMay/
├── 01_Report/
│   ├── Bao_cao_BTL_Nhom02.docx           # Báo cáo tổng hợp hoàn chỉnh (5 Chương + Mục lục)
│   └── Bao_cao_BTL_Nhom02.pdf            # Bản xuất PDF nộp LMS
├── 02_Slide/
│   ├── Slide_Thuyet_trinh_Nhom02.pptx    # Slide thuyết trình (15 trang)
│   └── Slide_Thuyet_trinh_Nhom02.pdf     # Bản xuất PDF Slide thuyết trình
├── 03_SourceCode/
│   ├── data/
│   │   ├── framingham.csv                # Dữ liệu gốc Framingham (4,240 x 16)
│   │   └── new_patients.csv              # Dữ liệu mẫu 5 bệnh nhân để chạy thử suy luận
│   ├── src/
│   │   ├── __init__.py
│   │   └── features.py                   # Tạo 3 đặc trưng mới, Pipeline chống Data Leakage & phân tầng 3 mức
│   ├── notebooks/
│   │   ├── figures/                      # Biểu đồ xuất chuẩn dpi=300 (31 hình)
│   │   ├── 01_EDA_Preprocessing.ipynb    # EDA, Feature Engineering, Pipeline & Baseline
│   │   └── 02_Modeling_Evaluation.ipynb  # Huấn luyện, Tuning, Đánh giá & SHAP
│   ├── models/
│   │   ├── results/                      # Bảng kết quả CV/Test CSV & JSON
│   │   ├── preprocessor_pipeline.joblib  # Pipeline tiền xử lý đã đóng gói
│   │   ├── best_lr.joblib                # Mô hình Baseline Logistic Regression
│   │   ├── best_knn.joblib               # Mô hình k-NN tối ưu
│   │   ├── best_svm_linear.joblib        # Mô hình Linear SVM tối ưu
│   │   ├── best_svm_rbf.joblib           # Mô hình RBF SVM tối ưu
│   │   ├── best_dt.joblib                # Mô hình Decision Tree tối ưu
│   │   ├── best_rf.joblib                # Mô hình Random Forest tối ưu
│   │   ├── best_xgb.joblib               # Mô hình XGBoost tối ưu
│   │   └── best_model.joblib             # Mô hình tốt nhất cuối cùng (RBF SVM)
│   ├── run_all_experiments.py            # Script thực nghiệm & vẽ Learning/Validation Curve
│   ├── run_tv3_experiments.py            # Script thực nghiệm Decision Tree, RF, XGBoost & SHAP
│   ├── verify_project.py                 # Script kiểm tra cấu trúc & mã nguồn tự động
│   ├── app.py                            # Webapp Live Demo bằng Streamlit
│   ├── predict.py                        # Script suy luận mẫu dữ liệu mới (CLI)
│   ├── requirements.txt                  # Danh sách thư viện & phiên bản chuẩn
│   └── README.md                         # Hướng dẫn cài đặt và chạy mã nguồn (file này)
└── 04_Video_Demo/                        # Video ngắn 3 phút demo (khuyến khích)
```

## 📊 Thông tin bộ dữ liệu
- **Nguồn:** Framingham Heart Study
- **Số mẫu:** 4,240 bản ghi
- **Số đặc trưng:** 16 cột
- **Biến mục tiêu:** `TenYearCHD` (0: Không mắc bệnh, 1: Mắc bệnh trong 10 năm)

### Danh sách các đặc trưng (Features):
| STT | Tên cột | Mô tả | Kiểu dữ liệu |
|-----|---------|--------|---------------|
| 1 | `male` | Giới tính (1: Nam, 0: Nữ) | int |
| 2 | `age` | Tuổi | int |
| 3 | `education` | Trình độ học vấn (1-4) | float |
| 4 | `currentSmoker` | Đang hút thuốc (1: Có, 0: Không) | int |
| 5 | `cigsPerDay` | Số điếu thuốc/ngày | float |
| 6 | `BPMeds` | Đang dùng thuốc huyết áp (1: Có, 0: Không) | float |
| 7 | `prevalentStroke` | Tiền sử đột quỵ (1: Có, 0: Không) | int |
| 8 | `prevalentHyp` | Tiền sử tăng huyết áp (1: Có, 0: Không) | int |
| 9 | `diabetes` | Tiểu đường (1: Có, 0: Không) | int |
| 10 | `totChol` | Tổng cholesterol (mg/dL) | float |
| 11 | `sysBP` | Huyết áp tâm thu (mmHg) | float |
| 12 | `diaBP` | Huyết áp tâm trương (mmHg) | float |
| 13 | `BMI` | Chỉ số khối cơ thể | float |
| 14 | `heartRate` | Nhịp tim (nhịp/phút) | float |
| 15 | `glucose` | Đường huyết (mg/dL) | float |
| 16 | `TenYearCHD` | **Biến mục tiêu** - Nguy cơ CHD 10 năm | int |

### 3 Đặc trưng mới được tạo (Feature Engineering):
| Tên đặc trưng | Công thức y khoa | Ý nghĩa lâm sàng |
|---|---|---|
| `pulse_pressure` | `sysBP - diaBP` | Áp lực mạch: Phản ánh độ cứng thành động mạch, nguy cơ xơ vữa |
| `MAP` | `diaBP + (sysBP - diaBP) / 3` | Huyết áp động mạch trung bình: Đánh giá áp lực tưới máu cơ quan |
| `age_cigs_interaction` | `age * cigsPerDay` | Mức độ phơi nhiễm độc chất thuốc lá tích lũy theo độ tuổi |

### Dữ liệu thiếu (Missing Values):
| Cột | Số lượng thiếu | Tỷ lệ (%) |
|-----|----------------|-----------|
| `glucose` | 388 | 9.15% |
| `education` | 105 | 2.48% |
| `BPMeds` | 53 | 1.25% |
| `totChol` | 50 | 1.18% |
| `cigsPerDay` | 29 | 0.68% |
| `BMI` | 19 | 0.45% |
| `heartRate` | 1 | 0.02% |

## 🚀 Hướng dẫn cài đặt và chạy thử

### 1. Yêu cầu hệ thống
- Python >= 3.9

### 2. Cài đặt thư viện
```bash
cd 03_SourceCode
pip install -r requirements.txt
```

### 3. Chạy phân tích dữ liệu (EDA)
Mở và chạy notebook:
```bash
jupyter notebook notebooks/01_EDA_Preprocessing.ipynb
```

### 4. Huấn luyện mô hình
Mở và chạy notebook:
```bash
jupyter notebook notebooks/02_Modeling_Evaluation.ipynb
```

### 5. Dự đoán mẫu mới

**Cách 1: Nhập từ bàn phím**
```bash
python predict.py
```

**Cách 2: Dự đoán từ file CSV**
```bash
python predict.py --csv data/new_patients.csv
```

**Cách 3: Khởi chạy Webapp Live Demo (Streamlit)**
```bash
streamlit run app.py
```

## 👥 Thông tin Nhóm 02 (GVHD: Đào Cường)
- **Thành viên 1 (Nhóm trưởng) — Nguyễn Văn Cường (MSSV: 0384069, 69CS2)**: Khung dự án, Feature Engineering & Pipeline tiền xử lý chống Data Leakage, Báo cáo Chương 1 & Mục 2.2–2.3, Kiểm thử & Nộp bài LMS
- **Thành viên 2 — Vũ Gia Bảo (MSSV: 0383269, 69CS2)**: Baseline Logistic Regression, k-NN, Linear/RBF SVM, Learning/Validation Curves, Báo cáo Chương 3 & Mục 4.1
- **Thành viên 3 — Nguyễn Thanh Hoàng (MSSV: 0391669, 69CS1)**: Phân tích EDA biến số, Đối chiếu sơ bộ Decision Tree/k-NN, Mô hình Ensemble (Random Forest, XGBoost), Error Analysis & SHAP
- **Thành viên 4 — Lương Hà Minh Anh (MSSV: 0380969, 69CS2)**: Heatmap & Outliers, Script dự đoán & Webapp Demo Streamlit, Tổng hợp Báo cáo PDF & Slide thuyết trình

