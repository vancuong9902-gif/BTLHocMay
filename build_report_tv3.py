# -*- coding: utf-8 -*-
"""
build_report_tv3.py - Tạo file báo cáo Word chuẩn A4 cho phần Thành viên 3 (STT 15):
  - Chương 2, Mục 2.1: Phân tích dữ liệu khám phá (EDA) biến mục tiêu & biến số liên tục + Đối chiếu sơ bộ Mốc 1
  - Chương 4, Mục 4.2: Kết quả nhóm mô hình Cây quyết định & Tập hợp (Decision Tree, Random Forest, XGBoost) & chống Overfitting
  - Chương 4, Mục 4.3: Phân tích lỗi chuyên sâu (Error Analysis: False Negative vs False Positive) & tối ưu ngưỡng y tế
  - Chương 4, Mục 4.4: Phân tích độ quan trọng đặc trưng (Feature Importance) & Diễn giải SHAP
Output: 01_Report/BaoCao_Nhom_Framingham_TV3.docx
"""

import os
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Pt, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BASE = Path(__file__).resolve().parent
REPORT_DIR = BASE / "01_Report"
FIGS = BASE / "03_SourceCode" / "notebooks" / "figures"
RESULTS = BASE / "03_SourceCode" / "models" / "results"
OUT = REPORT_DIR / "BaoCao_Nhom_Framingham_TV3.docx"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load verified experimental CSVs
early_df = pd.read_csv(RESULTS / "early_comparison_tv3.csv")
tree_df = pd.read_csv(RESULTS / "tree_ensemble_comparison.csv")
all_df = pd.read_csv(RESULTS / "all_models_comparison.csv")
thresh_df = pd.read_csv(RESULTS / "tv3_threshold_tradeoff.csv")
profile_df = pd.read_csv(RESULTS / "tv3_error_profile_by_outcome.csv")
shap_df = pd.read_csv(RESULTS / "tv3_shap_importance_summary.csv")
with open(RESULTS / "tv3_experiment_summary.json", "r", encoding="utf-8") as f:
    exp_summary = json.load(f)

doc = Document()

# ==================== A4 PAGE SIZE & MARGINS ====================
for section in doc.sections:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

# Base style: Times New Roman 13pt, line spacing 1.3
style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(13)
style.paragraph_format.line_spacing = 1.3
style.paragraph_format.space_after = Pt(6)
style.paragraph_format.first_line_indent = Inches(0.3)


def set_cell_bg(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def add_heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = "Times New Roman"
    return h


def para(text, bold=False, italic=False, align=None, size=None, space_after=6, first_indent=None):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    if first_indent is not None:
        p.paragraph_format.first_line_indent = first_indent
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.bold = bold
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    return p


def bullet(text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.first_line_indent = Inches(0)
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.font.name = "Times New Roman"
        r0.bold = True
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    return p


def add_image(path, caption, width=5.6):
    path = Path(path)
    if not path.exists():
        para(f"[Thiếu ảnh: {path}]", italic=True)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Inches(0)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run()
    r.add_picture(str(path), width=Inches(width))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.first_line_indent = Inches(0)
    run = cap.add_run(caption)
    run.font.name = "Times New Roman"
    run.italic = True
    run.font.size = Pt(11)
    cap.paragraph_format.space_after = Pt(10)


def add_table(headers, rows, caption, widths=None, font_size=9.5):
    cap = doc.add_paragraph()
    cap.paragraph_format.first_line_indent = Inches(0)
    run = cap.add_run(caption)
    run.font.name = "Times New Roman"
    run.bold = True
    run.font.size = Pt(11)
    cap.paragraph_format.space_after = Pt(4)

    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        hdr[i].paragraphs[0].paragraph_format.first_line_indent = Inches(0)
        r = hdr[i].paragraphs[0].add_run(h)
        r.font.name = "Times New Roman"
        r.bold = True
        r.font.size = Pt(font_size)
        set_cell_bg(hdr[i], "D9E2F3")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            cells[i].paragraphs[0].paragraph_format.first_line_indent = Inches(0)
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Inches(w)
    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_after = Pt(2)


# ==============================================================================
# TITLE BLOCK
# ==============================================================================
para(
    "BÁO CÁO BÀI TẬP LỚN HỌC MÁY: SÀNG LỌC & DỰ BÁO NGUY CƠ MẮC BỆNH TIM MẠCH",
    bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=15, space_after=2, first_indent=Inches(0)
)
para(
    "Phần thực hiện của Thành viên 3 (TV3): Mục 2.1 Chương 2 (EDA) & Mục 4.2 – 4.4 Chương 4 (Ensemble, Phân tích lỗi & SHAP)",
    italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=12, first_indent=Inches(0)
)

# ==============================================================================
# CHƯƠNG 2 - MỤC 2.1: PHÂN TÍCH DỮ LIỆU KHÁM PHÁ (EDA)
# ==============================================================================
add_heading("Chương 2. Phân tích dữ liệu khám phá và Tiền xử lý", level=1)
add_heading("2.1. Phân tích dữ liệu khám phá (Exploratory Data Analysis - EDA)", level=2)

para(
    "Trước khi xây dựng đặc trưng và huấn luyện mô hình học máy, nhóm tiến hành phân tích dữ liệu khám phá (EDA) "
    "trên toàn bộ 4.240 hồ sơ của bộ dữ liệu Framingham Heart Study (15 thuộc tính lâm sàng đầu vào và biến mục tiêu "
    "TenYearCHD). Mục tiêu của Mục 2.1 là đánh giá mức độ mất cân bằng nhãn, khảo sát sự khác biệt phân phối của các "
    "biến số liên tục cốt lõi giữa hai nhóm bệnh, kiểm định ý nghĩa thống kê bằng kiểm định phi tham số Mann-Whitney U "
    "và thiết lập mốc đối chiếu sơ bộ ở Mốc 1."
)

add_heading("2.1.1. Phân phối biến mục tiêu (TenYearCHD) và vấn đề mất cân bằng lớp", level=3)
para(
    "Biến mục tiêu TenYearCHD biểu thị việc bệnh nhân có phát sinh biến cố bệnh mạch vành (Coronary Heart Disease) "
    "trong vòng 10 năm theo dõi hay không. Thống kê cho thấy có 3.596 mẫu thuộc lớp âm tính (TenYearCHD = 0, chiếm 84,8%) "
    "và chỉ 644 mẫu thuộc lớp dương tính (TenYearCHD = 1, chiếm 15,2%), tương ứng tỷ lệ mất cân bằng 5,58 : 1 (Hình 2.1)."
)
add_image(
    FIGS / "eda_target_distribution.png",
    "Hình 2.1. Phân phối số lượng và tỷ lệ phần trăm của biến mục tiêu TenYearCHD (tỷ lệ mất cân bằng 5,58 : 1).",
    width=5.4,
)
para(
    "Sự mất cân bằng lớp rõ rệt này kéo theo hai hệ quả phương pháp luận bắt buộc cho toàn dự án: "
    "(1) Không thể sử dụng Accuracy làm tiêu chí tối ưu chính, vì một mô hình tầm thường đoán toàn bộ là âm tính đã đạt "
    "Accuracy ~84,8% nhưng bỏ sót 100% người bệnh (Recall = 0); do đó nhóm chọn ROC-AUC làm thước đo đánh giá năng lực "
    "xếp hạng tổng quát và ưu tiên Recall cùng F1-Score trong bài toán sàng lọc y tế; "
    "(2) Khi huấn luyện các mô hình phân loại ở Mốc 1 và Mốc 2, cần áp dụng cơ chế cân bằng trọng số lớp "
    "(class_weight='balanced' hoặc scale_pos_weight = 5,59) kết hợp chia tập Stratified 80/20 và Stratified 5-Fold CV."
)

add_heading("2.1.2. Phân phối các biến số liên tục theo nhóm bệnh và kiểm định Mann-Whitney U", level=3)
para(
    "Sáu biến số liên tục có ý nghĩa lâm sàng trọng yếu — bao gồm tuổi (age), huyết áp tâm thu (sysBP), huyết áp tâm "
    "trương (diaBP), tổng cholesterol (totChol), chỉ số khối cơ thể (BMI) và đường huyết (glucose) — được so sánh giữa "
    "nhóm không mắc CHD (lớp 0) và nhóm mắc CHD (lớp 1). Do phần lớn các biến sinh học đều lệch phải (right-skewed) "
    "và chứa nhiều giá trị ngoại lai, nhóm sử dụng kiểm định phi tham số Mann-Whitney U (hai phía) thay vì t-test để "
    "đánh giá ý nghĩa thống kê. Kết quả chi tiết được tổng hợp tại Bảng 2.1."
)

eda_rows = [
    ["age (Tuổi)", "48,76", "54,15", "48,00", "55,00", "+5,38", "< 0,0001"],
    ["sysBP (mmHg)", "130,34", "143,62", "127,00", "139,00", "+13,28", "< 0,0001"],
    ["diaBP (mmHg)", "82,17", "86,98", "81,00", "85,50", "+4,81", "< 0,0001"],
    ["totChol (mg/dL)", "235,15", "245,39", "232,00", "241,00", "+10,24", "< 0,0001"],
    ["BMI (kg/m²)", "25,67", "26,53", "25,25", "26,16", "+0,86", "< 0,0001"],
    ["glucose (mg/dL)", "80,68", "89,01", "78,00", "79,00", "+8,33", "0,0007"],
]
add_table(
    ["Biến số", "Mean (0)", "Mean (1)", "Median (0)", "Median (1)", "Chênh Mean (1-0)", "p-value (MWU)"],
    eda_rows,
    "Bảng 2.1. Thống kê mô tả và kiểm định Mann-Whitney U cho 6 biến liên tục theo nhóm bệnh TenYearCHD.",
    widths=[1.3, 0.75, 0.75, 0.8, 0.8, 1.0, 0.9],
)

add_image(
    FIGS / "eda_continuous_kde_by_target.png",
    "Hình 2.2. Biểu đồ mật độ phân phối (KDE) của 6 biến số liên tục theo nhóm mắc và không mắc CHD.",
    width=5.8,
)
add_image(
    FIGS / "eda_continuous_boxplot_by_target.png",
    "Hình 2.3. Biểu đồ hộp (Boxplot) so sánh trung vị, khoảng tứ phân vị và ngoại lai của 6 biến liên tục theo nhóm bệnh.",
    width=5.8,
)
add_image(
    FIGS / "eda_chd_rate_by_age.png",
    "Hình 2.4. Tỷ lệ mắc bệnh tim mạch vành 10 năm (TenYearCHD) phân tầng theo nhóm tuổi.",
    width=4.6,
)

para("Từ Bảng 2.1 và các Hình 2.2 – 2.4, rút ra 4 nhận xét lâm sàng và kỹ thuật trọng tâm:")
bullet("Phân phối của nhóm mắc bệnh dịch chuyển rõ rệt sang phải; trung bình nhóm mắc CHD cao hơn 5,38 tuổi và 13,28 mmHg huyết áp tâm thu. Hình 2.4 cho thấy tỷ lệ mắc CHD tăng đơn điệu rất mạnh theo độ tuổi, khẳng định age và sysBP là hai yếu tố phân tách mạnh nhất.", bold_prefix="Tuổi (age) và huyết áp (sysBP, diaBP): ")
bullet("totChol chênh lệch ở mức trung bình (+10,24 mg/dL), trong khi BMI chỉ chênh +0,86 kg/m², cho thấy khả năng phân loại độc lập của riêng BMI khá yếu.", bold_prefix="Cholesterol (totChol) và BMI: ")
bullet("Trung vị đường huyết giữa hai nhóm gần như trùng nhau (78,0 so với 79,0 mg/dL), nhưng trung bình chênh tới +8,33 mg/dL (p = 0,0007) do đuôi phải kéo rất dài từ các bệnh nhân đái tháo đường. Điều này đòi hỏi bước điền khuyết bằng trung vị (median) và chuẩn hóa ổn định trong Pipeline của TV1.", bold_prefix="Đường huyết (glucose) lệch phải mạnh: ")
bullet("Vùng phân phối của hai lớp chồng lấn đáng kể trên mọi biến đơn lẻ; không có một ngưỡng đơn biến nào tách biệt hoàn toàn người bệnh và người khỏe, do đó cần kết hợp đa biến (Feature Engineering + mô hình học máy).", bold_prefix="Hiện tượng chồng lấn phân phối: ")

add_heading("2.1.3. Thử nghiệm đối chiếu sơ bộ ở Mốc 1 (Decision Tree & k-NN vs Baseline)", level=3)
para(
    "Để kiểm chứng sớm khả năng tương thích của Pipeline tiền xử lý TV1 và tạo mốc đối chiếu ban đầu với Baseline "
    "Logistic Regression của TV2, nhóm thử nghiệm hai mô hình cơ bản chưa tinh chỉnh sâu là Decision Tree (max_depth=5, "
    "class_weight='balanced') và k-NN (k=5) theo cùng giao thức Stratified 5-Fold CV và Holdout Test (80/20, random_state=42)."
)

early_rows = []
for _, r in early_df.iterrows():
    early_rows.append([
        r["Mô hình"], r["CV ROC-AUC"], f"{r['Test ROC-AUC']:.4f}",
        f"{r['Test Recall']:.4f}", f"{r['Test F1']:.4f}",
        f"{r['Test Accuracy']:.4f}", f"{r['Gap (Train - Test AUC)']:.4f}"
    ])
add_table(
    ["Mô hình (Mốc 1)", "CV ROC-AUC", "Test ROC-AUC", "Test Recall", "Test F1", "Test Acc", "Gap (Train-Test)"],
    early_rows,
    "Bảng 2.2. Kết quả đối chiếu sơ bộ Mốc 1 trên cùng Pipeline tiền xử lý TV1.",
    widths=[1.6, 1.15, 0.75, 0.7, 0.65, 0.65, 0.8],
    font_size=9,
)
add_image(
    FIGS / "early_roc_comparison_tv3.png",
    "Hình 2.5. Đường cong ROC đối chiếu sơ bộ 3 mô hình ở Mốc 1 trên tập Test Holdout.",
    width=4.6,
)
add_image(
    FIGS / "early_confusion_matrices_tv3.png",
    "Hình 2.6. Ma trận nhầm lẫn đối chiếu sơ bộ Mốc 1 (Logistic Regression vs Decision Tree vs k-NN).",
    width=5.8,
)
para(
    "Kết quả Mốc 1 cho thấy Logistic Regression tạm dẫn đầu (Test ROC-AUC = 0,7002, Recall = 0,5969, gap overfit thấp 0,0409). "
    "Trong khi đó, k-NN cơ bản có Accuracy cao nhất (0,8278) nhưng Recall chỉ đạt 0,0698 (bỏ sót ~93% bệnh nhân CHD) do không hỗ trợ "
    "class_weight, còn Decision Tree đơn lẻ bị overfit rõ hơn (gap 0,1228). Đây là động lực trực tiếp để Mốc 2 triển khai "
    "tối ưu siêu tham số và các mô hình Ensemble (Random Forest, XGBoost)."
)

# ==============================================================================
# CHƯƠNG 4 - MỤC 4.2: KẾT QUẢ NHÓM CÂY QUYẾT ĐỊNH & TẬP HỢP (ENSEMBLE)
# ==============================================================================
add_heading("Chương 4. Kết quả thực nghiệm và đánh giá (Phần Thành viên 3)", level=1)
add_heading("4.2. Kết quả nhóm mô hình Cây quyết định & Tập hợp (Decision Tree, Random Forest, XGBoost)", level=2)

add_heading("4.2.1. Thiết lập không gian tìm kiếm và tối ưu siêu tham số", level=3)
para(
    "Toàn bộ các mô hình nhóm Cây và Tập hợp được bọc trong Scikit-learn Pipeline nối trực tiếp với get_preprocessor_pipeline() "
    "của TV1 (sinh 3 đặc trưng mới pulse_pressure, MAP, age_cigs_interaction; điền khuyết median/mode và chuẩn hóa chỉ fit trên "
    "từng fold Train để tuyệt đối chống rò rỉ dữ liệu). Tối ưu siêu tham số sử dụng Stratified 5-Fold Cross-Validation "
    "(random_state=42) với thước đo scoring='roc_auc'. Để khắc phục mất cân bằng lớp (~5,59 : 1), Decision Tree và Random Forest "
    "sử dụng class_weight='balanced' / 'balanced_subsample', còn XGBoost cố định scale_pos_weight = 5,59."
)

dt_p = exp_summary["best_dt_params"]
rf_p = exp_summary["best_rf_params"]
xgb_p = exp_summary["best_xgb_params"]

tune_rows = [
    [
        "Decision Tree",
        "GridSearchCV (192 tổ hợp)",
        f"criterion={dt_p['classifier__criterion']}, max_depth={dt_p['classifier__max_depth']}, "
        f"min_samples_split={dt_p['classifier__min_samples_split']}, min_samples_leaf={dt_p['classifier__min_samples_leaf']}, class_weight='balanced'",
        "0,6816",
    ],
    [
        "Random Forest",
        "RandomizedSearchCV (50 tổ hợp)",
        f"n_estimators={rf_p['classifier__n_estimators']}, max_depth={rf_p['classifier__max_depth']}, "
        f"min_samples_split={rf_p['classifier__min_samples_split']}, min_samples_leaf={rf_p['classifier__min_samples_leaf']}, "
        f"max_features={rf_p['classifier__max_features']}, class_weight='{rf_p['classifier__class_weight']}'",
        "0,7186",
    ],
    [
        "XGBoost",
        "RandomizedSearchCV (60 tổ hợp)",
        f"n_estimators={xgb_p['classifier__n_estimators']}, max_depth={xgb_p['classifier__max_depth']}, "
        f"learning_rate={xgb_p['classifier__learning_rate']}, subsample={xgb_p['classifier__subsample']}, "
        f"colsample_bytree={xgb_p['classifier__colsample_bytree']}, min_child_weight={xgb_p['classifier__min_child_weight']}, "
        f"reg_alpha={xgb_p['classifier__reg_alpha']}, reg_lambda={xgb_p['classifier__reg_lambda']}, scale_pos_weight={xgb_p['classifier__scale_pos_weight']}",
        "0,7214",
    ],
]
add_table(
    ["Mô hình", "Phương pháp tìm kiếm", "Bộ siêu tham số tối ưu", "Best CV ROC-AUC"],
    tune_rows,
    "Bảng 4.3. Kết quả tìm kiếm siêu tham số tối ưu cho nhóm Cây quyết định & Tập hợp (5-Fold CV).",
    widths=[1.1, 1.3, 3.0, 0.9],
    font_size=9,
)

add_heading("4.2.2. So sánh hiệu quả chống Overfitting: Decision Tree đơn lẻ vs Random Forest & XGBoost", level=3)
para(
    "Để minh họa định lượng khả năng kiểm soát phương sai và chống Overfitting của các phương pháp Ensemble, Bảng 4.4 "
    "và Hình 4.5 so sánh trực tiếp 4 cấu hình: Decision Tree không cắt tỉa (Unpruned), Decision Tree đã cắt tỉa (Tuned), "
    "Random Forest (Bagging) và XGBoost (Gradient Boosting có điều chuẩn L1/L2)."
)

t_rows = []
for _, r in tree_df.iterrows():
    t_rows.append([
        r["Model"],
        f"{r['CV_Train_ROC_AUC']:.4f}",
        f"{r['CV_ROC_AUC_Mean']:.4f}±{r['CV_ROC_AUC_Std']:.4f}",
        f"{r['Overfit_Gap_CV']:.4f}",
        f"{r['Test_ROC_AUC']:.4f}",
        f"{r['Test_Recall']:.4f}",
        f"{r['Test_F1']:.4f}",
    ])
add_table(
    ["Mô hình", "CV Train AUC", "CV Val AUC", "Overfit Gap (CV)", "Test AUC", "Test Recall", "Test F1"],
    t_rows,
    "Bảng 4.4. So sánh định lượng mức độ Overfitting và hiệu năng nhóm Cây & Tập hợp.",
    widths=[1.45, 0.75, 1.15, 0.85, 0.7, 0.7, 0.7],
    font_size=9,
)
add_image(
    FIGS / "tv3_overfitting_comparison.png",
    "Hình 4.5. So sánh ROC-AUC (Train / CV / Test) và khoảng cách Overfitting giữa Decision Tree đơn lẻ và Ensemble.",
    width=5.8,
)
add_image(
    FIGS / "tv3_tree_ensemble_learning_curves.png",
    "Hình 4.6. Learning Curve (5-Fold Stratified CV) của Decision Tree (Tuned), Random Forest và XGBoost.",
    width=5.8,
)
add_image(
    FIGS / "tv3_tree_ensemble_confusion_matrices.png",
    "Hình 4.7. Ma trận nhầm lẫn của Decision Tree (Tuned), Random Forest và XGBoost trên tập Test Holdout.",
    width=5.7,
)

bullet("Học thuộc gần như tuyệt đối tập huấn luyện (Train ROC-AUC = 1,0000) nhưng sụp đổ nghiêm trọng trên tập kiểm định (CV ROC-AUC = 0,5294, Test ROC-AUC = 0,4969 — tương đương đoán ngẫu nhiên), khoảng cách Overfitting lên tới 0,4706.", bold_prefix="Decision Tree không cắt tỉa (Unpruned): ")
bullet("Các ràng buộc độ sâu (max_depth=5) và số mẫu tối thiểu tại lá (min_samples_leaf=30) cắt giảm mạnh Overfitting Gap từ 0,4706 xuống 0,0890, đẩy CV ROC-AUC lên 0,6816 và Test ROC-AUC lên 0,6579 (Recall = 0,6279). Tuy nhiên, năng lực khái quát của một cây đơn lẻ vẫn bị giới hạn bởi biên phân chia bậc thang.", bold_prefix="Decision Tree đã tinh chỉnh (Tuned): ")
bullet("Kết hợp 500 cây ngẫu nhiên nông (max_depth=5) theo cơ chế Bagging giúp giảm phương sai rõ rệt, nâng CV ROC-AUC lên 0,7186 (+0,0370 so với cây đơn lẻ) và đạt Test ROC-AUC cao nhất nhóm cây là 0,6788, giữ nguyên Overfit Gap ở mức 0,0890.", bold_prefix="Random Forest (Bagging): ")
bullet("Học tuần tự các cây nông (max_depth=3, learning_rate=0,03) kết hợp điều chuẩn L1/L2 (reg_alpha=1, reg_lambda=5), lấy mẫu con (subsample=0,7) và min_child_weight=25 giúp XGBoost đạt CV ROC-AUC cao nhất nhóm Ensemble là 0,7214, đồng thời thu hẹp Overfit Gap xuống mức thấp nhất nhóm là 0,0804 (giảm ~83% so với cây đơn lẻ không cắt tỉa) và duy trì Recall cao (0,5969, giảm FN xuống 52 ca so với 60 ca ở Random Forest).", bold_prefix="XGBoost (Regularized Boosting): ")

add_heading("4.2.3. Bảng tổng hợp toàn diện 7 mô hình và quyết định xuất best_model.joblib", level=3)
para(
    "Để đưa ra lựa chọn mô hình tốt nhất cuối cùng (best_model.joblib) một cách khách quan, Bảng 4.5 và Hình 4.8 tổng hợp "
    "kết quả của toàn bộ 7 mô hình đã huấn luyện trong dự án (4 mô hình tuyến tính/khoảng cách/biên của TV2 và 3 mô hình "
    "Cây/Tập hợp của TV3) trên cùng tập Train/Test và cùng Pipeline tiền xử lý."
)

a_rows = []
for _, r in all_df.iterrows():
    a_rows.append([
        r["Model"],
        f"{r['CV_ROC_AUC_Mean']:.4f}±{r['CV_ROC_AUC_Std']:.4f}",
        f"{r['Overfit_Gap_CV']:.4f}",
        f"{r['Test_ROC_AUC']:.4f}",
        f"{r['Test_Recall']:.4f}",
        f"{r['Test_F1']:.4f}",
        f"{r['Test_Precision']:.4f}",
        f"{r['Test_Accuracy']:.4f}",
    ])
add_table(
    ["Mô hình", "CV ROC-AUC", "Gap (CV)", "Test AUC", "Test Recall", "Test F1", "Test Prec", "Test Acc"],
    a_rows,
    "Bảng 4.5. Bảng tổng hợp đối chiếu toàn diện cả 7 mô hình trên cùng Pipeline TV1 (5-Fold CV & Holdout Test).",
    widths=[1.35, 1.1, 0.6, 0.65, 0.65, 0.6, 0.65, 0.65],
    font_size=8.5,
)
add_image(
    FIGS / "tv3_all_models_roc_comparison.png",
    "Hình 4.8. Đường cong ROC so sánh toàn bộ 7 mô hình trên tập Holdout Test Set (n = 848).",
    width=5.2,
)
para(
    "Nhận xét lựa chọn mô hình tốt nhất: Dù Random Forest (CV AUC 0,7186) và XGBoost (CV AUC 0,7214) cải thiện vượt bậc "
    "so với Decision Tree đơn lẻ, trên tập dữ liệu lâm sàng Framingham có kích thước vừa (3.392 mẫu Train, 515 ca dương tính) "
    "và mối quan hệ nguy cơ chủ yếu mang tính cộng tính trơn (tuổi + huyết áp + thuốc lá + đường huyết), các mô hình có biên "
    "quyết định mượt như RBF SVM (gamma=0,01) và Logistic Regression vẫn đạt độ khái quát hóa nhỉnh hơn và khoảng cách "
    "Overfitting thấp hơn nhiều (0,0192 so với 0,0804). Cụ thể, RBF SVM dẫn đầu toàn cục ở 3 tiêu chí then chốt: "
    "CV ROC-AUC cao nhất (0,7325 ± 0,0296), Test Recall cao nhất (0,6822) và Test F1 cao nhất (0,3834), cùng Test ROC-AUC = 0,7004. "
    "Vì vậy, nhóm chính thức đóng gói Pipeline hoàn chỉnh của RBF SVM vào file 03_SourceCode/models/best_model.joblib để phục vụ "
    "suy luận dòng lệnh (predict.py) và Webapp Live Demo (app.py), đồng thời giữ lại best_xgb.joblib và best_rf.joblib để đối chiếu và giải thích TreeSHAP."
)

# ==============================================================================
# CHƯƠNG 4 - MỤC 4.3: PHÂN TÍCH LỖI CHUYÊN SÂU (ERROR ANALYSIS)
# ==============================================================================
add_heading("4.3. Phân tích lỗi chuyên sâu (Error Analysis: False Negative vs False Positive)", level=2)

add_heading("4.3.1. Phân rã Ma trận nhầm lẫn và cơ chế hiệu chỉnh xác suất Platt Scaling", level=3)
para(
    "Trên tập Holdout Test gồm 848 bệnh nhân (129 ca thực sự mắc CHD và 719 ca không mắc CHD), mô hình tốt nhất RBF SVM "
    "(best_model.joblib) tại điểm cắt gốc predict() (siêu phẳng decision_function >= 0 với class_weight='balanced') cho kết quả: "
    "True Positive (TP) = 88 ca (phát hiện đúng 68,2% người bệnh), False Negative (FN) = 41 ca (bỏ sót 31,8% người bệnh), "
    "False Positive (FP) = 242 ca (báo động giả) và True Negative (TN) = 477 ca."
)
para(
    "Một phát hiện kỹ thuật quan trọng cần lưu ý khi triển khai thực tế: trong Scikit-learn, SVC(probability=True) sử dụng "
    "kỹ thuật Platt Scaling để hiệu chỉnh xác suất đầu ra predict_proba theo đúng tỷ lệ nền thực tế (~15,2% mắc bệnh trong quần thể "
    "Framingham). Do đó, điểm cắt mặc định của hàm predict() (decision_function = 0) tương ứng với ngưỡng xác suất hiệu chỉnh "
    "P(TenYearCHD = 1) ≈ 0,1502 (chứ không phải 0,50). Nếu dùng nhầm ngưỡng 0,50 trực tiếp trên xác suất hiệu chỉnh Platt, "
    "số ca bỏ sót FN sẽ vọt lên 125/129 ca; ngược lại, khi hiểu đúng bản chất hiệu chỉnh này, bác sĩ có thể linh hoạt điều chỉnh "
    "ngưỡng rủi ro 10 năm (ví dụ 10% – 15%) phù hợp khuyến cáo tim mạch dự phòng."
)

add_heading("4.3.2. Giải phẫu hồ sơ lâm sàng của các nhóm TP, FN, FP và TN", level=3)
para(
    "Để trả lời câu hỏi 'Tại sao mô hình bỏ sót 41 bệnh nhân FN và cảnh báo nhầm 242 bệnh nhân FP?', Bảng 4.6 và Hình 4.9 "
    "so sánh giá trị trung bình các chỉ số lâm sàng cốt lõi của từng nhóm kết quả trên tập Test."
)

prof_rows = []
for _, r in profile_df.iterrows():
    prof_rows.append([
        r["Outcome"],
        f"{r['age']:.2f}",
        f"{r['sysBP']:.2f}",
        f"{r['pulse_pressure']:.2f}",
        f"{r['totChol']:.2f}",
        f"{r['glucose']:.2f}",
        f"{r['cigsPerDay']:.2f}",
        f"{r['prevalentHyp']*100:.1f}%",
        f"{r['y_prob']:.3f}",
    ])
add_table(
    ["Nhóm", "Tuổi", "sysBP", "PulseP", "totChol", "Glucose", "Thuốc/ngày", "Tăng HA", "P_CHD TB"],
    prof_rows,
    "Bảng 4.6. Hồ sơ lâm sàng trung bình theo 4 nhóm kết quả dự đoán (TP, FN, FP, TN) của RBF SVM trên tập Test.",
    widths=[0.55, 0.65, 0.75, 0.7, 0.75, 0.7, 0.85, 0.65, 0.7],
    font_size=9,
)
add_image(
    FIGS / "tv3_error_analysis_fn_fp.png",
    "Hình 4.9. Phân tích lỗi chuyên sâu (RBF SVM): Ma trận nhầm lẫn, phân phối xác suất hiệu chỉnh và hồ sơ Z-score của TP/FN/FP/TN.",
    width=5.8,
)

bullet("41 bệnh nhân bị bỏ sót có hồ sơ nền trẻ và 'lành tính' hơn rất nhiều so với nhóm TP: tuổi trung bình chỉ 44,27 (so với 56,70 ở TP), huyết áp tâm thu bình thường 124,45 mmHg (so với 148,76), pulse_pressure 43,17 mmHg, đường huyết 77,11 mg/dL và 0% đái tháo đường. Điểm bất thường nổi bật duy nhất là nhóm FN có lượng thuốc lá tiêu thụ cao nhất trong cả 4 nhóm (12,66 điếu/ngày, vượt cả TP 10,57 và TN 8,20). Điều này cho thấy các biến cố mạch vành ở người trẻ hút thuốc lá nặng (hoặc do yếu tố di truyền/lối sống không có trong bảng dữ liệu) là nguyên nhân chính gây ra False Negative.", bold_prefix="Bản chất của lỗi False Negative (FN = 41 ca — Nguy hiểm nhất): ")
bullet("242 ca cảnh báo nhầm thực chất mang hồ sơ nguy cơ tim mạch rất cao, gần như tương đương nhóm TP: tuổi trung bình 56,96 (cao nhất), sysBP 147,07 mmHg, tỷ lệ tăng huyết áp 57,4% và tổng cholesterol cao nhất trong 4 nhóm (254,79 mg/dL). Về mặt y tế dự phòng, họ là những đối tượng thực sự cần được tư vấn thay đổi lối sống và theo dõi định kỳ dù chưa phát biến cố trong khung 10 năm quan sát. Do đó, chi phí của FP (khám kiểm tra bổ sung) thấp hơn rất nhiều so với hậu quả đe dọa tính mạng của FN.", bold_prefix="Bản chất của lỗi False Positive (FP = 242 ca — Chấp nhận được trong sàng lọc): ")

add_heading("4.3.3. Tối ưu ngưỡng quyết định nhằm giảm thiểu False Negative trong sàng lọc y tế", level=3)
para(
    "Để tránh rò rỉ dữ liệu kiểm thử, nhóm đánh giá đường cong đánh đổi ngưỡng trước tiên trên xác suất out-of-fold của "
    "Stratified 5-Fold CV (tập Train) rồi kiểm chứng trên Holdout Test (Bảng 4.7 và Hình 4.10)."
)

th_rows = []
for _, r in thresh_df.iterrows():
    th_rows.append([
        f"{r['Threshold']:.2f}",
        f"{r['CV_Recall']:.4f}",
        f"{r['CV_F1']:.4f}",
        int(r["Test_TP"]),
        int(r["Test_FN"]),
        int(r["Test_FP"]),
        f"{r['Test_Recall']:.4f}",
        f"{r['Test_Precision']:.4f}",
        f"{r['Test_F1']:.4f}",
    ])
add_table(
    ["Ngưỡng P", "CV Recall", "CV F1", "Test TP", "Test FN", "Test FP", "Test Recall", "Test Prec", "Test F1"],
    th_rows,
    "Bảng 4.7. Đánh đổi giữa False Negative và False Positive theo ngưỡng xác suất hiệu chỉnh (RBF SVM).",
    widths=[0.65, 0.72, 0.65, 0.6, 0.6, 0.6, 0.75, 0.7, 0.65],
    font_size=8.8,
)
add_image(
    FIGS / "tv3_threshold_fn_fp_tradeoff.png",
    "Hình 4.10. Đường cong đánh đổi số ca FN/FP và các chỉ số Recall/Precision/F1 theo ngưỡng xác suất hiệu chỉnh.",
    width=5.8,
)
para(
    "Bảng 4.7 cho thấy rõ quy luật đánh đổi trong sàng lọc y tế: khi hạ ngưỡng xác suất hiệu chỉnh từ mức mặc định ~0,15 "
    "xuống 0,10, số ca bỏ sót bệnh nhân (FN) giảm mạnh từ 41 xuống 31 ca (giảm 24,4% số ca bỏ sót), nâng Test Recall từ 68,2% "
    "lên 76,0% (CV Recall tăng từ 69,5% lên 83,3%). Nếu ưu tiên sàng lọc bước 1 cực nhạy ở ngưỡng 0,08, số ca FN giảm xuống chỉ "
    "còn 17 ca (Test Recall = 86,8%), đổi lại FP tăng lên 426 ca. Tùy năng lực tuyến y tế, nhóm khuyến nghị ngưỡng mặc định ~0,15 "
    "cho chế độ cân bằng (F1 cao nhất = 0,3834) và ngưỡng 0,10 cho chế độ sàng lọc độ nhạy cao (giảm thiểu tối đa FN)."
)

# ==============================================================================
# CHƯƠNG 4 - MỤC 4.4: FEATURE IMPORTANCE & DIỄN GIẢI SHAP
# ==============================================================================
add_heading("4.4. Phân tích độ quan trọng đặc trưng (Feature Importance) và Diễn giải SHAP", level=2)

add_heading("4.4.1. So sánh Permutation Importance (RBF SVM) và Feature Importance (XGBoost)", level=3)
para(
    "Để đảm bảo tính minh bạch lâm sàng (Explainable AI) cho mô hình học máy, nhóm kết hợp song song hai phương pháp: "
    "(1) Permutation Importance đo mức suy giảm Test ROC-AUC khi xáo trộn từng cột gốc trên mô hình tốt nhất RBF SVM; "
    "(2) Gain Importance của mô hình Ensemble XGBoost trên đủ 18 đặc trưng (bao gồm 3 đặc trưng mới do TV1 xây dựng). "
    "Hình 4.11 cho thấy tuổi (age), huyết áp (sysBP, MAP, pulse_pressure, prevalentHyp), hút thuốc (cigsPerDay, age_cigs_interaction), "
    "giới tính nam (male) và đường huyết (glucose) nhất quán dẫn đầu ở cả hai họ mô hình."
)
add_image(
    FIGS / "tv3_feature_importance_comparison.png",
    "Hình 4.11. So sánh Permutation Importance của RBF SVM (trái) và Gain Feature Importance của XGBoost (phải).",
    width=5.8,
)

add_heading("4.4.2. Phân tích toàn cục bằng SHAP (TreeSHAP & KernelSHAP)", level=3)
para(
    "Nhằm lượng hóa đồng thời độ lớn và chiều hướng tác động (tăng hay giảm nguy cơ CHD) của từng yếu tố trên mỗi bệnh nhân, "
    "nhóm tính giá trị SHAP chính xác bằng TreeSHAP trên toàn bộ 848 mẫu Test của XGBoost và kiểm chứng chéo bằng KernelSHAP "
    "(150 mẫu Test phân tầng) trên mô hình tốt nhất RBF SVM. Top 10 yếu tố quan trọng nhất được trình bày ở Bảng 4.8, "
    "Hình 4.12 (Beeswarm Plot) và Hình 4.13 (Mean |SHAP|)."
)

sh_rows = []
for rank, (_, r) in enumerate(shap_df.head(10).iterrows(), start=1):
    sh_rows.append([rank, r["Feature"], f"{r['MeanAbsSHAP_XGBoost']:.4f}", f"{r['MeanAbsSHAP_RBF_SVM']:.4f}"])
add_table(
    ["Hạng", "Đặc trưng lâm sàng", "Mean |SHAP| XGBoost (log-odds)", "Mean |SHAP| RBF SVM (xác suất)"],
    sh_rows,
    "Bảng 4.8. Top 10 đặc trưng có mức đóng góp SHAP cao nhất (kiểm chứng chéo giữa XGBoost và RBF SVM).",
    widths=[0.6, 2.0, 1.8, 1.8],
)
add_image(
    FIGS / "tv3_shap_summary_beeswarm.png",
    "Hình 4.12. Biểu đồ SHAP Summary (Beeswarm) trên tập Test (n = 848, XGBoost) thể hiện chiều hướng tác động của 15 đặc trưng hàng đầu.",
    width=5.3,
)
add_image(
    FIGS / "tv3_shap_importance_bar.png",
    "Hình 4.13. Xếp hạng yếu tố nguy cơ theo giá trị Mean |SHAP| giữa XGBoost (TreeSHAP) và RBF SVM (KernelSHAP).",
    width=5.8,
)

para("Phân tích biểu đồ SHAP khẳng định 3 kết luận quan trọng về mặt y khoa và kỹ thuật:")
bullet("Tuổi (age) là biến chi phối mạnh nhất ở cả hai mô hình (điểm đỏ — tuổi cao — đẩy mạnh giá trị SHAP dương, làm tăng xác suất mắc CHD; điểm xanh — tuổi trẻ — kéo mạnh về phía âm). Tiếp theo là giới tính nam (male = 1) làm tăng đáng kể nguy cơ mắc bệnh mạch vành so với nữ giới.", bold_prefix="Sự đồng thuận tuyệt đối với y văn tim mạch: ")
bullet("Cả 3 đặc trưng mới do TV1 tạo ở Mốc 1 đều nằm trong Top 5 SHAP của XGBoost: age_cigs_interaction đứng hạng #2 (0,1686), pulse_pressure đứng hạng #4 (0,1108) và MAP đứng hạng #5 (0,0775); đồng thời age_cigs_interaction và pulse_pressure cũng nằm trong Top 5 của KernelSHAP trên RBF SVM. Điều này chứng minh hiệu quả định lượng rõ rệt của bước Feature Engineering y khoa.", bold_prefix="Khẳng định giá trị của 3 đặc trưng mới (TV1): ")
bullet("Đuôi giá trị đường huyết rất cao (điểm đỏ xa bên phải ở hàng glucose trên Hình 4.12) tạo đóng góp SHAP dương đột biến (+0,6 đến +0,8 log-odds), khớp hoàn toàn với phát hiện phân phối lệch phải ở Mục 2.1.2.", bold_prefix="Tác động phi tuyến của đường huyết và huyết áp: ")

add_heading("4.4.3. Giải thích cục bộ (Local SHAP) cho 3 ca lâm sàng điển hình", level=3)
para(
    "Hình 4.14 minh họa cơ chế ra quyết định ở mức từng bệnh nhân cụ thể (Local SHAP) cho 3 tình huống đại diện trên tập Test: "
    "(1) Ca True Positive (Test idx = 579, 67 tuổi, sysBP = 170 mmHg, totChol = 261 mg/dL): hầu hết các yếu tố nguy cơ như tuổi cao "
    "(+0,76), tương tác tuổi × thuốc lá (+0,33), áp lực mạch (+0,20) và giới tính nam (+0,17) đều cộng hưởng dương mạnh, giúp cả "
    "RBF SVM (P = 0,601) và XGBoost (P = 0,857) cảnh báo chính xác; "
    "(2) Ca False Negative (Test idx = 479, 36 tuổi, sysBP = 98 mmHg, totChol = 160 mg/dL): do tuổi quá trẻ (-1,19) và huyết áp "
    "rất thấp, toàn bộ đóng góp SHAP đều âm mạnh nên cả hai mô hình đều bỏ sót (P_SVM = 0,029, P_XGB = 0,107) — minh họa giới hạn "
    "khách quan khi thiếu dữ liệu di truyền/tiền sử gia đình; "
    "(3) Ca False Positive (Test idx = 342, 51 tuổi, nam giới, sysBP = 157 mmHg, totChol = 696 mg/dL): mô hình cảnh báo nguy cơ cao "
    "(P_SVM = 0,625) hoàn toàn có cơ sở lâm sàng do tăng huyết áp kết hợp rối loạn mỡ máu cực nặng, dù bệnh nhân chưa ghi nhận biến cố "
    "trong 10 năm theo dõi."
)
add_image(
    FIGS / "tv3_shap_waterfall_cases.png",
    "Hình 4.14. Giải thích cục bộ (Local SHAP) cho 3 ca điển hình trên tập Test: True Positive, False Negative và False Positive.",
    width=5.9,
)

# ==============================================================================
# TÀI LIỆU THAM KHẢO BỔ SUNG (TV3)
# ==============================================================================
add_heading("Tài liệu tham khảo (Phần Thành viên 3)", level=1)
refs = [
    "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.",
    "Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785–794.",
    "Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions (SHAP). Advances in Neural Information Processing Systems (NeurIPS), 30, 4765–4774.",
    "Platt, J. (1999). Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. Advances in Large Margin Classifiers, 61–74.",
    "Mann, H. B., & Whitney, D. R. (1947). On a Test of Whether one of Two Random Variables is Stochastically Larger than the Other. The Annals of Mathematical Statistics, 18(1), 50–60.",
]
for ref in refs:
    para(ref, size=12, first_indent=Inches(0), space_after=4)

doc.save(str(OUT))
print(f"Successfully generated: {OUT} ({OUT.stat().st_size:,} bytes)")
