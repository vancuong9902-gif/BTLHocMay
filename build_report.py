# -*- coding: utf-8 -*-
from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os
from pathlib import Path

BASE = str(Path(__file__).resolve().parent)
REPORT_DIR = os.path.join(BASE, "01_Report")
FIGS = os.path.join(BASE, "03_SourceCode", "notebooks", "figures")
OUT = os.path.join(REPORT_DIR, "BaoCao_Nhom_Framingham_TV2.docx")

doc = Document()

# ==================== A4 PAGE SIZE ====================
for section in doc.sections:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.0)

# Base style
style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(13)
style.paragraph_format.line_spacing = 1.3
style.paragraph_format.space_after = Pt(6)
style.paragraph_format.first_line_indent = Inches(0.3)

def set_cell_bg(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hexcolor)
    tcPr.append(shd)

def add_heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = 'Times New Roman'
    return h

def para(text, bold=False, italic=False, align=None, size=None, space_after=6, first_indent=None):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    if first_indent is not None:
        p.paragraph_format.first_line_indent = first_indent
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    return p

def eq(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.name = 'Cambria Math'
    run.font.size = Pt(12)
    run.italic = False
    p.paragraph_format.space_after = Pt(4)
    return p

def bullet(text):
    p = doc.add_paragraph(style='List Bullet')
    run = p.add_run(text)
    p.paragraph_format.space_after = Pt(3)
    return p

def add_image(path, caption, width=5.0):
    if not os.path.exists(path):
        para(f"[Thiếu ảnh: {path}]", italic=True)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    r.add_picture(path, width=Inches(width))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    run.italic = True
    run.font.size = Pt(11)
    cap.paragraph_format.space_after = Pt(10)

def add_table(headers, rows, caption, widths=None):
    cap = doc.add_paragraph()
    run = cap.add_run(caption)
    run.bold = True
    run.font.size = Pt(11)
    cap.paragraph_format.space_after = Pt(4)
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ''
        r = hdr[i].paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(9)
        set_cell_bg(hdr[i], 'D9E2F3')
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ''
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)

# ---------------- Title ----------------
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run('BÁO CÁO DỰ ÁN: DỰ ĐOÁN BỆNH TIM (FRAMINGHAM HEART DISEASE PREDICTION)')
r.bold = True
r.font.size = Pt(15)
p.paragraph_format.space_after = Pt(2)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run('Phần thực hiện của Thành viên 2 (TV2): Nền tảng lý thuyết & Kết quả thực nghiệm')
r.italic = True
r.font.size = Pt(12)
p.paragraph_format.space_after = Pt(12)

# ---------------- Chapter 3 ----------------
add_heading('Chương 3. Cơ sở lý thuyết', level=1)

add_heading('3.1. Logistic Regression', level=2)
para('Logistic Regression là mô hình phân loại nhị phân phổ biến, ước lượng xác suất mẫu thuộc lớp dương (y=1) dựa trên tổ hợp tuyến tính của các đặc trưng đầu vào. Mô hình không dự đoán nhãn trực tiếp mà dự đoán xác suất, sau đó so sánh với ngưỡng để đưa ra quyết định phân loại.')
para('Bộ dự đoán tuyến tính (linear predictor):')
eq('z = β₀ + Σ_{j=1..p} βⱼ xⱼ')
para('Trong đó z là giá trị trước kích hoạt, β₀ là hệ số chặn (bias), βⱼ là trọng số của đặc trưng thứ j, xⱼ là giá trị đặc trưng thứ j, p là số lượng đặc trưng.')
para('Hàm sigmoid ánh xạ giá trị thực z vào khoảng (0, 1):')
eq('σ(z) = 1 / (1 + e⁻ᶻ)')
para('Xác suất mẫu thuộc lớp dương:')
eq('P(y = 1 | x) = σ(z)')
para('Quyết định phân loại: nếu P(y = 1 | x) ≥ 0.5 thì dự đoán y = 1, ngược lại y = 0.')
para('Hàm mất mát Binary Cross-Entropy (Log-Loss):')
eq('L = -(1/N) Σ_{i=1..N} [ yᵢ log(ŷᵢ) + (1 - yᵢ) log(1 - ŷᵢ) ]')
para('Trong đó N là số mẫu, yᵢ là nhãn thực tế, ŷᵢ là xác suất dự đoán.')
para('Chuẩn hóa L1 (Lasso) và L2 (Ridge) được thêm vào hàm mất mát để kiểm soát độ phức tạp mô hình và tránh overfitting. L1 có thể đưa một số trọng số về 0 (chọn lọc đặc trưng), L2 thu nhỏ trọng số đồng đều.')
para('Tập dữ liệu Framingham mất cân bằng lớp (tỷ lệ dương ~15%). Mô hình sử dụng class_weight=\'balanced\' để điều chỉnh trọng số lớp, giúp mô hình nhạy hơn với lớp thiểu số (nguy cơ bệnh tim), cải thiện Recall.')
para('Ưu điểm: đơn giản, diễn giải tốt, huấn luyện nhanh, cung cấp xác suất. Hạn chế: giả định quan hệ tuyến tính giữa log-odds và đặc trưng; nhạy với đa cộng tuyến; có thể underfit nếu dữ liệu phức tạp.')

add_heading('3.2. K-Nearest Neighbors (k-NN)', level=2)
para('k-NN là thuật toán phân loại dựa trên khoảng cách. Với một mẫu mới, thuật toán tìm k mẫu huấn luyện gần nhất và bỏ phiếu theo đa số để quyết định nhãn.')
para('Khoảng cách Euclidean:')
eq('d_Euclidean(x, y) = √( Σ_{j=1..p} (xⱼ - yⱼ)² )')
para('Khoảng cách Manhattan:')
eq('d_Manhattan(x, y) = Σ_{j=1..p} |xⱼ - yⱼ|')
para('Khoảng cách Minkowski (tổng quát):')
eq('d_Minkowski(x, y) = ( Σ_{j=1..p} |xⱼ - yⱼ|^q )^(1/q)')
para('Trong đó q = 1 tương ứng Manhattan, q = 2 tương ứng Euclidean.')
para('Bỏ phiếu đồng đều (uniform): mỗi láng giềng có trọng số bằng nhau. Bỏ phiếu theo khoảng cách (distance): láng giềng gần hơn có trọng số lớn hơn, thường là nghịch đảo khoảng cách.')
para('Ảnh hưởng của k: k nhỏ → mô hình phức tạp, dễ overfit; k lớn → mô hình mượt hơn, dễ underfit. Cần chuẩn hóa đặc trưng (scaling) vì k-NN dựa trên khoảng cách; nếu không chuẩn hóa, đặc trưng có thang đo lớn sẽ chi phối.')
para('Trong thực nghiệm, k-NN sử dụng metric Minkowski với p = 1 (Manhattan) và p = 2 (Euclidean), weights ∈ {uniform, distance}, n_neighbors ∈ {3, 5, 7, 9, 11, 15, 21}. Kết quả tốt nhất: n_neighbors = 21, weights = distance, p = 2 (Euclidean), CV ROC-AUC = 0.6913 ± 0.0385.')
para('Ưu điểm: đơn giản, không giả định phân phối dữ liệu, thích nghi tốt với dữ liệu phi tuyến. Hạn chế: chậm khi suy luận trên tập lớn, nhạy với không gian nhiều chiều (lời nguyền số chiều), nhạy với nhiễu và dữ liệu mất cân bằng lớp.')

add_heading('3.3. Support Vector Machine (SVM)', level=2)
para('SVM tìm siêu phẳng (hyperplane) phân tách hai lớp với biên (margin) lớn nhất. Các điểm gần biên nhất (support vectors) quyết định siêu phẳng.')
para('Hàm quyết định:')
eq('f(x) = wᵀx + b')
para('Bài toán tối ưu soft-margin:')
eq('min_{w, b, ξ} (1/2)‖w‖² + C Σ_{i=1..N} ξᵢ')
para('Ràng buộc:')
eq('yᵢ (wᵀxᵢ + b) ≥ 1 - ξᵢ,   ξᵢ ≥ 0')
para('Trong đó w là vector trọng số, b là hệ số chặn (bias), ξᵢ là biến lỏng (slack variable) cho phép vi phạm margin, C là tham số điều chuẩn.')
para('Kernel tuyến tính:')
eq('K(xᵢ, xⱼ) = xᵢᵀxⱼ')
para('Kernel RBF (Radial Basis Function):')
eq('K(xᵢ, xⱼ) = exp( -γ ‖xᵢ - xⱼ‖² )')
para('Tham số C kiểm soát sự đánh đổi giữa độ rộng biên (margin) và lỗi phân loại: C lớn → ít chấp nhận vi phạm margin, dễ overfit; C nhỏ → margin rộng hơn, tổng quát hóa tốt hơn. Tham số gamma trong RBF kiểm soát phạm vi ảnh hưởng của từng mẫu huấn luyện: gamma lớn → biên quyết định phức tạp, dễ overfit; gamma nhỏ → biên mượt hơn.')
para('Trong thực nghiệm, cả Linear SVM và RBF SVM đều sử dụng class_weight=\'balanced\' để xử lý mất cân bằng lớp (tỷ lệ dương ~15.19%). Linear SVM tìm kiếm trên C ∈ {0.01, 0.1, 1, 10, 100}, đạt kết quả tốt nhất tại C = 0.01 (CV ROC-AUC = 0.7300 ± 0.0286). RBF SVM tìm kiếm trên 20 tổ hợp gồm C ∈ {0.1, 1, 10, 100} và gamma ∈ {scale, 0.001, 0.01, 0.1, 1}, đạt kết quả tốt nhất tại C = 1, gamma = 0.01 (CV ROC-AUC = 0.7325 ± 0.0296).')
para('Ưu điểm: hiệu quả trong không gian nhiều chiều, tối đa hóa biên phân tách, linh hoạt với kernel trick cho dữ liệu phi tuyến. Hạn chế: chi phí tính toán cao với dữ liệu lớn, nhạy với lựa chọn C và gamma, khó diễn giải trực tiếp.')

add_heading('3.4. GridSearchCV và Tinh chỉnh siêu tham số', level=2)
para('GridSearchCV là phương pháp tìm kiếm vét cạn trên không gian siêu tham số được chỉ định, đánh giá từng tổ hợp thông qua Cross-Validation và chọn ra tổ hợp đạt chỉ số tốt nhất. Quá trình này chỉ thực hiện trên tập huấn luyện (train), tuyệt đối không chạm đến tập kiểm tra (test) nhằm tránh rò rỉ dữ liệu.')
para('Trong thực nghiệm, GridSearchCV được kết hợp với StratifiedKFold (n_splits=5, shuffle=True, random_state=42) và tối ưu theo ROC-AUC cho các mô hình k-NN, Linear SVM và RBF SVM. Trong đó, các mô hình hỗ trợ trọng số lớp (Logistic Regression Baseline, Linear SVM và RBF SVM) sử dụng class_weight=\'balanced\' để xử lý mất cân bằng dữ liệu; riêng k-NN không hỗ trợ tham số class_weight nên được đánh giá với weights ∈ {uniform, distance}.')

add_heading('3.5. Stratified 5-Fold Cross-Validation', level=2)
para('Cross-Validation (CV) chia dữ liệu thành k folds, huấn luyện trên k-1 fold và đánh giá trên fold còn lại, lặp lại k lần để mỗi fold đều được dùng làm tập kiểm tra đúng một lần. Stratified K-Fold giữ tỷ lệ nhãn lớp dương/âm tương tự giữa các fold, quan trọng đối với dữ liệu mất cân bằng lớp.')
para('Trong thực nghiệm: StratifiedKFold(n_splits=5, shuffle=True, random_state=42), chỉ số tối ưu là ROC-AUC. CV cung cấp ước lượng tổng quát hóa ổn định và độ lệch chuẩn phản ánh sự biến động giữa các fold.')

add_heading('3.6. Learning Curve', level=2)
para('Learning Curve vẽ điểm số mô hình (train và CV) theo hàm kích thước tập huấn luyện. Nó giúp chẩn đoán overfitting (khoảng cách lớn giữa train và CV) và underfitting (cả hai điểm số đều thấp).')
para('Nếu train score cao còn CV score thấp → overfit. Nếu cả hai thấp và gần nhau → underfit. Nếu cả hai cao và gần nhau → mô hình học tốt và tổng quát hóa tốt.')

add_heading('3.7. Validation Curve', level=2)
para('Validation Curve vẽ điểm số CV theo giá trị của một siêu tham số (ví dụ: C, gamma, n_neighbors), giữ các tham số khác cố định. Nó giúp chọn giá trị tối ưu của siêu tham số và nhận diện khu vực overfit/underfit.')
para('Ví dụ: Validation Curve của Linear SVM theo tham số C cho thấy điểm số CV thay đổi như thế nào khi C tăng từ 0.001 đến 1000. Validation Curve của RBF SVM theo C (với gamma cố định ở 0.01) cho thấy ảnh hưởng của C đối với ROC-AUC.')

add_heading('3.8. ROC-AUC', level=2)
para('ROC-AUC (Receiver Operating Characteristic - Area Under Curve) đo lường khả năng phân loại của mô hình qua các ngưỡng quyết định khác nhau. AUC = 1 là phân loại hoàn hảo, AUC = 0.5 là ngẫu nhiên. ROC-AUC phù hợp với dữ liệu mất cân bằng lớp vì không phụ thuộc vào một ngưỡng cố định.')

add_heading('3.9. Mất cân bằng lớp và class_weight=\'balanced\'', level=2)
para('Tập dữ liệu Framingham có tỷ lệ lớp dương (TenYearCHD=1) khoảng 15%, lớp âm khoảng 85% → mất cân bằng lớp. Mô hình thiên về lớp đa số có thể đạt Accuracy cao nhưng Recall lớp dương rất thấp.')
para('class_weight=\'balanced\' điều chỉnh trọng số lớp ngược với tần suất: lớp thiểu số nhận trọng số cao hơn, lớp đa số nhận trọng số thấp hơn. Điều này giúp hàm mất mát phạt nghiêm trọng hơn khi sai dự đoán lớp dương, cải thiện Recall và F1-Score cho lớp thiểu số mà không làm giảm quá nhiều Accuracy.')

# ---------------- Chapter 4.1 ----------------
add_heading('Chương 4. Kết quả thực nghiệm và đánh giá', level=1)
add_heading('4.1. Kết quả thực nghiệm và đánh giá các mô hình Logistic Regression, k-NN và SVM', level=2)

add_heading('4.1.1. Phương pháp thực nghiệm', level=3)
para('Dữ liệu sử dụng là Framingham Heart Study (03_SourceCode/data/framingham.csv). Biến mục tiêu là TenYearCHD (nguy cơ bệnh tim mạch vành trong 10 năm). Dữ liệu được chia train/test theo tỷ lệ 80/20 với random_state=42 và stratify theo biến mục tiêu (3.392 mẫu Train, 848 mẫu Test).')
para('Tiền xử lý theo Pipeline chuẩn của TV1 (src/features.py): tạo 3 đặc trưng lâm sàng mới (pulse_pressure, MAP, age_cigs_interaction), điền giá trị thiếu (Median cho 11 biến số, Mode cho 7 biến phân loại) và chuẩn hóa (StandardScaler) cho các đặc trưng số, đóng gói trong Scikit-learn Pipeline (ColumnTransformer) để tuyệt đối tránh rò rỉ dữ liệu (Data Leakage).')
para('Đánh giá: Stratified 5-Fold Cross-Validation (StratifiedKFold, n_splits=5, shuffle=True, random_state=42), tối ưu theo ROC-AUC. Sử dụng GridSearchCV cho k-NN, Linear SVM và RBF SVM. Môi trường thực nghiệm: Python, Scikit-learn, Pandas, NumPy, Matplotlib/Seaborn.')

add_heading('4.1.2. Logistic Regression Baseline', level=3)
add_table(
    ['Mô hình', 'CV ROC-AUC (Mean±Std)', 'Test ROC-AUC', 'Test Recall', 'Test F1', 'Test Precision', 'Test Accuracy'],
    [
        ['Logistic Regression', '0.7307±0.0302', '0.7002', '0.5969', '0.3557', '0.2533', '0.6710'],
    ],
    'Bảng 4.1. Kết quả Baseline Logistic Regression (C=1.0, class_weight=\'balanced\', max_iter=1000).'
)
para('Cấu hình: LogisticRegression(C=1.0, class_weight=\'balanced\', random_state=42, max_iter=1000) trong Pipeline với bộ tiền xử lý TV1. Trên 5-Fold CV đạt ROC-AUC = 0.7307 ± 0.0302. Trên tập Test Holdout: ROC-AUC = 0.7002, Recall = 0.5969 (phát hiện 77/129 ca dương tính), F1 = 0.3557, Precision = 0.2533, Accuracy = 0.6710. Mô hình Baseline đạt sự cân bằng ổn định và phát hiện tốt nhóm nguy cơ cao hơn hẳn k-NN, làm mốc chuẩn để đối sánh các mô hình phức tạp hơn.')
add_image(os.path.join(FIGS, 'baseline_roc_curve.png'), 'Hình 4.1. ROC Curve - Logistic Regression Baseline (Test set).', width=5.0)
add_image(os.path.join(FIGS, 'baseline_confusion_matrix.png'), 'Hình 4.2. Ma trận nhầm lẫn - Logistic Regression Baseline.', width=5.0)

add_heading('4.1.3. Tối ưu k-NN', level=3)
para('Không gian tìm kiếm: n_neighbors ∈ {3, 5, 7, 9, 11, 15, 21}, weights ∈ {uniform, distance}, metric = minkowski, p ∈ {1, 2}. Tổng 28 tổ hợp, đánh giá qua GridSearchCV 5-fold.')
para('Kết quả tốt nhất: n_neighbors = 21, weights = distance, p = 2 (Euclidean), CV ROC-AUC = 0.6913 ± 0.0385. Trên tập Test: ROC-AUC = 0.6303, Recall = 0.0310 (chỉ phát hiện 4/129 ca dương tính), F1 = 0.0567, Precision = 0.3333, Accuracy = 0.8432.')
para('Giá trị k lớn (21) và trọng số theo khoảng cách giúp bề mặt quyết định mượt hơn, nhưng Recall rất thấp do dữ liệu mất cân bằng lớp và k-NN không hỗ trợ trọng số lớp nên bị chi phối bởi lớp đa số.')

add_heading('4.1.4. Tối ưu Linear SVM', level=3)
para('Kernel tuyến tính, C ∈ {0.01, 0.1, 1, 10, 100}, class_weight = \'balanced\'. Kết quả tốt nhất tại C = 0.01, CV ROC-AUC = 0.7300 ± 0.0286. Trên tập Test: ROC-AUC = 0.6966, Recall = 0.6202 (phát hiện 80/129 ca dương tính), F1 = 0.3524, Precision = 0.2462, Accuracy = 0.6533.')

add_heading('4.1.5. Tối ưu RBF SVM', level=3)
para('Kernel RBF, không gian tìm kiếm 20 tổ hợp gồm C ∈ {0.1, 1, 10, 100}, gamma ∈ {scale, 0.001, 0.01, 0.1, 1}, class_weight = \'balanced\'. Kết quả tốt nhất tại C = 1, gamma = 0.01, CV ROC-AUC = 0.7325 ± 0.0296. Trên tập Test: ROC-AUC = 0.7004, Recall = 0.6822, F1 = 0.3834, Precision = 0.2667, Accuracy = 0.6663.')
para('Việc áp dụng class_weight = \'balanced\' giúp RBF SVM khắc phục hiệu quả tình trạng lệch về lớp đa số (tỷ lệ dương ~15.19%). Trên tập Test, mô hình đạt TP = 88 và FN = 41 (phát hiện được 88/129 ca có nguy cơ mắc bệnh tim trong 10 năm), trở thành mô hình nhạy nhất với lớp dương trong nhóm thuật toán do TV2 phụ trách.')

add_heading('4.1.6. So sánh mô hình', level=3)
rows = [
    ['Logistic Regression', '0.7307±0.0302', '0.7002', '0.6816±0.0390', '0.5969', '0.3893±0.0320', '0.3557', '0.2728±0.0264', '0.2533', '0.6740±0.0288', '0.6710'],
    ['k-NN', '0.6913±0.0385', '0.6303', '0.0388±0.0194', '0.0310', '0.0713±0.0335', '0.0567', '0.5371±0.1288', '0.3333', '0.8491±0.0022', '0.8432'],
    ['Linear SVM', '0.7300±0.0286', '0.6966', '0.7049±0.0419', '0.6202', '0.3854±0.0312', '0.3524', '0.2654±0.0244', '0.2462', '0.6574±0.0281', '0.6533'],
    ['RBF SVM', '0.7325±0.0296', '0.7004', '0.6893±0.0319', '0.6822', '0.3874±0.0244', '0.3834', '0.2695±0.0192', '0.2667', '0.6683±0.0207', '0.6663'],
]
add_table(
    ['Mô hình', 'CV ROC-AUC', 'Test ROC-AUC', 'CV Recall', 'Test Recall', 'CV F1', 'Test F1', 'CV Precision', 'Test Precision', 'CV Acc', 'Test Acc'],
    rows,
    'Bảng 4.2. So sánh đầy đủ 4 mô hình (5-fold CV vs Holdout Test).',
    widths=[1.0,0.85,0.7,0.7,0.6,0.6,0.6,0.7,0.7,0.6,0.6]
)
para('RBF SVM đạt Test ROC-AUC cao nhất (0.7004), vượt Linear SVM (0.6966) và Logistic Regression (0.7002). RBF SVM cũng có Recall cao nhất (0.6822), phù hợp bài toán sàng lọc nguy cơ tim mạch. Logistic Regression vẫn ổn định và Recall cao (0.5969). k-NN đạt Accuracy cao (0.8432) nhưng Recall rất thấp (0.0310), thiên về lớp đa số.')

# Comparison figures: roc_curve_comparison + confusion_matrices_all
add_image(os.path.join(FIGS, 'roc_curve_comparison.png'), 'Hình 4.3. Đường cong ROC so sánh 4 mô hình (Test set).', width=5.5)
add_image(os.path.join(FIGS, 'confusion_matrices_all.png'), 'Hình 4.4. Ma trận nhầm lẫn so sánh 4 mô hình (Test set).', width=5.5)

add_heading('4.1.7. Phân tích Learning Curve', level=3)
for idx, (name, f) in enumerate([('Logistic Regression','baseline_learning_curve.png'),('k-NN','knn_learning_curve.png'),('Linear SVM','svm_linear_learning_curve.png'),('RBF SVM','svm_rbf_learning_curve.png')], start=5):
    add_image(os.path.join(FIGS, f), f'Hình 4.{idx}. Learning Curve - {name}.', width=5.5)
para('Learning Curve biểu diễn điểm ROC-AUC trên tập huấn luyện và tập thẩm định chéo (CV) theo kích thước tập huấn luyện. Logistic Regression: khoảng cách nhỏ giữa đường training và CV → ít overfit, tổng quát hóa tốt. k-NN: điểm training đạt ~1.0 (do weights=\'distance\') trong khi CV chỉ đạt ~0.69 → có hiện tượng overfitting và hạn chế khả năng khái quát hóa. Linear SVM: hai đường bám sát nhau và ổn định ở mức C = 0.01. RBF SVM: với cấu hình C = 1, gamma = 0.01 và class_weight = \'balanced\', đường training và CV hội tụ gần nhau, chứng tỏ mô hình học tốt đặc trưng của lớp dương mà không bị overfitting hay underfitting nghiêm trọng.')

add_heading('4.1.8. Phân tích Validation Curve', level=3)
add_image(os.path.join(FIGS, 'knn_validation_curve.png'), 'Hình 4.9. Validation Curve - k-NN theo siêu tham số n_neighbors.', width=5.5)
add_image(os.path.join(FIGS, 'svm_linear_validation_curve.png'), 'Hình 4.10. Validation Curve - Linear SVM theo siêu tham số C.', width=5.5)
add_image(os.path.join(FIGS, 'svm_rbf_validation_curve.png'), 'Hình 4.11. Validation Curve - RBF SVM theo siêu tham số C (gamma = 0.01).', width=5.5)
para('Validation Curve minh họa tác động của siêu tham số chủ chốt lên điểm ROC-AUC: với k-NN, CV score tăng dần khi n_neighbors tăng từ 1 lên vùng 15–25 (chọn tối ưu n_neighbors = 21 trong lưới tìm kiếm); với Linear SVM, CV score đạt đỉnh ở C = 0.01 rồi giảm nhẹ khi C quá lớn; với RBF SVM (cố định gamma = 0.01), CV score đạt đỉnh tại C = 1, xác nhận cấu hình C = 1, gamma = 0.01, class_weight = \'balanced\' là tối ưu trên tập dữ liệu này.')

add_heading('4.1.9. Thảo luận và kết luận', level=3)
para('RBF SVM là mô hình đạt hiệu quả cao nhất trong nhóm thuật toán do TV2 phụ trách với Test ROC-AUC = 0.7004, Test Recall = 0.6822 và Test F1 = 0.3834, phù hợp cho bài toán sàng lọc nguy cơ tim mạch nhờ khả năng giảm thiểu ca bỏ sót (False Negative = 41). Logistic Regression Baseline giữ vai trò mốc đối chiếu ổn định (Test ROC-AUC = 0.7002, Recall = 0.5969), trong khi Linear SVM đạt Test ROC-AUC = 0.6966 và Recall = 0.6202. Ngược lại, k-NN tuy có Accuracy tổng thể cao (0.8432) nhưng Recall lớp dương rất thấp (0.0310), không đáp ứng mục tiêu sàng lọc bệnh. Việc kết hợp Pipeline tiền xử lý chuẩn của TV1 cùng tham số class_weight = \'balanced\' cho phép các mô hình phân tách tuyến tính/phi tuyến xử lý tốt mất cân bằng lớp (~15.19%), đảm bảo kết quả nhất quán giữa Cross-Validation và Holdout Test. Kết quả hiện tại phục vụ mục đích học thuật và sàng lọc tham khảo ban đầu, không thay thế chẩn đoán lâm sàng.')

# References
add_heading('Tài liệu tham khảo', level=1)
refs = [
    'Cortes, C., & Vapnik, V. (1995). Support-Vector Networks. Machine Learning, 20(3), 273-297.',
    'Cover, T., & Hart, P. (1967). Nearest Neighbor Pattern Classification. IEEE Transactions on Information Theory, 13(1), 21-27.',
    'Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830.',
    'Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). Applied Logistic Regression (3rd ed.). Wiley.',
]
for r in refs:
    para(r, size=12)

doc.save(OUT)
print('saved', OUT)
