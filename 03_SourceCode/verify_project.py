# -*- coding: utf-8 -*-
"""
verify_project.py - Script kiểm tra toàn bộ dự án & hỗ trợ đóng gói file nộp
Chức năng kiểm chuẩn:
  1. Rà soát cấu trúc 4 thư mục bắt buộc: 01_Report, 02_Slide, 03_SourceCode, 04_Video_Demo
  2. Kiểm thử tự động module src/features.py & Pipeline chống Data Leakage
  3. Kiểm tra cú pháp Python & phát hiện đường dẫn tuyệt đối (hardcoded path)
  4. Kiểm tra tính hợp lệ cấu trúc Notebook (.ipynb) và độ phân giải biểu đồ (dpi=300)
  5. Kiểm tra khả năng nạp các mô hình .joblib đã lưu & tổng hợp trạng thái hồ sơ nộp bài
  6. (Tùy chọn --package) Nén sạch 4 thư mục chuẩn thành file ZIP
"""

import argparse
import json
import os
import py_compile
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE_DIR = Path(__file__).resolve().parent
ROOT_DIR = SOURCE_DIR.parent

if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))


def check_folder_structure():
    print("\n[1] KIỂM TRA CẤU TRÚC 4 THƯ MỤC CHUẨN")
    required_dirs = ["01_Report", "02_Slide", "03_SourceCode", "04_Video_Demo"]
    ok = True
    for d in required_dirs:
        p = ROOT_DIR / d
        exists = p.is_dir()
        status = "OK" if exists else "THIẾU"
        print(f"  - {d:15s}: {status}")
        if not exists:
            ok = False

    core_files = [
        ROOT_DIR / "README.md",
        ROOT_DIR / "requirements.txt",
        ROOT_DIR / "01_Report" / "Bao_cao_BTL_Nhom02.docx",
        ROOT_DIR / "01_Report" / "Bao_cao_BTL_Nhom02.pdf",
        ROOT_DIR / "02_Slide" / "Slide_Thuyet_trinh_Nhom02.pptx",
        ROOT_DIR / "02_Slide" / "Slide_Thuyet_trinh_Nhom02.pdf",
        SOURCE_DIR / "data" / "framingham.csv",
        SOURCE_DIR / "data" / "new_patients.csv",
        SOURCE_DIR / "src" / "__init__.py",
        SOURCE_DIR / "src" / "features.py",
        SOURCE_DIR / "notebooks" / "01_EDA_Preprocessing.ipynb",
        SOURCE_DIR / "notebooks" / "02_Modeling_Evaluation.ipynb",
        SOURCE_DIR / "models" / "preprocessor_pipeline.joblib",
        SOURCE_DIR / "models" / "best_model.joblib",
        SOURCE_DIR / "predict.py",
        SOURCE_DIR / "app.py",
        SOURCE_DIR / "requirements.txt",
        SOURCE_DIR / "README.md",
    ]
    for f in core_files:
        exists = f.is_file()
        rel = f.relative_to(ROOT_DIR)
        if not exists:
            print(f"  - [LỖI] Thiếu file cốt lõi: {rel}")
            ok = False
    if ok:
        print("  -> Đạt: Toàn bộ 4 thư mục chuẩn và tệp cốt lõi đều đầy đủ.")
    return ok


def check_pipeline_and_data():
    print("\n[2] KIỂM THỬ MODULE SRC/FEATURES.PY & PIPELINE CHỐNG DATA LEAKAGE")
    from src.features import (
        ALL_FEATURES,
        CATEGORICAL_FEATURES,
        NUMERIC_FEATURES,
        create_features,
        get_preprocessor_pipeline,
        load_and_split_data,
    )

    csv_path = SOURCE_DIR / "data" / "framingham.csv"
    df = pd.read_csv(csv_path)
    assert df.shape == (4240, 16), f"Kích thước dữ liệu bất thường: {df.shape}"
    assert len(NUMERIC_FEATURES) == 11 and len(CATEGORICAL_FEATURES) == 7
    assert len(ALL_FEATURES) == 18

    df_fe = create_features(df)
    for col in ["pulse_pressure", "MAP", "age_cigs_interaction"]:
        assert col in df_fe.columns, f"Thiếu đặc trưng mới: {col}"

    X_train, X_test, y_train, y_test = load_and_split_data(
        data_path=str(csv_path), test_size=0.2, random_state=42
    )
    assert X_train.shape == (3392, 15) and X_test.shape == (848, 15)

    pipe = get_preprocessor_pipeline()
    pipe.fit(X_train, y_train)
    X_tr_proc = pipe.transform(X_train)
    X_te_proc = pipe.transform(X_test)
    assert X_tr_proc.shape == (3392, 18) and X_te_proc.shape == (848, 18)
    assert np.isnan(X_tr_proc).sum() == 0 and np.isnan(X_te_proc).sum() == 0

    print(f"  -> Data: {df.shape} | Train: {X_train.shape} (CHD={y_train.mean():.4f}) | Test: {X_test.shape} (CHD={y_test.mean():.4f})")
    print("  -> Pipeline output: Train (3392, 18), Test (848, 18), 0 NaN. ĐẠT CHUẨN 100%!")
    return True


def check_python_scripts():
    print("\n[3] KIỂM TRA CÚ PHÁP PYTHON & ĐƯỜNG DẪN TƯƠNG ĐỐI")
    py_files = sorted(SOURCE_DIR.rglob("*.py"))
    hardcoded_pattern = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+")
    ok = True
    for pf in py_files:
        if "__pycache__" in pf.parts:
            continue
        py_compile.compile(str(pf), doraise=True)
        txt = pf.read_text(encoding="utf-8", errors="ignore")
        if hardcoded_pattern.search(txt):
            print(f"  - [CẢNH BÁO] Phát hiện đường dẫn tuyệt đối trong: {pf.relative_to(ROOT_DIR)}")
            ok = False
    print(f"  -> Đã kiểm tra cú pháp {len(py_files)} file .py: Không lỗi cú pháp" + (" và không có đường dẫn tuyệt đối." if ok else "."))
    return ok


def check_notebooks_and_figures():
    print("\n[4] KIỂM TRA NOTEBOOK (.ipynb) & ĐỘ PHÂN GIẢI BIỂU ĐỒ (dpi=300)")
    nb_dir = SOURCE_DIR / "notebooks"
    ok = True
    for nb_path in sorted(nb_dir.glob("*.ipynb")):
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        cells = nb.get("cells", [])
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        with_out = [c for c in code_cells if c.get("outputs")]
        has_err = any(
            o.get("output_type") == "error"
            for c in code_cells
            for o in c.get("outputs", [])
        )
        print(f"  - {nb_path.name:38s}: {len(cells):2d} cells | {len(with_out)}/{len(code_cells)} code cells có output | Lỗi={has_err}")
        if has_err:
            ok = False

    fig_dir = nb_dir / "figures"
    if fig_dir.is_dir():
        pngs = sorted(fig_dir.glob("*.png"))
        low_dpi = []
        try:
            from PIL import Image
            for png in pngs:
                im = Image.open(png)
                dpi = im.info.get("dpi", (0, 0))
                if min(dpi) < 299:
                    low_dpi.append((png.name, dpi))
            print(f"  - Tổng số biểu đồ PNG: {len(pngs)} | Dưới 300 dpi: {len(low_dpi)}")
        except ImportError:
            print(f"  - Tổng số biểu đồ PNG: {len(pngs)} (bỏ qua kiểm tra DPI do thiếu Pillow)")
    return ok


def check_models_and_lms_readiness():
    print("\n[5] KIỂM TRA MÔ HÌNH (.joblib) & TRẠNG THÁI HỒ SƠ NỘP BÀI (NHÓM 02)")
    import joblib
    import sklearn
    from src.features import RAW_INPUT_FEATURES

    print(f"  - Phiên bản scikit-learn đang chạy: {sklearn.__version__}")
    probe_df = pd.DataFrame([{
        "male": 1, "age": 58, "education": 2.0, "currentSmoker": 1, "cigsPerDay": 20.0,
        "BPMeds": 0.0, "prevalentStroke": 0, "prevalentHyp": 1, "diabetes": 0,
        "totChol": 240.0, "sysBP": 155.0, "diaBP": 92.0, "BMI": 27.0, "heartRate": 78.0, "glucose": 90.0,
    }], columns=RAW_INPUT_FEATURES)

    model_dir = SOURCE_DIR / "models"
    ok_models = True
    for jf in sorted(model_dir.glob("*.joblib")):
        if jf.name == "best_xgb.joblib":
            import importlib.util
            if importlib.util.find_spec("xgboost") is None:
                print(f"  - [TÙY CHỌN] {jf.name:28s}: bỏ qua kiểm thử vì chưa cài gói 'xgboost' (bảo toàn bản gốc sklearn 1.5.2)")
                continue
        try:
            obj = joblib.load(jf)
            if jf.name == "preprocessor_pipeline.joblib":
                out = obj.transform(probe_df)
                assert out.shape == (1, 18)
                print(f"  - Nạp & transform OK  {jf.name:30s}: {type(obj).__name__} -> {out.shape}")
            else:
                pred = int(obj.predict(probe_df)[0])
                prob = float(obj.predict_proba(probe_df)[0, 1]) if hasattr(obj, "predict_proba") else None
                print(f"  - Nạp & suy luận OK   {jf.name:30s}: {type(obj).__name__} (pred={pred}, prob={prob:.4f})")
        except ModuleNotFoundError as exc:
            print(f"  - [TÙY CHỌN] {jf.name}: thiếu gói mở rộng tùy chọn ({exc.name})")
        except Exception as exc:
            print(f"  - [LỖI] {jf.name}: {type(exc).__name__}: {exc}")
            ok_models = False

    rep_docx = (ROOT_DIR / "01_Report" / "Bao_cao_BTL_Nhom02.docx").is_file()
    rep_pdf = (ROOT_DIR / "01_Report" / "Bao_cao_BTL_Nhom02.pdf").is_file()
    slide_pptx = (ROOT_DIR / "02_Slide" / "Slide_Thuyet_trinh_Nhom02.pptx").is_file()
    slide_pdf = (ROOT_DIR / "02_Slide" / "Slide_Thuyet_trinh_Nhom02.pdf").is_file()
    best_model = (SOURCE_DIR / "models" / "best_model.joblib").is_file()
    sample_csv = (SOURCE_DIR / "data" / "new_patients.csv").is_file()
    app_py = (SOURCE_DIR / "app.py").is_file()
    videos = [p for p in (ROOT_DIR / "04_Video_Demo").iterdir() if p.name != ".gitkeep"]

    print("\n  === TỔNG HỢP TRẠNG THÁI HỒ SƠ NHÓM 02 ===")
    print(f"  - Báo cáo Word (Bao_cao_BTL_Nhom02.docx)          : {'ĐÃ XONG' if rep_docx else 'CHƯA CÓ'}")
    print(f"  - Báo cáo PDF  (Bao_cao_BTL_Nhom02.pdf)           : {'ĐÃ XONG' if rep_pdf else 'CHƯA CÓ'}")
    print(f"  - Slide PPTX   (Slide_Thuyet_trinh_Nhom02.pptx)   : {'ĐÃ XONG' if slide_pptx else 'CHƯA CÓ'}")
    print(f"  - Slide PDF    (Slide_Thuyet_trinh_Nhom02.pdf)    : {'ĐÃ XONG' if slide_pdf else 'CHƯA CÓ'}")
    print(f"  - Mô hình tốt nhất (models/best_model.joblib)     : {'ĐÃ XONG' if best_model else 'CHƯA CÓ'}")
    print(f"  - Dữ liệu mẫu CLI  (data/new_patients.csv)        : {'ĐÃ XONG' if sample_csv else 'CHƯA CÓ'}")
    print(f"  - Webapp Demo Streamlit (03_SourceCode/app.py)    : {'ĐÃ XONG' if app_py else 'CHƯA CÓ'}")
    print(f"  - Video Demo (04_Video_Demo/)                     : {'ĐÃ XONG' if videos else 'CHƯA CÓ (khuyến khích bổ sung)'}")
    return ok_models


def package_lms_zip(output_zip: Path):
    print(f"\n[6] ĐÓNG GÓI FILE NỘP: {output_zip}")
    include_roots = ["01_Report", "02_Slide", "03_SourceCode", "04_Video_Demo", "README.md", "requirements.txt"]
    exclude_parts = {"__pycache__", ".ipynb_checkpoints", ".git", ".venv", "venv"}

    count = 0
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in include_roots:
            target = ROOT_DIR / item
            if not target.exists():
                continue
            if target.is_file():
                zf.write(target, arcname=item)
                count += 1
            else:
                for p in sorted(target.rglob("*")):
                    if p.is_dir():
                        continue
                    if any(part in exclude_parts for part in p.parts):
                        continue
                    if p.name.startswith("~$") or p.suffix in {".pyc", ".tmp"}:
                        continue
                    zf.write(p, arcname=str(p.relative_to(ROOT_DIR)))
                    count += 1
    print(f"  -> Đã đóng gói {count} tệp tin vào {output_zip} ({output_zip.stat().st_size / (1024*1024):.2f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Kiểm tra và đóng gói dự án BTL Học Máy - Framingham")
    parser.add_argument("--package", type=str, default=None, help="Đường dẫn file .zip đầu ra để đóng gói")
    args = parser.parse_args()

    print("=" * 72)
    print("KIỂM TRA TOÀN DIỆN DỰ ÁN BTL HỌC MÁY - FRAMINGHAM")
    print("=" * 72)

    s1 = check_folder_structure()
    s2 = check_pipeline_and_data()
    s3 = check_python_scripts()
    s4 = check_notebooks_and_figures()
    s5 = check_models_and_lms_readiness()

    if args.package:
        package_lms_zip(Path(args.package))

    print("\n" + "=" * 72)
    if s1 and s2 and s3 and s4 and s5:
        print(">>> KẾT LUẬN KIỂM TRA: MÃ NGUỒN & CẤU TRÚC ĐẠT CHUẨN! <<<")
    else:
        print(">>> KẾT LUẬN KIỂM TRA: CÒN CẢNH BÁO / LỖI CẦN XEM XÉT Ở TRÊN! <<<")
        sys.exit(1)
    print("=" * 72)


if __name__ == "__main__":
    main()
