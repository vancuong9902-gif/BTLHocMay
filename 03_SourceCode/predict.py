"""
predict.py - Script nhận diện / suy luận mẫu dữ liệu mới
Dự đoán nguy cơ mắc bệnh tim mạch vành (CHD) trong 10 năm
Sử dụng mô hình đã huấn luyện từ bộ dữ liệu Framingham Heart Study
"""

import argparse
import os
import sys
import joblib
import numpy as np
import pandas as pd

# Đảm bảo thêm 03_SourceCode vào sys.path trước khi import src.features
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Đăng ký custom transformer (HeartDiseaseFeatureEngineer) vào namespace để joblib unpickle được Pipeline
try:
    import src.features
    from src.features import classify_risk_tier, create_features, load_model_safe
except ImportError:
    classify_risk_tier = None
    create_features = None
    load_model_safe = None


# Đường dẫn mặc định đến mô hình và scaler (tùy chọn)
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.joblib")

# Danh sách các đặc trưng (features) theo thứ tự
FEATURE_NAMES = [
    "male", "age", "education", "currentSmoker", "cigsPerDay",
    "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes",
    "totChol", "sysBP", "diaBP", "BMI", "heartRate", "glucose"
]


def load_model(model_path=None, scaler_path=None):
    """Tải mô hình (và scaler nếu có)."""
    m_path = model_path or MODEL_PATH
    s_path = scaler_path or SCALER_PATH

    if not os.path.exists(m_path):
        print(f"[LỖI] Không tìm thấy mô hình tại: {m_path}")
        print("Vui lòng chạy notebook 02_Modeling_Evaluation.ipynb trước để huấn luyện và lưu mô hình.")
        sys.exit(1)

    model = load_model_safe(m_path) if load_model_safe is not None else joblib.load(m_path)
    scaler = joblib.load(s_path) if (s_path and os.path.exists(s_path)) else None
    print("[OK] Đã tải mô hình thành công!" + (" (kèm scaler)" if scaler is not None else " (pipeline tự xử lý)"))
    return model, scaler


def _prepare_model_input(model, df_features: pd.DataFrame, scaler=None):
    """Chuẩn bị dữ liệu đầu vào phù hợp với pipeline hoặc scaler + estimator."""
    # Nếu best_model là Pipeline có bước feature engineering nhận DataFrame có tên cột,
    # ưu tiên truyền trực tiếp DataFrame gốc.
    if hasattr(model, "named_steps"):
        return df_features
    if scaler is not None:
        return scaler.transform(df_features)
    return df_features


def predict_single(model, scaler, threshold=None):
    """Nhập thông tin bệnh nhân từ bàn phím và dự đoán."""
    print("\n" + "=" * 50)
    print("NHẬP THÔNG TIN BỆNH NHÂN")
    print("=" * 50)

    try:
        data = {}
        data["male"] = int(input("Giới tính (1: Nam, 0: Nữ): "))
        data["age"] = int(input("Tuổi: "))
        data["education"] = float(input("Trình độ học vấn (1-4): "))
        data["currentSmoker"] = int(input("Đang hút thuốc (1: Có, 0: Không): "))
        data["cigsPerDay"] = float(input("Số điếu thuốc/ngày: "))
        data["BPMeds"] = float(input("Dùng thuốc huyết áp (1: Có, 0: Không): "))
        data["prevalentStroke"] = int(input("Tiền sử đột quỵ (1: Có, 0: Không): "))
        data["prevalentHyp"] = int(input("Tiền sử tăng huyết áp (1: Có, 0: Không): "))
        data["diabetes"] = int(input("Tiểu đường (1: Có, 0: Không): "))
        data["totChol"] = float(input("Tổng cholesterol (mg/dL): "))
        data["sysBP"] = float(input("Huyết áp tâm thu (mmHg): "))
        data["diaBP"] = float(input("Huyết áp tâm trương (mmHg): "))
        data["BMI"] = float(input("Chỉ số BMI: "))
        data["heartRate"] = float(input("Nhịp tim (nhịp/phút): "))
        data["glucose"] = float(input("Đường huyết (mg/dL): "))
    except (ValueError, KeyboardInterrupt):
        print("\n[LỖI] Dữ liệu không hợp lệ.")
        return

    df_input = pd.DataFrame([data], columns=FEATURE_NAMES)
    X_ready = _prepare_model_input(model, df_input, scaler=scaler)

    probability = model.predict_proba(X_ready)[0] if hasattr(model, "predict_proba") else None
    eff_thr = threshold if threshold is not None else 0.15
    if threshold is not None and probability is not None:
        prediction = int(probability[1] >= threshold)
    else:
        prediction = int(model.predict(X_ready)[0])

    print("\n" + "=" * 50)
    print("KẾT QUẢ DỰ ĐOÁN")
    print("=" * 50)
    if create_features is not None:
        fe = create_features(df_input).iloc[0]
        print(
            f"Chỉ số FE tự sinh: pulse_pressure={fe['pulse_pressure']:.1f} mmHg | "
            f"MAP={fe['MAP']:.1f} mmHg | age_cigs_interaction={fe['age_cigs_interaction']:.0f}"
        )
    if prediction == 1:
        print("⚠️  CÓ NGUY CƠ mắc bệnh tim mạch trong 10 năm")
    else:
        print("✅  KHÔNG có nguy cơ mắc bệnh tim mạch trong 10 năm")
    if probability is not None:
        prob_pos = float(probability[1])
        print(f"Xác suất KHÔNG mắc bệnh: {probability[0]:.2%}")
        print(f"Xác suất CÓ mắc bệnh:   {prob_pos:.2%}")
        if classify_risk_tier is not None:
            tier, rec = classify_risk_tier(prob_pos, threshold=eff_thr)
            print(f"Phân tầng nguy cơ (3 mức, ngưỡng={eff_thr:.2f}): {tier}")
            print(f"Khuyến nghị xử trí: {rec}")
    print("=" * 50)


def predict_from_csv(model, scaler, csv_path, threshold=None):
    """Dự đoán từ file CSV."""
    if not os.path.exists(csv_path):
        print(f"[LỖI] Không tìm thấy file: {csv_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    print(f"[OK] Đã tải {len(df)} mẫu từ {csv_path}")

    missing_cols = set(FEATURE_NAMES) - set(df.columns)
    if missing_cols:
        print(f"[LỖI] Thiếu các cột: {missing_cols}")
        sys.exit(1)

    X = df[FEATURE_NAMES]
    X_ready = _prepare_model_input(model, X, scaler=scaler)

    eff_thr = threshold if threshold is not None else 0.15
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_ready)[:, 1]
        if threshold is not None:
            predictions = (probabilities >= threshold).astype(int)
        else:
            predictions = model.predict(X_ready)
        df["TenYearCHD_Predicted"] = predictions
        df["CHD_Probability"] = probabilities.round(4)
        if classify_risk_tier is not None:
            tiers = [classify_risk_tier(float(p), threshold=eff_thr) for p in probabilities]
            df["Risk_Tier"] = [t[0] for t in tiers]
            df["Clinical_Recommendation"] = [t[1] for t in tiers]
    else:
        predictions = model.predict(X_ready)
        df["TenYearCHD_Predicted"] = predictions

    output_path = csv_path.replace(".csv", "_predictions.csv")
    df.to_csv(output_path, index=False)

    print(f"\n[OK] Kết quả đã lưu tại: {output_path}")
    print(f"Tổng mẫu: {len(df)}")
    print(f"Dự đoán CÓ nguy cơ: {predictions.sum()} ({predictions.mean():.2%})")
    print(f"Dự đoán KHÔNG nguy cơ: {(1 - predictions).sum()} ({(1 - predictions).mean():.2%})")
    if "Risk_Tier" in df.columns:
        counts = df["Risk_Tier"].value_counts().to_dict()
        print(
            "Phân tầng 3 mức: "
            f"Thấp={counts.get('Nguy cơ Thấp', 0)}, "
            f"Trung bình={counts.get('Nguy cơ Trung bình', 0)}, "
            f"Cao={counts.get('Nguy cơ Cao', 0)}"
        )
    if create_features is not None and len(df) > 0:
        fe0 = create_features(X.iloc[[0]]).iloc[0]
        p0_str = f" -> CHD_Probability = {df['CHD_Probability'].iloc[0]:.4f} ({df['Risk_Tier'].iloc[0]})" if "CHD_Probability" in df.columns else ""
        print(
            f"[Mẫu #1] age={int(X['age'].iloc[0])}, sysBP={X['sysBP'].iloc[0]:.0f}, diaBP={X['diaBP'].iloc[0]:.0f} "
            f"| pulse_pressure={fe0['pulse_pressure']:.1f}, MAP={fe0['MAP']:.1f}, age*cigs={fe0['age_cigs_interaction']:.0f}{p0_str}"
        )


def main():
    global MODEL_PATH, SCALER_PATH
    parser = argparse.ArgumentParser(
        description="Dự đoán nguy cơ bệnh tim mạch 10 năm - Framingham Heart Study"
    )
    parser.add_argument(
        "--csv", type=str, default=None,
        help="Đường dẫn file CSV chứa dữ liệu mới cần dự đoán"
    )
    parser.add_argument(
        "--model", type=str, default=MODEL_PATH,
        help="Đường dẫn đến file mô hình (.joblib)"
    )
    parser.add_argument(
        "--scaler", type=str, default=SCALER_PATH,
        help="Đường dẫn đến file scaler (.joblib, tùy chọn)"
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="Ngưỡng xác suất tùy chỉnh (mặc định None: dùng ngưỡng gốc của model.predict)"
    )

    args = parser.parse_args()

    MODEL_PATH = args.model
    SCALER_PATH = args.scaler

    model, scaler = load_model()

    if args.csv:
        predict_from_csv(model, scaler, args.csv, threshold=args.threshold)
    else:
        predict_single(model, scaler, threshold=args.threshold)


if __name__ == "__main__":
    main()
