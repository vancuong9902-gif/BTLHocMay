import os
import sys
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

# Đăng ký custom transformer (HeartDiseaseFeatureEngineer) để joblib nạp đúng Pipeline đã đóng gói
try:
    import src.features
    from src.features import classify_risk_tier, create_features, load_and_split_data, load_model_safe
except ImportError:
    classify_risk_tier = None
    create_features = None
    load_and_split_data = None
    load_model_safe = None

from predict import BASE_DIR, FEATURE_NAMES, MODEL_PATH, SCALER_PATH, _prepare_model_input

st.set_page_config(
    page_title="Dự báo Nguy cơ Bệnh Tim Mạch (10 năm) - Nhóm 02",
    layout="wide",
)

st.title("Sàng lọc & Dự báo Nguy cơ Mắc Bệnh Tim Mạch (10 năm)")
st.caption("Live Demo — Nhóm 02 (69CS1 & 69CS2) • Dữ liệu Framingham Heart Study (Mô hình tối ưu: RBF SVM Pipeline — Phục vụ học thuật, không thay thế chẩn đoán lâm sàng)")


@st.cache_resource
def load_artifacts(model_file: str, scaler_file: str):
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Không tìm thấy file mô hình: {model_file}")
    model = load_model_safe(model_file) if load_model_safe is not None else joblib.load(model_file)
    scaler = joblib.load(scaler_file) if (scaler_file and os.path.exists(scaler_file)) else None
    return model, scaler


def find_default_labeled_csv():
    candidates = [
        os.path.join(BASE_DIR, "framingham.csv"),
        os.path.join(BASE_DIR, "..", "framingham.csv"),
        os.path.join(BASE_DIR, "data", "framingham.csv"),
        os.path.join(BASE_DIR, "..", "data", "framingham.csv"),
    ]
    for path in candidates:
        norm = os.path.abspath(path)
        if os.path.exists(norm):
            return norm
    return ""


@st.cache_data
def evaluate_model_on_csv(_model, _scaler, csv_path: str, threshold: float, use_holdout_test: bool = True):
    if not csv_path or not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path)
    target_col = "TenYearCHD"
    if target_col not in df.columns or not set(FEATURE_NAMES).issubset(df.columns):
        return None

    if use_holdout_test and load_and_split_data is not None:
        _, X_eval, _, y_eval = load_and_split_data(data_path=csv_path, test_size=0.2, random_state=42)
        eval_features = X_eval[FEATURE_NAMES]
        y_true = y_eval.astype(int).to_numpy()
        eval_scope = "Holdout Test Set (20% = 848 mẫu)"
    else:
        clean_df = df.dropna(subset=[target_col]).copy()
        if len(clean_df) == 0:
            return None
        eval_features = clean_df[FEATURE_NAMES]
        y_true = clean_df[target_col].astype(int).to_numpy()
        eval_scope = f"Toàn bộ CSV ({len(clean_df)} mẫu)"

    X_ready = _prepare_model_input(_model, eval_features, scaler=_scaler)

    if hasattr(_model, "predict_proba"):
        y_prob = _model.predict_proba(X_ready)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)
        auc = float(roc_auc_score(y_true, y_prob))
        fpr, tpr, _ = roc_curve(y_true, y_prob)
    else:
        y_pred = _model.predict(X_ready).astype(int)
        y_prob = None
        auc = None
        fpr, tpr = None, None

    return {
        "n_samples": len(y_true),
        "eval_scope": eval_scope,
        "roc_auc": auc,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "fpr": fpr,
        "tpr": tpr,
        "y_prob": y_prob,
    }


def render_evaluation_section(model, scaler, eval_csv_path: str, threshold: float, use_holdout_test: bool, patient_prob=None):
    st.markdown("---")
    st.subheader("Đánh giá mô hình & Biểu đồ minh họa")

    metrics = evaluate_model_on_csv(model, scaler, eval_csv_path, threshold, use_holdout_test=use_holdout_test)

    if metrics is None:
        st.info(
            "Để hiển thị đầy đủ chỉ số **ROC-AUC, Precision, Recall, F1** và **biểu đồ ROC**, "
            "hãy điền đường dẫn file `framingham.csv` (có cột `TenYearCHD`) ở thanh bên trái."
        )
        return

    st.caption(
        f"Tính trên **{metrics['eval_scope']}** từ `{os.path.basename(eval_csv_path)}` "
        f"với ngưỡng quyết định **{threshold:.2f}** (không lẫn dữ liệu Train)."
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A")
    c2.metric("Precision", f"{metrics['precision']:.2%}")
    c3.metric("Recall", f"{metrics['recall']:.2%}")
    c4.metric("F1-Score", f"{metrics['f1']:.2%}")
    c5.metric("Accuracy", f"{metrics['accuracy']:.2%}")

    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        if metrics["fpr"] is not None and metrics["tpr"] is not None:
            ax.plot(metrics["fpr"], metrics["tpr"], linewidth=2, label=f"ROC (AUC = {metrics['roc_auc']:.3f})")
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Ngẫu nhiên (0.5)")
            ax.set_xlabel("False Positive Rate (1 - Specificity)")
            ax.set_ylabel("True Positive Rate (Recall)")
            ax.set_title("Đường cong ROC")
            ax.legend(loc="lower right")
            ax.grid(alpha=0.25)
        else:
            ax.text(0.5, 0.5, "Mô hình không hỗ trợ predict_proba", ha="center", va="center")
        st.pyplot(fig)
        plt.close(fig)

    with col_chart2:
        fig2, ax2 = plt.subplots(figsize=(5.5, 4))
        if metrics["y_prob"] is not None:
            ax2.hist(metrics["y_prob"], bins=25, alpha=0.75, color="#4C78A8", edgecolor="white", label="Phân bố xác suất tập dữ liệu")
            ax2.axvline(threshold, color="orange", linestyle="--", linewidth=2, label=f"Ngưỡng ({threshold:.2f})")
            if patient_prob is not None:
                ax2.axvline(patient_prob, color="crimson", linewidth=2.5, label=f"Bệnh nhân hiện tại ({patient_prob:.1%})")
            ax2.set_xlabel("Xác suất nguy cơ CHD (10 năm)")
            ax2.set_ylabel("Số lượng mẫu")
            ax2.set_title("Vị trí bệnh nhân trên phân bố nguy cơ")
            ax2.legend(loc="upper right", fontsize=8)
            ax2.grid(alpha=0.25)
        else:
            ax2.text(0.5, 0.5, "Không có xác suất dự đoán", ha="center", va="center")
        st.pyplot(fig2)
        plt.close(fig2)


st.sidebar.header("Cấu hình mô hình")
model_file = st.sidebar.text_input("Đường dẫn model (.joblib)", value=MODEL_PATH)
scaler_file = st.sidebar.text_input("Đường dẫn scaler (.joblib, tùy chọn)", value=SCALER_PATH)
eval_csv_file = st.sidebar.text_input("File CSV có nhãn TenYearCHD để đánh giá", value=find_default_labeled_csv())
use_holdout_test = st.sidebar.checkbox("Chỉ đánh giá trên tập Holdout Test (20% = 848 mẫu)", value=True)
threshold = st.sidebar.slider("Ngưỡng phân loại nguy cơ", min_value=0.05, max_value=0.80, value=0.15, step=0.01)
st.sidebar.caption("Gợi ý: RBF SVM (Platt scaling) đạt F1 tối ưu tại ngưỡng 0.15 (Recall 68.22%); hạ xuống 0.10–0.12 để ưu tiên giảm bỏ sót bệnh nhân.")

try:
    model, scaler = load_artifacts(model_file, scaler_file)
    st.sidebar.success("Đã tải mô hình thành công")
except Exception as e:
    st.error(f"Lỗi khi tải mô hình: {e}")
    st.stop()

tab1, tab2 = st.tabs(["Dự đoán 1 bệnh nhân", "Dự đoán hàng loạt (CSV)"])

with tab1:
    st.subheader("Nhập 15 chỉ số lâm sàng của bệnh nhân")

    col1, col2, col3 = st.columns(3)
    with col1:
        male = st.selectbox("Giới tính (male)", options=[1, 0], format_func=lambda x: "1 - Nam" if x == 1 else "0 - Nữ")
        age = st.number_input("Tuổi (age)", min_value=20, max_value=100, value=50, step=1)
        education = st.selectbox("Trình độ học vấn (education)", options=[1.0, 2.0, 3.0, 4.0], index=1)
        current_smoker = st.selectbox("Đang hút thuốc (currentSmoker)", options=[0, 1], format_func=lambda x: "1 - Có" if x == 1 else "0 - Không")
        cigs_per_day = st.number_input("Số điếu thuốc/ngày (cigsPerDay)", min_value=0.0, max_value=100.0, value=0.0, step=1.0)

    with col2:
        bp_meds = st.selectbox("Dùng thuốc huyết áp (BPMeds)", options=[0.0, 1.0], format_func=lambda x: "1.0 - Có" if x == 1.0 else "0.0 - Không")
        prevalent_stroke = st.selectbox("Tiền sử đột quỵ (prevalentStroke)", options=[0, 1], format_func=lambda x: "1 - Có" if x == 1 else "0 - Không")
        prevalent_hyp = st.selectbox("Tiền sử tăng huyết áp (prevalentHyp)", options=[0, 1], format_func=lambda x: "1 - Có" if x == 1 else "0 - Không")
        diabetes = st.selectbox("Tiểu đường (diabetes)", options=[0, 1], format_func=lambda x: "1 - Có" if x == 1 else "0 - Không")
        tot_chol = st.number_input("Tổng cholesterol - mg/dL (totChol)", min_value=100.0, max_value=700.0, value=220.0, step=1.0)

    with col3:
        sys_bp = st.number_input("Huyết áp tâm thu - mmHg (sysBP)", min_value=80.0, max_value=300.0, value=120.0, step=1.0)
        dia_bp = st.number_input("Huyết áp tâm trương - mmHg (diaBP)", min_value=40.0, max_value=200.0, value=80.0, step=1.0)
        bmi = st.number_input("Chỉ số BMI", min_value=10.0, max_value=70.0, value=25.0, step=0.1)
        heart_rate = st.number_input("Nhịp tim - nhịp/phút (heartRate)", min_value=30.0, max_value=220.0, value=75.0, step=1.0)
        glucose = st.number_input("Đường huyết - mg/dL (glucose)", min_value=40.0, max_value=500.0, value=85.0, step=1.0)

    if st.button("Thực hiện dự đoán", type="primary"):
        row = {
            "male": int(male),
            "age": int(age),
            "education": float(education),
            "currentSmoker": int(current_smoker),
            "cigsPerDay": float(cigs_per_day),
            "BPMeds": float(bp_meds),
            "prevalentStroke": int(prevalent_stroke),
            "prevalentHyp": int(prevalent_hyp),
            "diabetes": int(diabetes),
            "totChol": float(tot_chol),
            "sysBP": float(sys_bp),
            "diaBP": float(dia_bp),
            "BMI": float(bmi),
            "heartRate": float(heart_rate),
            "glucose": float(glucose),
        }
        df_input = pd.DataFrame([row], columns=FEATURE_NAMES)
        X_ready = _prepare_model_input(model, df_input, scaler=scaler)

        if create_features is not None:
            fe = create_features(df_input).iloc[0]
            fe_c1, fe_c2, fe_c3 = st.columns(3)
            fe_c1.metric("Áp lực mạch (pulse_pressure)", f"{fe['pulse_pressure']:.1f} mmHg")
            fe_c2.metric("Huyết áp TB (MAP)", f"{fe['MAP']:.1f} mmHg")
            fe_c3.metric("Tích tuổi × thuốc (age_cigs)", f"{fe['age_cigs_interaction']:.0f}")

        prob_pos = None
        if hasattr(model, "predict_proba"):
            prob_pos = float(model.predict_proba(X_ready)[0][1])
            pred = int(prob_pos >= threshold)
            st.metric("Xác suất CÓ nguy cơ mắc bệnh (10 năm)", f"{prob_pos:.2%}")
            st.progress(min(max(prob_pos, 0.0), 1.0))
        else:
            pred = int(model.predict(X_ready)[0])

        if prob_pos is not None and classify_risk_tier is not None:
            tier_name, tier_rec = classify_risk_tier(prob_pos, threshold=threshold)
            msg = f"**{tier_name}** (P = {prob_pos:.2%}, ngưỡng sàng lọc = {threshold:.2f}) — Khuyến nghị: {tier_rec}."
            if tier_name == "Nguy cơ Cao":
                st.error(f"🚨 {msg}")
            elif tier_name == "Nguy cơ Trung bình":
                st.warning(f"⚠️ {msg}")
            else:
                st.success(f"✅ {msg}")
        elif pred == 1:
            st.error("⚠️ Kết quả: **CÓ NGUY CƠ** mắc bệnh tim mạch vành trong 10 năm (theo ngưỡng hiện tại).")
        else:
            st.success("✅ Kết quả: **KHÔNG CÓ NGUY CƠ** mắc bệnh tim mạch vành trong 10 năm (theo ngưỡng hiện tại).")

        render_evaluation_section(model, scaler, eval_csv_file, threshold, use_holdout_test=use_holdout_test, patient_prob=prob_pos)

with tab2:
    st.subheader("Tải file CSV dữ liệu bệnh nhân")
    uploaded = st.file_uploader("Chọn file .csv có đủ 15 cột đặc trưng", type=["csv"])

    if uploaded is not None:
        df_csv = pd.read_csv(uploaded)
        st.write(f"Đã tải **{len(df_csv)}** dòng. Xem trước 5 dòng đầu:")
        st.write(df_csv.head())

        missing = set(FEATURE_NAMES) - set(df_csv.columns)
        if missing:
            st.warning(f"File thiếu các cột: {sorted(missing)}")
        elif st.button("Chạy dự đoán toàn bộ file CSV"):
            X_ready = _prepare_model_input(model, df_csv[FEATURE_NAMES], scaler=scaler)
            out_df = df_csv.copy()

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_ready)[:, 1]
                out_df["CHD_Probability"] = probs.round(4)
                out_df["TenYearCHD_Predicted"] = (probs >= threshold).astype(int)
                if classify_risk_tier is not None:
                    tiers = [classify_risk_tier(float(p), threshold=threshold) for p in probs]
                    out_df["Risk_Tier"] = [t[0] for t in tiers]
                    out_df["Clinical_Recommendation"] = [t[1] for t in tiers]
            else:
                out_df["TenYearCHD_Predicted"] = model.predict(X_ready)

            st.success("Hoàn tất dự đoán!")
            st.write(out_df.head(30))
            st.download_button(
                label="Tải kết quả dự đoán (.csv)",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="framingham_predictions.csv",
                mime="text/csv",
            )