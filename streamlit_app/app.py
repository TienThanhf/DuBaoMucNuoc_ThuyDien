# app.py
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from model import load_model
from datetime import datetime, time

# --- Cấu hình giao diện ---
st.set_page_config(page_title="Dự báo mực nước hồ Hòa Bình", layout="centered")

st.title("🌊 Dự báo mực nước hồ thủy điện Hòa Bình")
st.markdown("""
Ứng dụng dự báo **mực nước hồ Hòa Bình** tại một thời điểm cụ thể.  
Vui lòng chọn **ngày và giờ đúng **, hệ thống sẽ dự đoán mực nước tương ứng.
""")

# --- Load model và dữ liệu ---
model, feats, _ = load_model()

DATA_PATH = Path(__file__).parent / "data_thuydien_enriched.csv"
if not DATA_PATH.exists():
    st.error("❌ Không tìm thấy file dữ liệu `data_thuydien_enriched.csv`!")
    st.stop()

df_en = pd.read_csv(DATA_PATH)
if "thoi_diem" not in df_en.columns:
    df_en = df_en.rename(columns={"time": "thoi_diem"})
df_en["thoi_diem"] = pd.to_datetime(df_en["thoi_diem"], errors="coerce")
df_en = df_en.dropna(subset=["thoi_diem"]).sort_values("thoi_diem").reset_index(drop=True)

# --- Chọn ngày và giờ ---
col1, col2 = st.columns(2)
with col1:
    date_input = st.date_input("📅 Chọn ngày dự báo", datetime.now().date())
with col2:
    hour_input = st.selectbox("⏰ Chọn giờ dự báo (theo giờ tròn)", [f"{h:02d}:00" for h in range(24)], index=datetime.now().hour)

# --- Xác định thời điểm dự báo ---
hour_value = int(hour_input.split(":")[0])
target_time = datetime.combine(date_input, time(hour_value, 0))
st.write(f"🕓 Thời điểm cần dự báo: **{target_time.strftime('%d/%m/%Y %H:%M')}**")

# --- Hàm tạo feature ---
def build_features_at_time(df: pd.DataFrame, t: pd.Timestamp):
    t = pd.to_datetime(t)
    idx = df.index[df["thoi_diem"] < t]
    if len(idx) == 0:
        st.error("❌ Không có dữ liệu trước thời điểm này trong file enriched!")
        st.stop()
    t_anchor = df.loc[idx.max(), "thoi_diem"]
    sub = df[df["thoi_diem"] < t_anchor].copy()

    out = {
        "hour": t.hour,
        "dow": t.dayofweek,
        "month": t.month,
        "is_weekend": int(t.dayofweek >= 5)
    }

    var_list = [c for c in df.columns if c not in ["thoi_diem"]]
    for col in var_list:
        s = pd.to_numeric(df[col], errors="coerce")
        s.index = df["thoi_diem"]
        s = s.loc[:t_anchor].iloc[:-1]
        if len(s) == 0:
            continue

        # Rolling features
        for w in ["24H", "3D", "7D", "14D", "28D"]:
            r = s.rolling(w, closed="left")
            stats = r.agg(["mean", "std", "max", "min"]).iloc[-1]
            out[f"{col}__mean_{w.lower()}"] = stats["mean"]
            out[f"{col}__std_{w.lower()}"] = stats["std"]
            out[f"{col}__max_{w.lower()}"] = stats["max"]
            out[f"{col}__min_{w.lower()}"] = stats["min"]

        # Lag features
        for k in [1, 3, 6, 12, 24, 48, 72]:
            out[f"{col}__lag_{k}"] = s.shift(k).iloc[-1] if len(s) > k else np.nan

    X = pd.DataFrame({k: [v] for k, v in out.items()})
    for f in feats:
        if f not in X.columns:
            X[f] = np.nan
    X = X[feats]
    return X

# --- Dự đoán ---
if st.button("Dự đoán mực nước"):
    with st.spinner("Đang xử lý dữ liệu..."):
        X_input = build_features_at_time(df_en, target_time)
        y_pred = model.predict(X_input)[0]
    st.success(f" Mực nước dự báo tại {target_time.strftime('%d/%m/%Y %H:%M')} là **{y_pred:.3f} m**")
