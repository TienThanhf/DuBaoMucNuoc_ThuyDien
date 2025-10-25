# model.py
import re, json, numpy as np, pandas as pd
from pathlib import Path
import joblib

# --- Đường dẫn tới file model & metadata (chung thư mục streamlit_app) ---
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "xgb_model.joblib"
FEATS_PATH = BASE_DIR / "feats.json"
META_PATH  = BASE_DIR / "train_meta.json"  # nếu bạn chưa có, có thể bỏ qua phần load_meta

# --- Helpers ---
def normalize_col(c: str) -> str:
    c0 = re.sub(r"\s+", " ", str(c).strip().lower())
    c0 = re.sub(r"\s*\([^)]*\)", "", c0)
    c0 = c0.replace("%", "pct").replace("°", "")
    c0 = re.sub(r"[^a-z0-9_ ]+", "_", c0).replace(" ", "_")
    c0 = re.sub(r"_+", "_", c0).strip("_")
    return c0

def to_numeric_safe(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.replace(",", ".", regex=False).str.replace(" ", "", regex=False)
    return pd.to_numeric(s, errors="coerce")

# --- Load model ---
def load_model():
    model = joblib.load(MODEL_PATH)
    with open(FEATS_PATH, "r", encoding="utf-8") as f:
        feats = json.load(f)
    meta = {}
    if META_PATH.exists():
        with open(META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
    return model, feats, meta

# --- Predict ---
def predict_xgb(df: pd.DataFrame):
    model, feats, _ = load_model()
    df = df.rename(columns={c: normalize_col(c) for c in df.columns})
    for c in df.columns:
        if c != "thoi_diem":
            df[c] = to_numeric_safe(df[c])
    X = df.reindex(columns=feats, fill_value=np.nan)
    preds = model.predict(X)
    return preds
