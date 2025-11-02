# app.py — Clickstream ML App (stable + polished)

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ---------- Page setup ----------
st.set_page_config(page_title="Clickstream ML", layout="wide")
st.title("🛒 Clickstream Customer Conversion — ML App")

st.markdown("""
- **Classification:** Predict customer conversion (0/1)  
- **Regression:** Estimate potential revenue  
- **Clustering:** Segment customers by behavior  
""")

# ---------- Robust paths (independent of where you run streamlit) ----------
APP_DIR = Path(__file__).resolve().parent         # streamlit_app/
BASE_DIR = APP_DIR.parent                          # clickstream_project/
MODELS_DIR = BASE_DIR / "models"
DATA_DIR   = BASE_DIR / "data"
SAMPLE_DIR = BASE_DIR / "sample_data"

# ---------- Model loader (cached) ----------
@st.cache_resource
def load_models():
    clf = joblib.load(MODELS_DIR / "classifier.pkl")
    reg = joblib.load(MODELS_DIR / "regressor.pkl")
    clusterer = joblib.load(MODELS_DIR / "clusterer.pkl")
    return clf, reg, clusterer

def ensure_session_df(df: pd.DataFrame | None):
    """Store dataframe in session (drop targets if present) so it persists across reruns."""
    if df is not None:
        df2 = df.drop(columns=[c for c in ["Converted", "Revenue"] if c in df.columns], errors="ignore")
        st.session_state["df"] = df2

def get_current_df() -> pd.DataFrame | None:
    return st.session_state.get("df")

# ---------- Sidebar controls ----------
with st.sidebar:
    st.header("⚙️ Controls")

    data_src = st.radio("Data source", ["Sample (train/test)", "Upload CSV"], index=0)

    if data_src == "Sample (train/test)":
        choice = st.selectbox("Choose sample", ["train.csv", "test.csv"], index=1)
        if st.button("Load sample"):
            sample_path = (DATA_DIR / choice)
            if not sample_path.exists():
                # fallback: packaged sample
                sample_path = SAMPLE_DIR / "sample_clicks.csv"
            try:
                df = pd.read_csv(sample_path)
                ensure_session_df(df)
                st.success(f"Loaded {choice} ({len(df)} rows)")
            except Exception as e:
                st.error(f"Failed to load sample: {e}")
    else:
        uploaded = st.file_uploader("Upload CSV (same schema as training)", type=["csv"], key="uploader")
        if uploaded is not None:
            try:
                df = pd.read_csv(uploaded)
                ensure_session_df(df)
                st.success(f"Loaded uploaded file ({len(df)} rows)")
            except Exception as e:
                st.error(f"Failed to read CSV: {e}")

    th = st.slider("Decision threshold (classification)", 0.0, 1.0, 0.50, 0.01)
    run_clicked = st.button("▶️ Run predictions")

# ---------- Load models once ----------
try:
    clf, reg, clusterer = load_models()
    models_loaded = True
except Exception as e:
    st.error(f"Models not found or failed to load: {e}. "
             f"Run `python notebooks/modeling.py` from the project folder to generate .pkl files.")
    models_loaded = False

# ---------- Preview ----------
df_current = get_current_df()
if df_current is not None:
    st.subheader("Preview")
    st.dataframe(df_current.head(30), use_container_width=True)

if not models_loaded:
    st.stop()

if df_current is None:
    st.info("Choose a data source in the sidebar (sample or upload), then click **Run predictions**.")
    st.stop()

# If first load, wait for button. After first run we keep results in session to persist across reruns.
if not run_clicked and "last_outputs" not in st.session_state:
    st.info("Ready. Click **Run predictions** in the sidebar to generate results.")
    st.stop()

# ---------- Predict (on button or already-cached outputs) ----------
if run_clicked or ("last_outputs" in st.session_state):
    try:
        # classification
        proba = clf.predict_proba(df_current)[:, 1]
        # recompute if threshold changed or button clicked
        if (st.session_state.get("last_threshold") != th) or run_clicked:
            pred_cls = (proba >= th).astype(int)
            st.session_state["last_threshold"] = th
        else:
            # default to previous threshold if nothing changed
            pred_cls = (proba >= st.session_state.get("last_threshold", 0.50)).astype(int)

        # regression
        pred_rev = reg.predict(df_current)

        # clustering
        labels = clusterer.predict(df_current)

        # outputs
        out_c = df_current.copy()
        out_c["Pred_Converted"] = pred_cls
        out_c["Pred_Converted_Prob"] = proba

        out_r = df_current.copy()
        out_r["Pred_Revenue"] = pred_rev

        out_k = df_current.copy()
        out_k["Cluster"] = labels

        # cache in session so they persist across reruns
        st.session_state["last_outputs"] = {"c": out_c, "r": out_r, "k": out_k}

    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.stop()

    out = st.session_state["last_outputs"]

    # ---------- Tabs ----------
    tab1, tab2, tab3 = st.tabs(["✨ Classification", "💰 Regression", "👥 Clustering"])

    with tab1:
        st.dataframe(out["c"][["Pred_Converted", "Pred_Converted_Prob"]], use_container_width=True)
        st.download_button(
            "Download classification predictions",
            data=out["c"].to_csv(index=False).encode(),
            file_name="classification_predictions.csv",
        )

    with tab2:
        st.dataframe(out["r"][["Pred_Revenue"]], use_container_width=True)
        st.bar_chart(out["r"]["Pred_Revenue"])
        st.download_button(
            "Download revenue predictions",
            data=out["r"].to_csv(index=False).encode(),
            file_name="revenue_predictions.csv",
        )

    with tab3:
        st.dataframe(out["k"][["Cluster"]], use_container_width=True)
        st.bar_chart(out["k"]["Cluster"].value_counts().sort_index())
        st.download_button(
            "Download clusters",
            data=out["k"].to_csv(index=False).encode(),
            file_name="clusters.csv",
        )

    st.caption("Tip: Switch data source or adjust threshold, then click **Run predictions** again.")
