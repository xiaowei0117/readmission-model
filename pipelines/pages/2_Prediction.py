
import io
import streamlit as st
import pandas as pd
import numpy as np
from app_shared import (
    get_bundle, predict_from_clean, build_dataset_from_df,
    MODEL_DIR, BOOST_MODEL_FILE, BOOST_META_PKL, BOOST_META_JSON,
    TRAINING_COHORT_DESC, get_default_threshold
)

st.set_page_config(page_title="🤖 Prediction", layout="wide")
st.title("🤖 Prediction")

with st.sidebar:
    if st.button("🔄 Reload models", use_container_width=True):
        get_bundle.clear()
        st.rerun()

bundle = get_bundle()

with st.sidebar:
    st.header("Model status")
    st.write(f"Model Dir: `{MODEL_DIR}`")
    st.write(f"Boost model loaded: **{bundle.ready()}**")
    st.caption(TRAINING_COHORT_DESC)
    th_default = get_default_threshold(BOOST_MODEL_FILE, 0.50)
    th = st.slider("Risk Threshold", 0.0, 1.0, float(th_default), 0.01)

    st.subheader("Files present?")
    for fname in [BOOST_MODEL_FILE, BOOST_META_PKL, BOOST_META_JSON]:
        p = MODEL_DIR / fname
        st.caption(f"{fname}: {'✅ exists' if p.exists() else '❌ missing'}")

st.write("You can reuse data from the EDA page (if uploaded), or upload CSV here.")

df_clean = None
if "df_clean" in st.session_state and isinstance(st.session_state["df_clean"], pd.DataFrame):
    df_clean = st.session_state["df_clean"]
    st.success(f"Using cleaned data from EDA page: {df_clean.shape[0]} × {df_clean.shape[1]}")

uploaded = st.file_uploader("Or upload CSV here (will override)", type=["csv"], accept_multiple_files=False, key="pred_uploader")
if uploaded is not None:
    try:
        data = uploaded.read()
        df_raw2 = pd.read_csv(io.BytesIO(data))
        with st.spinner("Cleaning with encounters_pipeline_2.py ..."):
            df_clean = build_dataset_from_df(df_raw2)
        st.success(f"Loaded & cleaned: {df_clean.shape[0]} × {df_clean.shape[1]}")
    except Exception as e:
        st.error(f"Failed to load/clean CSV: {e}")
        st.stop()

if df_clean is None:
    st.info("Please upload a CSV on this page or the EDA page first.")
    st.stop()

with st.spinner("Predicting ..."):
    try:
        df_pred = predict_from_clean(df_clean, bundle)
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

if "boost_proba" in df_pred.columns:
    df_pred["prediction"] = (df_pred["boost_proba"] >= th).astype(int)
    df_pred["risk"] = np.where(df_pred["prediction"] == 1, "High", "Low")
    st.metric("High risk %", f"{(df_pred['prediction']==1).mean()*100:.1f}%")

st.subheader("Predictions (top 30)")
st.dataframe(df_pred.head(30), use_container_width=True)

# Optional validation if ground truth exists
y_true = None
proba = None
yhat = None

if "readmitted_binary" in df_clean.columns:
    if "encounter_id" in df_clean.columns and "encounter_id" in df_pred.columns:
        gt = df_clean[["encounter_id", "readmitted_binary"]].copy()
        merged = df_pred.merge(gt, on="encounter_id", how="left", validate="m:1")
        if merged["readmitted_binary"].notna().any():
            y_true = merged["readmitted_binary"].astype(int).values
            proba  = merged["boost_proba"].values if "boost_proba" in merged.columns else None
            yhat   = (merged["boost_proba"] >= th).astype(int).values
            df_pred = merged

    if y_true is None and len(df_clean) >= len(df_pred):
        y_true = df_clean["readmitted_binary"].astype(int).values[: len(df_pred)]
        proba  = df_pred["boost_proba"].values if "boost_proba" in df_pred.columns else None
        yhat   = (df_pred["boost_proba"] >= th).astype(int).values

if y_true is not None and yhat is not None and len(y_true) == len(yhat):
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, classification_report
        auc = roc_auc_score(y_true, proba) if proba is not None else None
        pr_auc = average_precision_score(y_true, proba) if proba is not None else None
        cm = confusion_matrix(y_true, yhat)

        st.subheader("Validation (based on current threshold)")
        cols = st.columns(3)
        if auc is not None:
            cols[0].metric("ROC AUC", f"{auc:.4f}")
        if pr_auc is not None:
            cols[1].metric("PR AUC", f"{pr_auc:.4f}")
        tn, fp, fn, tp = cm.ravel()
        cols[2].metric("Threshold", f"{th:.2f}")
        st.caption(f"Pred=1: {(yhat==1).sum()} / {len(yhat)} @ thr={th:.2f}")

        st.write("**Confusion Matrix** — True [0,1], Pred [0,1]")
        import pandas as pd
        st.dataframe(pd.DataFrame(cm, index=["True 0","True 1"], columns=["Pred 0","Pred 1"]))
        st.caption(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

        report = classification_report(y_true, yhat, output_dict=True)
        rep_df = pd.DataFrame(report).T
        with st.expander("Classification report", expanded=False):
            st.dataframe(rep_df, use_container_width=True)
    except Exception as e:
        st.warning(f"Validation error: {e}")

# Download
csv_bytes = df_pred.to_csv(index=False).encode("utf-8")
import datetime
token = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
st.download_button(
    label="Download prediction CSV",
    data=csv_bytes,
    file_name=f"predictions_{token}.csv",
    mime="text/csv",
    use_container_width=True,
)
st.success("Prediction completed.")
