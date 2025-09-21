
import io
import streamlit as st
import pandas as pd
from app_shared import build_dataset_from_df, top_value_counts, sum_one_hot

st.set_page_config(page_title="📊 EDA", layout="wide")
st.title("📊 EDA — Data Distributions")

uploaded = st.file_uploader("Upload encounters CSV", type=["csv"], accept_multiple_files=False, key="eda_uploader")

if uploaded is not None:
    try:
        data = uploaded.read()
        df_raw = pd.read_csv(io.BytesIO(data))
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        st.stop()

    st.success(f"Loaded: {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")
    st.session_state["df_raw"] = df_raw  # cache for Prediction page

    with st.expander("Preview raw data", expanded=False):
        st.dataframe(df_raw.head(20), use_container_width=True)

    # Missingness
    st.subheader("Missingness (Top 25)")
    miss_ratio = df_raw.isna().mean().sort_values(ascending=False)
    if (miss_ratio > 0).any():
        st.bar_chart(miss_ratio.head(25))
    else:
        st.info("No missing values detected in the raw data.")

    # Categoricals
    st.subheader("Key categorical distributions")
    cat_candidates = [
        "race", "gender", "age", "medical_specialty", "readmitted", "change", "diabetesMed",
        "admission_type_id", "discharge_disposition_id", "admission_source_id",
    ]
    cats_present = [c for c in cat_candidates if c in df_raw.columns]
    if cats_present:
        for c in cats_present:
            st.markdown(f"**{c}**")
            st.dataframe(top_value_counts(df_raw, c, top_n=15), use_container_width=True)
    else:
        st.info("No expected categorical columns found in the raw data.")

    # Numerics
    st.subheader("Key numeric distributions")
    num_candidates = [
        "num_lab_procedures", "num_medications", "number_outpatient",
        "number_emergency", "number_diagnoses"
    ]
    nums_present = [c for c in num_candidates if c in df_raw.columns]
    if nums_present:
        for c in nums_present:
            st.markdown(f"**{c}**")
            st.bar_chart(df_raw[c].dropna().value_counts().sort_index())
    else:
        st.info("No expected numeric columns found in the raw data.")

    # Cleaned
    st.subheader("Cleaned view (for model)")
    with st.spinner("Cleaning with encounters_pipeline_2.py ..."):
        try:
            df_clean = build_dataset_from_df(df_raw)
        except Exception as e:
            st.error(f"Cleaning failed: {e}")
            st.stop()

    st.session_state["df_clean"] = df_clean
    st.caption(f"Cleaned shape: {df_clean.shape[0]} × {df_clean.shape[1]}")
    with st.expander("Preview cleaned data", expanded=False):
        st.dataframe(df_clean.head(20), use_container_width=True)

    # One-hot summaries
    st.markdown("**Diagnosis Super-Categories**")
    st.dataframe(sum_one_hot(df_clean, "any_super_"), use_container_width=True)

    st.markdown("**A1C result (encoded)**")
    if "A1Cresult_num" in df_clean.columns:
        a1c_map = {0: "None", 1: "Norm", 2: ">7", 3: ">8"}
        a1c_df = df_clean["A1Cresult_num"].map(a1c_map).value_counts().rename_axis("A1C").reset_index(name="count")
        a1c_df["percent"] = (a1c_df["count"] / len(df_clean) * 100).round(2)
        st.dataframe(a1c_df, use_container_width=True)
    else:
        st.caption("A1Cresult_num not found.")

    for prefix, title in [("admtype_", "Admission Type"), ("dischg_", "Discharge Disposition"), ("admsource_", "Admission Source")]:
        st.markdown(f"**{title}**")
        st.dataframe(sum_one_hot(df_clean, prefix), use_container_width=True)

    # Meds
    st.markdown("**Medication status**")
    for med in ["metformin", "glipizide", "glyburide", "insulin"]:
        st.markdown(f"**{med}**")
        st.dataframe(sum_one_hot(df_clean, f"{med}_"), use_container_width=True)

    # Engineered buckets
    st.markdown("**Engineered buckets**")
    for prefix, label in [
        ("number_outpatient_bucket_", "Outpatient visits"),
        ("num_lab_procedures_bucket_", "# Lab procedures"),
        ("num_medications_", "# Medications"),
        ("number_emergency_bucket_", "Emergency visits"),
        ("number_diagnoses_bucket_", "# Diagnoses"),
    ]:
        st.markdown(f"**{label}**")
        st.dataframe(sum_one_hot(df_clean, prefix), use_container_width=True)

    st.success("EDA ready. Switch to the Prediction page to run the model.")
else:
    st.info("Upload a CSV to start EDA.")
