
import streamlit as st
from app_shared import MODEL_DIR, BOOST_MODEL_FILE, BOOST_META_PKL, BOOST_META_JSON, TRAINING_COHORT_DESC, get_bundle

st.set_page_config(page_title="MedInsight — EDA & Prediction", layout="wide")

st.title("MedInsight — EDA & Prediction")
st.write("Use the sidebar to navigate to **EDA** or **Prediction** (Streamlit will show pages automatically).")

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

    st.subheader("Files present?")
    for fname in [BOOST_MODEL_FILE, BOOST_META_PKL, BOOST_META_JSON]:
        p = MODEL_DIR / fname
        st.caption(f"{fname}: {'✅ exists' if p.exists() else '❌ missing'}")

st.success("Go to **Pages » 1_EDA** to explore your data, then **Pages » 2_Prediction** to run the model.")
st.info("Tip: Upload once on the EDA page; it will be cached in session for the Prediction page.")
