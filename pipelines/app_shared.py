
import io
import json
from pathlib import Path
from datetime import datetime
from typing import Any

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ----------------------------
# MODEL_DIR / folder (adjust to your repo layout as needed)
# ----------------------------
MODEL_DIR = (
    Path(__file__).resolve()
    .parents[1]   # app.py -> medinsight -> healthcare -> <repo_root>
     / "models"
)
LOG_FILE = MODEL_DIR / "models_log2.csv"

BOOST_MODEL_FILE = "XGBoost_CV_fast_2025_09_15_23_55_35.joblib"
BOOST_META_PKL   = "XGBoost_CV_fast_2025_09_15_23_55_35.meta.pkl"
BOOST_META_JSON  = "XGBoost_CV_fast_2025_09_15_23_55_35.meta.json"

TRAINING_COHORT_DESC = "Training cohort: exclude_expired=False, exclude_hospice=False"

# ----------------------------
# Import preprocessing from encounters_pipeline_2.py
# ----------------------------
try:
    from encounters_pipeline import build_dataset_from_df
except Exception as e:
    st.error("Failed to import build_dataset_from_df from encounters_pipeline.py: " + str(e))
    st.stop()

# ----------------------------
# Utilities
# ----------------------------
def _load_json(path: Path):
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None

POSSIBLE_FEATURE_KEYS = [
    "feature_order", "features", "feature_names", "columns", "cols",
    "input_features", "X_columns", "X_cols",
    "selected_feature_names",
]

def _extract_feature_list_from_meta_obj(obj: Any) -> list[str] | None:
    if obj is None:
        return None
    # list/tuple
    if isinstance(obj, (list, tuple)) and all(isinstance(x, str) for x in obj):
        return list(obj)
    # sklearn estimator: feature_names_in_
    names = getattr(obj, "feature_names_in_", None)
    if isinstance(names, np.ndarray):
        return [str(x) for x in names.tolist()]
    if isinstance(names, (list, tuple)):
        return [str(x) for x in names]
    # dict
    if isinstance(obj, dict):
        for k in POSSIBLE_FEATURE_KEYS:
            val = obj.get(k)
            if isinstance(val, (list, tuple)) and all(isinstance(x, str) for x in val):
                return list(val)
            if isinstance(val, np.ndarray):
                return [str(x) for x in val.tolist()]
    return None

def _align_features(df: pd.DataFrame, feature_order: list[str]) -> pd.DataFrame:
    df2 = df.copy()
    missing = [c for c in feature_order if c not in df2.columns]
    for c in missing:
        df2[c] = 0
    return df2[feature_order].astype(np.float32)

def _drop_targets(df: pd.DataFrame) -> pd.DataFrame:
    drop_like = [
        "readmitted_binary",
        "readmitted_<30",
        "readmitted_>30",
        "readmitted_NO",
        "readmitted",
    ]
    cols = [c for c in drop_like if c in df.columns]
    return df.drop(columns=cols) if cols else df

def get_default_threshold(model_filename: str, fallback: float = 0.50) -> float:
    """Read models_log2.csv for Optimal Threshold by the model name; fallback if not found."""
    try:
        if LOG_FILE.exists():
            df_log = pd.read_csv(LOG_FILE)
            row = df_log.loc[df_log["Name of the model file"] == model_filename].tail(1)
            if not row.empty:
                return float(row["Optimal Threshold"].values[0])
    except Exception:
        pass
    return float(fallback)

# ----------------------------
# Model bundle
# ----------------------------
class ModelBundle:
    def __init__(self):
        self.boost = None
        self.boost_feature_order = None

        boost_path = MODEL_DIR / BOOST_MODEL_FILE
        if boost_path.exists():
            self.boost = joblib.load(boost_path)

        meta_pkl_obj  = None
        pkl_path = MODEL_DIR / BOOST_META_PKL
        if pkl_path.exists():
            try:
                meta_pkl_obj = joblib.load(pkl_path)
            except Exception:
                meta_pkl_obj = None

        meta_json_obj = _load_json(MODEL_DIR / BOOST_META_JSON)

        for src in [meta_pkl_obj, meta_json_obj, self.boost]:
            cols = _extract_feature_list_from_meta_obj(src)
            if cols:
                self.boost_feature_order = cols
                break

    def ready(self) -> bool:
        return self.boost is not None

@st.cache_resource(show_spinner=False)
def get_bundle():
    return ModelBundle()

# ----------------------------
# EDA helpers
# ----------------------------
@st.cache_data(show_spinner=False)
def top_value_counts(df: pd.DataFrame, col: str, top_n: int = 15) -> pd.DataFrame:
    s = df[col].astype("string").fillna("<NA>")
    vc = s.value_counts(dropna=False)[:top_n]
    out = vc.reset_index()
    out.columns = [col, "count"]
    out["percent"] = (out["count"] / len(df) * 100).round(2)
    return out

@st.cache_data(show_spinner=False)
def sum_one_hot(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    cols = [c for c in df.columns if c.startswith(prefix)]
    if not cols:
        return pd.DataFrame(columns=["label", "count", "percent"])  # empty
    counts = df[cols].sum().sort_values(ascending=False)
    res = counts.reset_index()
    res.columns = ["label", "count"]
    res["label"] = res["label"].str.replace(prefix, "", n=1)
    res["percent"] = (res["count"] / len(df) * 100).round(2)
    return res

# ----------------------------
# Prediction helper
# ----------------------------
def predict_from_clean(clean_df: pd.DataFrame, bundle: ModelBundle) -> pd.DataFrame:
    if clean_df.empty:
        return pd.DataFrame()

    df_feat = _drop_targets(clean_df)

    boost_proba = None
    if bundle.boost is not None:
        Xb = df_feat
        if bundle.boost_feature_order:
            Xb = _align_features(df_feat, list(bundle.boost_feature_order))
        # predict_proba / predict
        if hasattr(bundle.boost, "predict_proba"):
            proba = bundle.boost.predict_proba(Xb)
            if proba.shape[1] == 2:
                boost_proba = proba[:, 1]
            else:
                try:
                    idx = list(bundle.boost.classes_).index(1)
                    boost_proba = proba[:, idx]
                except Exception:
                    boost_proba = proba.max(axis=1)
        elif hasattr(bundle.boost, "predict"):
            scores = bundle.boost.predict(Xb)
            boost_proba = np.clip(scores, 0, 1)

    out = pd.DataFrame(index=df_feat.index)
    if "encounter_id" in clean_df.columns:
        out["encounter_id"] = clean_df["encounter_id"].values
    if boost_proba is not None:
        out["boost_proba"] = boost_proba
        out["prediction"] = (out["boost_proba"] >= 0.5).astype(int)  # default 0.5
    else:
        out["prediction"] = 0
    return out.reset_index(drop=True)
