from pathlib import Path
from typing import Iterable
import pandas as pd
import numpy as np
import re

# -----------------------------
# I/O
# -----------------------------

def load_data(data_dir: str | Path) -> pd.DataFrame:
    """
    Load the encounters CSV from a directory.
    """
    data_dir = Path(data_dir)
    csv_path = data_dir / "patient_encounters_2023.csv"
    df = pd.read_csv(csv_path, na_values=["?"])
    return df


# -----------------------------
# Deal with Null on Race
# -----------------------------

def fill_race_unknown(df: pd.DataFrame, col: str = "race") -> pd.DataFrame:
    """Add <col>_missing flag and fill NaN with 'Unknown'."""
    out = df.copy()
    miss_col = f"{col}_missing"
    out[miss_col] = out[col].isna().astype("int8")
    out[col] = out[col].fillna("Unknown")
    return out

# -----------------------------
# Regroup Medical Specialty
# -----------------------------
def regroup_medical_specialty(
    df: pd.DataFrame, col: str = "medical_specialty", rare_threshold: int = 800
) -> pd.DataFrame:
    """
    Fill NaN -> 'Unknown', and bucket rare specialties (count < threshold) to 'Other'.
    """
    out = df.copy()
    out[col] = out[col].fillna("Unknown")
    counts = out[col].value_counts()
    rare = counts[counts < rare_threshold].index
    out[col] = out[col].replace(rare, "Other")
    return out


# -----------------------------
# Regroup diag_1, diag_2, diag_3
# -----------------------------

_icd_leading_digits = re.compile(r"^(\d+)")

def icd9_group(value: object) -> str:
    """
    Coarse grouping of ICD-9 codes:
      - 'E...'  -> 'E-code' (External cause)
      - 'V...'  -> 'V-code' (Supplementary factors)
      - numeric -> first up-to-3 integer digits (e.g., '250.13' -> '250')
      - else    -> 'Unknown'
    """
    if pd.isna(value):
        return "Unknown"
    s = str(value).strip()
    if not s:
        return "Unknown"
    head = s[0]
    if head in ("E", "e"):
        return "E-code"
    if head in ("V", "v"):
        return "V-code"
    m = _icd_leading_digits.match(s)
    if m:
        return m.group(1)[:3]
    return "Unknown"


def map_icd_super_from_group(group_code: str) -> str:
    """
    Super-category mapping based on icd9_group() output.
    """
    if group_code == "Unknown":
        return "Unknown"
    if group_code in ("E-code", "V-code"):
        return group_code

    try:
        n = int(group_code)
    except Exception:
        return "Other"

    # ICD-9 chapter-ish ranges (coarse bins)
    if   1   <= n <= 139: return "Infectious"
    elif 140 <= n <= 239: return "Neoplasms"
    elif 240 <= n <= 279: return "Endocrine"       # includes diabetes (250.xx)
    elif 280 <= n <= 289: return "Blood"
    elif 390 <= n <= 459: return "Circulatory"
    elif 460 <= n <= 519: return "Respiratory"
    elif 520 <= n <= 579: return "Digestive"
    elif 580 <= n <= 629: return "Genitourinary"
    elif 780 <= n <= 799: return "Symptoms"
    else:                 return "Other"


def clean_diag_columns(
    df: pd.DataFrame,
    diag_cols: Iterable[str] = ("diag_1", "diag_2", "diag_3"),
) -> pd.DataFrame:
    """
    For each diagnosis column:
      - fillna('Unknown')
      - add <col>_group  via icd9_group()
      - add <col>_super  via map_icd_super_from_group()
    """
    out = df.copy()
    for col in diag_cols:
        out[col] = out[col].fillna("Unknown")
        out[f"{col}_group"] = out[col].apply(icd9_group)
        out[f"{col}_super"] = out[f"{col}_group"].apply(map_icd_super_from_group)
    return out

# -----------------------------
# one-hot encoding on diag_1, diag_2, diag_3
# creat combined value on diag_1, diag_2, diag_3
# -----------------------------

SUPER_CATS = [
    "Infectious","Neoplasms","Endocrine","Blood","Circulatory","Respiratory",
    "Digestive","Genitourinary","Symptoms","E-code","V-code","Other","Unknown"
]

def _as_ordered_super(s: pd.Series) -> pd.Series:
    return pd.Categorical(s.fillna("Unknown"), categories=SUPER_CATS, ordered=True)

def encode_diag_supers_separate(df: pd.DataFrame,
                                cols=("diag_1_super","diag_2_super","diag_3_super")) -> pd.DataFrame:
    """
    one-hot encoding of each diagnosis column.
    create the new columns：diag_1_super_Endocrine, diag_2_super_Circulatory, ...
    """
    out = df.copy()
    for c in cols:
        out[c] = _as_ordered_super(out[c])
        dmy = pd.get_dummies(out[c], prefix=c, drop_first=False, dtype=int)
        out = pd.concat([out, dmy], axis=1)
    return out

def encode_diag_supers_aggregate(df: pd.DataFrame,
                                 cols=("diag_1_super","diag_2_super","diag_3_super")) -> pd.DataFrame:
    """
   Combine 3 diagnosis columns into one column：
      - any_super_<CAT>: whether any one of 3 diagnosis belongs to this <CAT>
      - count_super_<CAT>: the count of 3 diagnosis that belong to this <CAT>: (0~3)
      - n_unique_diag_super: The number of unique diagnosis of 3 diagnosis: (1~3)
      - has_Ecode, has_Vcode
    """
    out = df.copy()
    for c in cols:
        out[c] = _as_ordered_super(out[c])

    for cat in SUPER_CATS:
        any_col = f"any_super_{cat}"
        cnt_col = f"count_super_{cat}"
        mask = sum((out[c] == cat).astype("int8") for c in cols)
        out[any_col] = (mask > 0).astype("int8")
        out[cnt_col] = mask.astype("int8")

    # n_unique_diag_super
    out["n_unique_diag_super"] = (
        out[list(cols)]
        .astype(str)
        .apply(lambda r: len(set(r.values)), axis=1)
        .astype("int8")
    )

    #
    out["has_Ecode"] = out["any_super_E-code"]
    out["has_Vcode"] = out["any_super_V-code"]

    return out

def encode_diag_super_full(df: pd.DataFrame) -> pd.DataFrame:
    out = encode_diag_supers_separate(df)
    out = encode_diag_supers_aggregate(out)
    return out



# -----------------------------
# A1C processing
# numeric encode on A1Cresult
# Most patients (76k) fall in "None" → no A1C test recorded.
# "Norm" is a tiny fraction.
# " >7" and " >8" are relatively small groups but show important signals.
# -----------------------------

_A1C_MAP = {"None": 0, "Norm": 1, ">7": 2, ">8": 3}

def process_a1c(df: pd.DataFrame, col: str = "A1Cresult") -> pd.DataFrame:
    """
    - Add <col>_missing flag
    - Fill NA -> 'None'
    - Add numeric encoding <col>_num
    """
    out = df.copy()
    miss_col = f"{col}_missing"
    num_col = f"{col}_num"
    out[miss_col] = out[col].isna().astype("int8")
    out[col] = out[col].fillna("None")
    out[num_col] = out[col].map(_A1C_MAP).astype("int8")
    return out


# -----------------------------
# Column dropping
# -----------------------------

DROP_ALWAYS = [
    "diag_1","diag_2","diag_3","diag_1_group","diag_2_group","diag_3_group","A1Cresult","diag_1_super","diag_2_super","diag_3_super", #cleaned data
    "payer_code","weight","max_glu_serum", #90-99% missing value
    "pioglitazone","miglitol","examide","troglitazone","tolazamide", # all the same value
    "citoglipton","glimepiride-pioglitazone","metformin-rosiglitazone", # all the same value
    "metformin-pioglitazone","tolbutamide","acetohexamide","glipizide-metformin", # all the same value
    "repaglinide","nateglinide","chlorpropamide","glimepiride","acarbose", #95-99% missing value
    "glyburide-metformin","rosiglitazone",#95-99% missing value
    "race"
]

def prune_columns(df: pd.DataFrame, extra_drop: Iterable[str] = ()) -> pd.DataFrame:
    out = df.copy()
    to_drop = [c for c in list(DROP_ALWAYS) + list(extra_drop) if c in out.columns]
    return out.drop(columns=to_drop)


# -----------------------------
# one-hot encode on gender
# -----------------------------

def clean_gender(df: pd.DataFrame, col: str = "gender") -> pd.DataFrame:
    """
    Clean gender column:
      - Standardize values to ['Male','Female','Unknown']
      - One-hot encode
    """
    out = df.copy()
    # Normalize text just in case
    out[col] = out[col].str.strip().str.title()
    categories = ["Male", "Female", "Unknown/Invalid"]
    out[col] = pd.Categorical(out[col], categories=categories)

    dummies = pd.get_dummies(out[col], prefix="gender", drop_first=False, dtype=int)
    out = pd.concat([out, dummies], axis=1)

    #drop the 'Unknown' column since it's only 3 rows
    out = out.drop(columns=["gender_Unknown/Invalid"], errors="ignore")

    return out

# -----------------------------
# clean on age
# -----------------------------

def clean_age(df: pd.DataFrame, col: str = "age") -> pd.DataFrame:
    """
    Clean age column in [x-y) format:
      - Ordered categorical
      - Ordinal code (age_group): suggest for classification/regression with tree models
      - Numeric midpoint (age_num): correlation/linear regression
    """
    out = df.copy()
    categories = [
        "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
        "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"
    ]
    out[col] = pd.Categorical(out[col], categories=categories, ordered=True)

    # ordinal codes
    age_map = {cat: i for i, cat in enumerate(categories)}
    out[col + "_group"] = out[col].map(age_map).astype("int8")

    # numeric midpoint
    midpoints = {cat: int(cat.strip("[]").split("-")[0]) + 5 for cat in categories}
    out[col + "_num"] = out[col].map(midpoints).astype("int8")

    return out



# -----------------------------
# one-hot encode on medical_specialty
# -----------------------------
def encode_medical_specialty(df: pd.DataFrame, col: str = "medical_specialty") -> pd.DataFrame:
    """
    One-hot encode medical_specialty after regrouping.
    """
    out = df.copy()
    dummies = pd.get_dummies(out[col], prefix="specialty", drop_first=False, dtype=int)
    return pd.concat([out, dummies], axis=1)



#--------------------------
# clean on medicine (metformin, glipizide, glyburide, insulin
# For example: metformin
# "No" dominates (~74k rows).
# "Steady" is significant (~16k rows).
# "Down" & "Up" are small (hundreds).

# "No" (not on metformin) has large <30 risk: 8477 cases.
# "Steady" (continued use) also has <30 risk: 1607 cases.
# "Down" (dosage reduced) has very few but still <30 risk.
# "Up" (dosage increased) is very rare (79 rows), but potentially interesting.
# So "metformin" does matter for readmission — it encodes treatment status.
# -----------------------------
MED_COLS_DEFAULT = ["metformin", "glipizide", "glyburide", "insulin"]
def encode_medications(df: pd.DataFrame, meds: list[str] | None = None,
                       drop_raw: bool = False) -> pd.DataFrame:
    """
    Clean & encode medication columns (e.g. metformin, glipizide, glyburide, insulin).
    Categories: No, Steady, Up, Down
    - Replace "" with "No"
    - Add numeric encoding <col>_num
    - Add one-hot encoded columns
    """
    out = df.copy()
    mapping = {"No": 0, "Steady": 1, "Up": 2, "Down": 3}
    candidates = MED_COLS_DEFAULT if meds is None else meds
    present = [c for c in candidates if c in out.columns]
    for col in present:
        out[col] = out[col].replace("", "No")
        out[f"{col}_num"] = out[col].map(mapping).astype("int8")
        dummies = pd.get_dummies(out[col], prefix=col, drop_first=False, dtype=int)
        out = pd.concat([out, dummies], axis=1)
    if present and drop_raw:
        out = out.drop(columns=present)
    return out

#----------------------------
# Clean on change

# Relation with readmitted
# "Ch" <30 rate = 4995 / 42357 ≈ 11.8%
# "No" <30 rate = 5226 / 49232 ≈ 10.6%
# So patients whose medication changed (Ch) are slightly more likely to be readmitted within 30 days — which makes sense clinically.
#-------------------------------------------------
def encode_change(df: pd.DataFrame, col: str = "change") -> pd.DataFrame:
    """
    Clean & encode 'change' column:
      - Replace "" with "No"
      - Numeric binary encoding (0=No, 1=Ch)
      - One-hot encoding
    """
    out = df.copy()
    out[col] = out[col].replace("", "No")

    out[col + "_num"] = out[col].map({"No": 0, "Ch": 1}).astype("int8")
    dummies = pd.get_dummies(out[col], prefix=col, drop_first=False, dtype=int)
    out = pd.concat([out, dummies], axis=1)
    return out

#---------------------------
# Clean on diabetes

# Yes：<30=8,188，>30=25,511，NO=36,865，Total 70,564，<30 ≈ 11.6%
# No：<30=2,033，>30=6,479，NO=12,513，Total 21,025，<30 ≈ 9.7%
# diabetesMed=Yes has higher relationship with >30 (11.6% vs 9.7%）, should save this column.
#--------------------------------
def encode_diabetes_med(df: pd.DataFrame, col: str = "diabetesMed") -> pd.DataFrame:
    """
    clean & encode diabetesMed:
      - "" -> "No"
      - bool: diabetesMed_num (No=0, Yes=1)
      - One-hot: diabetesMed_No, diabetesMed_Yes
    """
    out = df.copy()
    out[col] = out[col].replace("", "No")

    out[col + "_num"] = out[col].map({"No": 0, "Yes": 1}).astype("int8")
    dummies = pd.get_dummies(out[col], prefix=col, drop_first=False, dtype=int)
    out = pd.concat([out, dummies], axis=1)
    return out


#---------------------------
# Clean on readmitted
#--------------------------------
def encode_readmitted(df: pd.DataFrame, col: str = "readmitted") -> pd.DataFrame:
    out = df.copy()

    # Binary classification target:
    # 1 = readmitted (<30 or >30), 0 = NO
    out[col + "_binary"] = out[col].map(lambda x: 0 if x == "NO" else 1).astype("int8")

    # One-hot for multiclass models
    dummies = pd.get_dummies(out[col], prefix=col, drop_first=False, dtype=int)
    out = pd.concat([out, dummies], axis=1)

    return out




#---------------------------
# Clean on admission_type_id
#--------------------------------
import pandas as pd

# admission_type_id
ADMISSION_TYPE_MAP = {
    1: "Emergency",
    2: "Urgent",
    3: "Elective",
    4: "Newborn",
    5: "Other/Unknown",   # combine 5,6,8
    6: "Other/Unknown",
    7: "Trauma Center",
    8: "Other/Unknown",
}

# discharge_disposition_id
DISCHARGE_MAP = {
    1: "Home", 6: "Home", 8: "Home",
    2: "Transfer", 3: "Transfer", 4: "Transfer", 5: "Transfer", 10: "Transfer",
    15: "Transfer", 16: "Transfer", 17: "Transfer", 22: "Transfer", 23: "Transfer",
    24: "Transfer", 27: "Transfer", 28: "Transfer", 29: "Transfer", 30: "Transfer",
    7: "AMA",
    11: "Expired", 19: "Expired", 20: "Expired", 21: "Expired",
    13: "Hospice", 14: "Hospice",
    12: "Still patient",
    18: "Other/Unknown", 25: "Other/Unknown", 26: "Other/Unknown",
}

# admission_source_id
ADMISSION_SOURCE_MAP = {
    1: "Referral", 2: "Referral", 3: "Referral",
    4: "Transfer", 5: "Transfer", 6: "Transfer", 10: "Transfer",
    18: "Transfer", 19: "Transfer", 22: "Transfer", 25: "Transfer", 26: "Transfer",
    7: "Emergency",
    8: "Court/Law",
    11: "Birth", 12: "Birth", 13: "Birth", 14: "Birth", 23: "Birth", 24: "Birth",
    9: "Other/Unknown", 15: "Other/Unknown", 17: "Other/Unknown",
    20: "Other/Unknown", 21: "Other/Unknown",
}

# -------------------
# clean + One-hot
# -------------------
def encode_admission_related(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # 1) mapping
    out["admission_type_label"] = out["admission_type_id"].map(ADMISSION_TYPE_MAP).fillna("Other/Unknown")
    out["discharge_disposition_label"] = out["discharge_disposition_id"].map(DISCHARGE_MAP).fillna("Other/Unknown")
    out["admission_source_label"] = out["admission_source_id"].map(ADMISSION_SOURCE_MAP).fillna("Other/Unknown")

    # 2) One-hot encoding
    dummies_type = pd.get_dummies(out["admission_type_label"], prefix="admtype", dtype=int)
    dummies_dis = pd.get_dummies(out["discharge_disposition_label"], prefix="dischg", dtype=int)
    dummies_source = pd.get_dummies(out["admission_source_label"], prefix="admsource", dtype=int)

    # 3) combine
    out = pd.concat([out, dummies_type, dummies_dis, dummies_source], axis=1)
    return out

# -------------------
# clean number_outpatient
# Most of the values is 0, bucketize into 3 categories
# 0,76556
# 1,7645
# 2,3234
# 3,1855
# 4,997
# 5,470
# 6,269
# 7,140
# 8,90
# 9,78
# -------------------

def bucketize_number_outpatient(df: pd.DataFrame, col: str = "number_outpatient") -> pd.DataFrame:
    """
    Pipeline step: bucketize number_outpatient into categories and one-hot encode.

    Buckets:
      - 0 time
      - 1–2 times
      - 3 times or more

    Adds new one-hot columns:
      - number_outpatient_bucket_1-2
      - number_outpatient_bucket_3+
    (0 是 baseline, dropped to avoid dummy variable trap)
    """
    out = df.copy()

    def bucketize(x):
        if x == 0:
            return "0"
        elif 1 <= x <= 2:
            return "1-2"
        else:
            return "3+"

    out[f"{col}_bucket"] = out[col].apply(bucketize)

    # Step 2: one-hot encode
    out = pd.get_dummies(
        out,
        columns=[f"{col}_bucket"],
        drop_first=False,   # drop baseline "0"
        dtype=int
    )

    return out


# -------------------
# clean num_lab_procedures
# -------------------
def bucketize_num_lab_procedures(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bucketize num_lab_procedures into categorical ranges:
      - 0–10   -> Low
      - 11–30  -> Medium
      - 31–60  -> High
      - 61+    -> Very High
    Adds one-hot encoded columns (no drop_first).
    """
    out = df.copy()
    bins = [-1, 10, 30, 60, np.inf]
    labels = ["Low", "Medium", "High", "Very_High"]

    out["num_lab_procedures_bucket"] = pd.cut(
        out["num_lab_procedures"], bins=bins, labels=labels
    )

    dummies = pd.get_dummies(
        out["num_lab_procedures_bucket"], prefix="num_lab_procedures_bucket", drop_first=False, dtype=int
    )
    out = pd.concat([out, dummies], axis=1)

    return out


# -------------------
# clean num_medications
# -------------------
def bucketize_num_medications(df: pd.DataFrame, col: str = "num_medications") -> pd.DataFrame:
    """
    Bucketize num_medications into clinically meaningful bins:
      - 0-5
      - 6-15
      - 16-30
      - 31+
    """
    bins = [-np.inf, 5, 15, 30, np.inf]
    labels = ["meds_low", "meds_medium", "meds_high", "meds_very_high"]
    df[f"{col}_bucket"] = pd.cut(df[col], bins=bins, labels=labels)

    # One-hot encode buckets
    dummies = pd.get_dummies(df[f"{col}_bucket"], prefix=col, drop_first=False, dtype=int)
    df = pd.concat([df, dummies], axis=1)

    return df.drop(columns=[f"{col}_bucket"])

# -------------------
# clean number_emergency
# -------------------
def bucketize_number_emergency(df: pd.DataFrame) -> pd.DataFrame:
    """Bucketize number_emergency into 0 vs 1+ categories and one-hot encode."""
    df = df.copy()
    df["number_emergency_bucket"] = df["number_emergency"].apply(lambda x: "0" if x == 0 else "1+")
    dummies = pd.get_dummies(
        df["number_emergency_bucket"], prefix="number_emergency_bucket", drop_first=False, dtype=int
    )
    df = pd.concat([df, dummies], axis=1)
    return df

# -------------------
# clean number_diagnoses
# -------------------
def bucketize_number_diagnoses(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simplified bucketization of 'number_diagnoses':
      - <=5   → 'low'
      - 6–8   → 'medium'
      - >=9   → 'high'
    Produces one-hot encoded columns, drops the original column.
    """
    bins = [-1, 5, 8, float("inf")]
    labels = ["low", "medium", "high"]

    df["number_diagnoses_bucket"] = pd.cut(
        df["number_diagnoses"],
        bins=bins,
        labels=labels
    )

    df = pd.get_dummies(df, columns=["number_diagnoses_bucket"], prefix="num_diag", drop_first=False, dtype=int)
    return df




# -----------------------------
# End-to-end builder
# -----------------------------

# ====== 新增：DataFrame 版本的入口 ======
def build_dataset_from_df(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df = fill_race_unknown(df, "race")
    df = regroup_medical_specialty(df, "medical_specialty", rare_threshold=800)
    df = clean_diag_columns(df, ("diag_1","diag_2","diag_3"))
    df = encode_diag_super_full(df)
    df = process_a1c(df, "A1Cresult")
    df = prune_columns(df)

    df = clean_gender(df, "gender")
    df = df.drop(columns=["gender"])

    df = clean_age(df, col="age")
    df = df.drop(columns=["age"])

    df = encode_medical_specialty(df, "medical_specialty")
    df = df.drop(columns=["medical_specialty"])

    medications = ["metformin", "glipizide", "glyburide", "insulin"]
    df = encode_medications(df, medications)
    df = df.drop(columns=medications)

    df = encode_change(df, "change")
    df = df.drop(columns=["change"])

    df = encode_diabetes_med(df, "diabetesMed")
    df = df.drop(columns=["diabetesMed"])

    df = encode_readmitted(df, "readmitted")
    df = df.drop(columns=["readmitted"])

    df = encode_admission_related(df)
    df = df.drop(columns=["admission_type_label",
                          "discharge_disposition_label",
                          "admission_source_label",
                          "admission_type_id",
                          "discharge_disposition_id",
                          "admission_source_id"])

    df = bucketize_number_outpatient(df)
    df = df.drop(columns=["number_outpatient"])

    df = bucketize_num_lab_procedures(df)
    df = df.drop(columns=["num_lab_procedures_bucket"])

    df = bucketize_num_medications(df, col="num_medications")

    df = bucketize_number_emergency(df)
    df = df.drop(columns=["number_emergency_bucket"])

    df = bucketize_number_diagnoses(df)

    # --- Final safety net: drop duplicate columns & rows ---
    # 2.1: remove duplicated column NAMES (keeps the first occurrence)
    df = df.loc[:, ~df.columns.duplicated()].copy()

    # 2.2: (optional but recommended) ensure unique encounters
    # If each encounter_id should be unique, keep the last built row per encounter:
    if "encounter_id" in df.columns:
        df = (df
              .sort_values("encounter_id")
              .drop_duplicates(subset=["encounter_id"], keep="last"))

    # 2.3: remove fully duplicated rows (rare, but cheap to do)
    df = df.drop_duplicates()

    return df




# -----------------------------
# CLI entry
# -----------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Build cleaned encounters dataset")
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Directory containing patient_encounters_2023.csv")
    parser.add_argument("--out", type=str, default=None,
                        help="Optional path to write cleaned CSV")
    args = parser.parse_args()

    # read the CSV in local dir -> DataFrame
    df_raw = load_data(args.data_dir)
    # use DataFrame run pipeline（also for Web upload）
    df = build_dataset_from_df(df_raw)

    print(f"Cleaned shape: {df.shape}")
    if args.out:
        out_path = Path(args.out)
        df.to_csv(out_path, index=False)
        print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
