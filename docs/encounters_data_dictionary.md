# Data Dictionary – encounters_clean.csv

This file documents the columns in the cleaned encounters dataset, updated for the latest pipeline.  

---

## Identifiers
- **encounter_id**: Unique identifier for each hospital encounter.  
- **patient_nbr**: Unique identifier for patient (anonymized).  

---

## Admission / Hospitalization Info
- **time_in_hospital**: Length of stay in days.  
- **num_lab_procedures**: Number of lab tests performed.  
- **num_procedures**: Number of procedures (non-medications).  
- **num_medications**: Number of distinct medications prescribed.  
- **number_outpatient**: Number of outpatient visits in the year before the encounter.  
- **number_emergency**: Number of emergency visits in the year before the encounter.  
- **number_inpatient**: Number of inpatient visits in the year before the encounter.  
- **number_diagnoses**: Number of distinct diagnoses coded for the encounter.  

---

## Admission / Discharge / Source (Mapped + One-hot)
- **admtype_***: One-hot encoded admission type.  
  - Categories: Emergency, Urgent, Elective, Newborn, Trauma Center, Other/Unknown (5/6/8 merged).  

- **dischg_***: One-hot encoded discharge disposition.  
  - Categories: Home, Transfer, AMA, Expired, Hospice, Still patient, Other/Unknown.  

- **admsource_***: One-hot encoded admission source.  
  - Categories: Referral, Transfer, Emergency, Court/Law, Birth, Other/Unknown.  

---

## Demographics
- **race_missing**: Indicator (1 if race was missing, else 0).  
- *(raw race column dropped after cleaning)*  
- **gender_Male**, **gender_Female**: One-hot encoded gender.  
- **age_group**: Ordinal encoding of age bins (0–9).  
- **age_num**: Numeric midpoint of the age bin (5, 15, …, 95).  

---

## Diagnoses (ICD-9 Super Groups)
- **diag_1_super_***, **diag_2_super_***, **diag_3_super_***: One-hot encoding of super-category for primary, secondary, tertiary diagnosis.  
  - Categories: Infectious, Neoplasms, Endocrine, Blood, Circulatory, Respiratory, Digestive, Genitourinary, Symptoms, E-code, V-code, Other, Unknown.  

- **any_super_***: Binary flag (1 if any of the three diagnoses fall into this category).  
- **count_super_***: Count (0–3) of diagnoses in this category.  
- **n_unique_diag_super**: Number of distinct super categories across diag_1/2/3.  
- **has_Ecode**, **has_Vcode**: Flags for whether any diagnosis was an E-code or V-code.  

---

## Medications
Each drug column has:  
- `<drug>_num`: Numeric encoding (No=0, Steady=1, Up=2, Down=3).  
- One-hot encoded columns for remaining categories (drop_first=True).  

Covered drugs:  
- **metformin**, **glipizide**, **glyburide**, **insulin**  

---

## A1C Test
- **A1Cresult_missing**: 1 if A1C result was missing, else 0.  
- **A1Cresult_num**: Numeric encoding (None=0, Norm=1, >7=2, >8=3).  

---

## Medical Specialty
- **specialty_***: One-hot encoded physician specialty.  
  - Rare specialties (count < 800) bucketed into `"Other"`.  
  - Missing values filled with `"Unknown"`.  

---

## Change Indicator
- **change_num**: Binary encoding (No=0, Ch=1).  
- One-hot encoded column for `"Ch"` (drop_first=True).  

---

## Diabetes Medication Flag
- **diabetesMed_num**: Binary encoding (No=0, Yes=1).  
- One-hot encoded column for `"Yes"` (drop_first=True).  

---

## Target Variable
- *(raw `readmitted` column dropped after cleaning)*  
- **readmitted_binary**: Binary target (1 if readmitted within 30 days, else 0).  
- **readmitted_>30**, **readmitted_NO**: One-hot encoding of original three-class target (with `<30` as reference due to drop_first=True).  
