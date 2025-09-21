# Readmission Model

This project contains pipelines and models for patient readmission prediction.

## Project Structure
- `pipelines/`: Main scripts for prediction and data processing.
  - `encounters_pipeline.py`
  - `app_shared.py`
  - `app_encounter.py`
  - `pages/`: Streamlit pages such as `1_EDA.py` and `2_Prediction.py`
- `models/`: Trained models and metadata files.
- `docs/`: Project documentation, e.g., data dictionary.
- `data/`: Data directory (currently empty).

## Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   
2. Run EDA / prediction scripts
   streamlit run pipelines/app_encounter.py
