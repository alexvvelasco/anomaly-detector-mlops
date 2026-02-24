# SYSTEM SPEC — Anomaly Detector Project

## 1) Purpose
This repository provides a machine health prediction system with:
- A Streamlit UI for interactive analysis and prediction
- ML models for:
  1) Failure / anomaly classification
  2) Remaining Useful Life (RUL) regression
- Optional capability to train a new model on user-uploaded datasets

This spec defines the production-facing system boundaries, contracts, and artifacts.

---

## 2) Tasks (What the system does)

### Task A — Classification (Failure Risk / Anomaly)
- Goal: Predict whether a machine is likely to fail / be anomalous.
- Target column: `is_anomaly` (or equivalent)
- Output: `{ prediction, probability, model_version }`

### Task B — Regression (Remaining Useful Life)
- Goal: Predict Remaining Useful Life in days.
- Target column: `RUL` (days)
- Output: `{ rul_days, model_version }`

---

## 3) Canonical Inputs (What the models expect)

### A) Classification input schema (best model)
- Expected feature columns (order matters if using numpy arrays; order does not matter if using pandas with column names):
  - TODO: list the exact features used by the saved classifier model (best model)

Example:
- Machine_Type
- Installation_Year
- Operational_Hours
- Temperature_C
- Vibration_mms
- Sound_dB
- Oil_Level_pct
- Coolant_Level_pct
- Power_Consumption_kW
- Last_Maintenance_Days_Ago
- Failure_History_Count
- Maintenance_History_Count
- Heat_Index



### B) Regression input schema (best model)
- Expected feature columns:
  - TODO: list the exact features used by the saved regression model (best model)

---

## 4) Artifacts (What is stored and versioned)

### Current production candidate models
- Classifier model artifact: `save_best_model.sav`
- Regression model artifact: `save_best_regression_model.sav`

Artifact format:
- `.sav` (pickle/joblib)

Artifact location:
- TODO: confirm exact paths in repo (root vs notebooks folder)

---

## 5) System Decision: Public API Contract (future)
The system will expose both tasks via separate endpoints and stable schemas.

Planned endpoints:
- `GET /health`
- `POST /predict/failure`
- `POST /predict/rul`

Request and response JSON will follow the canonical schemas above.

---

## 6) Notes / Assumptions
- TODO: Is preprocessing included inside the saved model object (Pipeline)?
  - If yes: API can accept raw numeric inputs and call model directly.
  - If no: API must apply preprocessing before prediction.

- TODO: Confirm whether the classifier supports probability outputs (`predict_proba`) or only decision score.
