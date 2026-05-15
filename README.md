# ⚡ Power Grid Predictive Monitoring & Outage Detection

A real-time power grid stability monitoring system that predicts outages across a 48-node distribution network using machine learning.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-ML%20Engine-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)

## 🏗️ Architecture

```
CSV Dataset → train_model.py → Model (.pkl)
                                    ↓
                              backend.py (FastAPI :8000)
                                    ↓
                              app.py (Streamlit :8501)
```

| File | Purpose |
|------|---------|
| `train_model.py` | XGBoost model training pipeline (auto-merges all CSVs) |
| `backend.py` | FastAPI prediction API with `/predict` and `/predict_batch` endpoints |
| `app.py` | Streamlit dashboard with city-grid outage map |

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install pandas numpy scikit-learn xgboost joblib fastapi uvicorn pydantic requests streamlit plotly
```

### 2. Train the Model
```bash
python train_model.py
```
> Drop additional CSV files in the folder — the script auto-merges all datasets.

### 3. Start Backend API
```bash
python backend.py
```

### 4. Launch Dashboard
```bash
python -m streamlit run app.py
```

## 📊 Dataset

Uses the **Dynamic Distribution Network PowerFlow** dataset with 19 columns:
- **Telemetry**: voltage, active/reactive power, power loss, resistance, power factor
- **Categorical**: load type (Residential/Industrial/Commercial), switch status, breaker events
- **Engineered**: rolling averages, lagged power, load gradient, PCA components
- **Target**: `optimal_path_flag` (0 = Stable, 1 = Unstable)

## 🖥️ Dashboard Features

- **City Grid Map** — 48 nodes displayed as real-world locations (homes 🏠, factories 🏭, offices 🏢)
- **Live Outage Alerts** — Critical/warning nodes ranked by fault probability
- **Interactive Tooltips** — Hover for voltage, power, breaker status per location
- **Manual Predictor** — Custom telemetry input for ad-hoc analysis

## 📁 Project Structure

```
PBL AI/
├── train_model.py          # Model training pipeline
├── backend.py              # FastAPI prediction server
├── app.py                  # Streamlit dashboard UI
├── city_map_bg.png         # Dashboard map background
├── *.csv                   # Dataset(s)
├── .gitignore
└── README.md
```

---
*PBL Semester 2 Project — Power Grid Predictive Monitoring*
