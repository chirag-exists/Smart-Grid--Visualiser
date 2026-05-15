"""
=============================================================================
  Power Grid Predictive Monitoring - Model Training Pipeline
  File: train_model.py
  
  Trains an XGBoost classification model on the Dynamic Distribution
  Network PowerFlow dataset to predict grid stability (optimal_path_flag).
  
  Outputs:
    - grid_stability_model.pkl  (serialized XGBClassifier)
    - scaler.pkl                (fitted StandardScaler)
=============================================================================
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from xgboost import XGBClassifier
import joblib
import warnings

warnings.filterwarnings("ignore")

# ─── Configuration ───────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.20
MODEL_OUTPUT_PATH = "grid_stability_model.pkl"
SCALER_OUTPUT_PATH = "scaler.pkl"

# ─── Step 1: Auto-Detect and Load Dataset ────────────────────────────────────
print("=" * 70)
print("  POWER GRID STABILITY — MODEL TRAINING PIPELINE")
print("=" * 70)

# Locate the CSV file in the current working directory
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_files = glob.glob(os.path.join(script_dir, "*.csv"))

if not csv_files:
    print("[ERROR] No CSV files found in the working directory.")
    sys.exit(1)

# Auto-merge ALL CSVs found in the directory
print(f"\n[INFO] Found {len(csv_files)} CSV file(s):")
dataframes = []
for csv_path in csv_files:
    try:
        temp_df = pd.read_csv(csv_path)
        print(f"    + {os.path.basename(csv_path):50s} → {temp_df.shape[0]:>6} rows, {temp_df.shape[1]} cols")
        dataframes.append(temp_df)
    except Exception as e:
        print(f"    ! {os.path.basename(csv_path):50s} → SKIPPED (error: {e})")

if not dataframes:
    print("[ERROR] No valid CSV files could be read.")
    sys.exit(1)

# Concatenate all dataframes and remove exact duplicates
df = pd.concat(dataframes, ignore_index=True)
rows_before = len(df)
df = df.drop_duplicates()
rows_after = len(df)
dupes = rows_before - rows_after

print(f"\n[INFO] Combined dataset — Shape: {df.shape}")
if dupes > 0:
    print(f"[INFO] Removed {dupes} duplicate rows.")
print(f"[INFO] Total training samples: {rows_after}")

# ─── Step 2: Dataset Inspection ─────────────────────────────────────────────
print(f"\n{'─' * 70}")
print("  DATASET STRUCTURE OVERVIEW")
print(f"{'─' * 70}")
print(f"  Rows    : {df.shape[0]}")
print(f"  Columns : {df.shape[1]}")
print(f"\n  Column Details:")
for col in df.columns:
    dtype = df[col].dtype
    nulls = df[col].isnull().sum()
    print(f"    • {col:<30s} dtype={str(dtype):<10s}  nulls={nulls}")

# ─── Step 3: Feature Engineering & Preprocessing ────────────────────────────
print(f"\n{'─' * 70}")
print("  PREPROCESSING PIPELINE")
print(f"{'─' * 70}")

# Define the classification target column
TARGET_COLUMN = "optimal_path_flag"

# Columns to drop (non-predictive metadata)
DROP_COLUMNS = ["timestamp", "node_id", "connected_nodes", "reconfiguration_action"]

# Verify target column exists
if TARGET_COLUMN not in df.columns:
    print(f"[ERROR] Target column '{TARGET_COLUMN}' not found in dataset.")
    sys.exit(1)

# Drop non-feature columns
existing_drops = [col for col in DROP_COLUMNS if col in df.columns]
df_clean = df.drop(columns=existing_drops)
print(f"[INFO] Dropped non-predictive columns: {existing_drops}")

# Handle missing values — fill numeric with median, categorical with mode
numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df_clean.select_dtypes(include=["object"]).columns.tolist()

missing_before = df_clean.isnull().sum().sum()
if missing_before > 0:
    print(f"[INFO] Total missing values detected: {missing_before}")
    for col in numeric_cols:
        if df_clean[col].isnull().any():
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
            print(f"  → Filled '{col}' nulls with median = {median_val:.4f}")
    for col in categorical_cols:
        if df_clean[col].isnull().any():
            mode_val = df_clean[col].mode()[0]
            df_clean[col].fillna(mode_val, inplace=True)
            print(f"  → Filled '{col}' nulls with mode = '{mode_val}'")
else:
    print("[INFO] No missing values detected — dataset is clean.")

# Encode categorical 'load_type' column using Label Encoding
if "load_type" in categorical_cols:
    le = LabelEncoder()
    df_clean["load_type"] = le.fit_transform(df_clean["load_type"])
    class_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(f"[INFO] Encoded 'load_type': {class_mapping}")

# If target is textual (e.g., 'stable'/'unstable'), map to binary 0/1
if df_clean[TARGET_COLUMN].dtype == "object":
    unique_labels = df_clean[TARGET_COLUMN].unique()
    print(f"[INFO] Mapping target labels to binary: {unique_labels}")
    label_map = {label: idx for idx, label in enumerate(sorted(unique_labels))}
    df_clean[TARGET_COLUMN] = df_clean[TARGET_COLUMN].map(label_map)
    print(f"[INFO] Label map: {label_map}")

# ─── Step 4: Separate Features and Target ────────────────────────────────────
X = df_clean.drop(columns=[TARGET_COLUMN])
y = df_clean[TARGET_COLUMN]

FEATURE_NAMES = X.columns.tolist()
print(f"\n[INFO] Feature set ({len(FEATURE_NAMES)} features):")
for i, feat in enumerate(FEATURE_NAMES, 1):
    print(f"    {i:>2}. {feat}")

print(f"\n[INFO] Target distribution:")
target_counts = y.value_counts()
for label, count in target_counts.items():
    pct = (count / len(y)) * 100
    print(f"    Class {label}: {count} samples ({pct:.1f}%)")

# ─── Step 5: Scale Features ─────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"\n[INFO] Features scaled using StandardScaler (mean=0, std=1).")

# ─── Step 6: Train-Test Split ────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

print(f"[INFO] Train-Test split ({int((1-TEST_SIZE)*100)}/{int(TEST_SIZE*100)}):")
print(f"    Training samples : {X_train.shape[0]}")
print(f"    Testing samples  : {X_test.shape[0]}")

# ─── Step 7: Train XGBoost Classifier ───────────────────────────────────────
print(f"\n{'─' * 70}")
print("  MODEL TRAINING — XGBClassifier")
print(f"{'─' * 70}")

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    reg_alpha=0.01,
    reg_lambda=1.0,
    random_state=RANDOM_STATE,
    eval_metric="logloss",
    use_label_encoder=False,
)

print("[INFO] Training XGBoost model with hyperparameters:")
print(f"    n_estimators    : {model.n_estimators}")
print(f"    max_depth       : {model.max_depth}")
print(f"    learning_rate   : {model.learning_rate}")
print(f"    subsample       : {model.subsample}")
print(f"    colsample_bytree: {model.colsample_bytree}")

model.fit(X_train, y_train, verbose=False)
print("[INFO] Model training complete.")

# ─── Step 8: Evaluation ─────────────────────────────────────────────────────
print(f"\n{'─' * 70}")
print("  MODEL EVALUATION ON TEST SET")
print(f"{'─' * 70}")

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n  Overall Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

print(f"\n  Classification Report:")
report = classification_report(y_test, y_pred, target_names=["Stable (0)", "Unstable (1)"])
print(report)

print(f"  Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"    {cm[0]}")
print(f"    {cm[1]}")

# Feature importance ranking
print(f"\n  Top Feature Importances:")
importances = model.feature_importances_
feat_importance = sorted(
    zip(FEATURE_NAMES, importances), key=lambda x: x[1], reverse=True
)
for rank, (feat, imp) in enumerate(feat_importance[:10], 1):
    bar = "█" * int(imp * 50)
    print(f"    {rank:>2}. {feat:<28s} {imp:.4f}  {bar}")

# ─── Step 9: Save Model and Scaler Artifacts ────────────────────────────────
print(f"\n{'─' * 70}")
print("  SAVING ARTIFACTS")
print(f"{'─' * 70}")

model_save_path = os.path.join(script_dir, MODEL_OUTPUT_PATH)
scaler_save_path = os.path.join(script_dir, SCALER_OUTPUT_PATH)

joblib.dump(model, model_save_path)
print(f"[INFO] Model saved to:  {model_save_path}")

joblib.dump(scaler, scaler_save_path)
print(f"[INFO] Scaler saved to: {scaler_save_path}")

# Save feature names for reference
feature_info_path = os.path.join(script_dir, "feature_names.pkl")
joblib.dump(FEATURE_NAMES, feature_info_path)
print(f"[INFO] Feature names saved to: {feature_info_path}")

print(f"\n{'=' * 70}")
print("  TRAINING PIPELINE COMPLETED SUCCESSFULLY")
print(f"{'=' * 70}")
print("\n  Next steps:")
print("    1. Run 'python backend.py' to start the FastAPI prediction server.")
print("    2. Run 'streamlit run app.py' to launch the monitoring dashboard.")
print()
