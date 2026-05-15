"""
=============================================================================
  Power Grid Predictive Monitoring - Backend API Gateway
  File: backend.py
  
  A FastAPI micro-service that loads the pre-trained XGBoost model and
  StandardScaler, exposes a /predict POST endpoint accepting raw grid
  telemetry features, and returns a JSON response with fault probability
  and categorical status.
  
  Run with:  uvicorn backend:app --host 127.0.0.1 --port 8000 --reload
=============================================================================
"""

import os
import sys
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager

# ─── Configuration ───────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "grid_stability_model.pkl")
SCALER_PATH = os.path.join(SCRIPT_DIR, "scaler.pkl")

# Probability thresholds for status classification
CRITICAL_THRESHOLD = 0.70   # >= 70% fault probability → CRITICAL
WARNING_THRESHOLD = 0.40    # >= 40% fault probability → WARNING
# Below 40% → NOMINAL

# ─── Global Model References ────────────────────────────────────────────────
model = None
scaler = None


# ─── Application Lifespan (startup / shutdown) ──────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML model and scaler into memory on application startup."""
    global model, scaler
    
    print("=" * 60)
    print("  POWER GRID BACKEND — STARTUP SEQUENCE")
    print("=" * 60)
    
    # Load the trained XGBoost model
    if not os.path.exists(MODEL_PATH):
        print(f"[FATAL] Model file not found: {MODEL_PATH}")
        print("[HINT]  Run 'python train_model.py' first to generate artifacts.")
        sys.exit(1)
    
    try:
        model = joblib.load(MODEL_PATH)
        print(f"[OK] Model loaded from: {MODEL_PATH}")
    except Exception as e:
        print(f"[FATAL] Could not load model: {e}")
        sys.exit(1)
    
    # Load the fitted StandardScaler
    if not os.path.exists(SCALER_PATH):
        print(f"[FATAL] Scaler file not found: {SCALER_PATH}")
        print("[HINT]  Run 'python train_model.py' first to generate artifacts.")
        sys.exit(1)
    
    try:
        scaler = joblib.load(SCALER_PATH)
        print(f"[OK] Scaler loaded from: {SCALER_PATH}")
    except Exception as e:
        print(f"[FATAL] Could not load scaler: {e}")
        sys.exit(1)
    
    print("\n[READY] Backend API is live at http://127.0.0.1:8000")
    print("[DOCS]  Interactive docs at http://127.0.0.1:8000/docs")
    print("=" * 60)
    
    yield  # Application runs here
    
    # Shutdown cleanup
    print("\n[INFO] Backend shutting down gracefully.")


# ─── FastAPI Application Instance ───────────────────────────────────────────
app = FastAPI(
    title="Power Grid Predictive Monitoring API",
    description=(
        "Real-time fault prediction endpoint for power distribution networks. "
        "Accepts grid telemetry features and returns instability probability "
        "with a categorical risk assessment."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for frontend communication (Streamlit runs on a different port)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Pydantic Data Contract — Input Schema ──────────────────────────────────
class GridTelemetryInput(BaseModel):
    """
    Input payload schema matching the exact feature set used during
    model training. Each field corresponds to a column in the 
    Dynamic Distribution Network PowerFlow dataset.
    """
    voltage_level: float = Field(
        ..., ge=200.0, le=260.0,
        description="Bus voltage level in volts (V). Nominal range: 210–245V."
    )
    active_power_kw: float = Field(
        ..., ge=0.0, le=500.0,
        description="Active power demand at node in kilowatts (kW)."
    )
    reactive_power_kvar: float = Field(
        ..., ge=0.0, le=200.0,
        description="Reactive power demand at node in kilovolt-amperes reactive (kVAR)."
    )
    power_loss_kw: float = Field(
        ..., ge=0.0, le=150.0,
        description="Power loss in the distribution line segment (kW)."
    )
    resistance_ohm: float = Field(
        ..., ge=0.0, le=2.0,
        description="Line resistance in ohms (Ω)."
    )
    load_type: int = Field(
        ..., ge=0, le=2,
        description="Load category: 0=Commercial, 1=Industrial, 2=Residential."
    )
    switch_status: int = Field(
        ..., ge=0, le=1,
        description="Switch state: 0=Open, 1=Closed."
    )
    breaker_event: int = Field(
        ..., ge=0, le=1,
        description="Breaker trip event: 0=No event, 1=Breaker tripped."
    )
    power_factor: float = Field(
        ..., ge=0.80, le=1.00,
        description="Power factor at the node (cosφ). Range: 0.80–1.00."
    )
    rolling_avg_power_kw: float = Field(
        ..., ge=0.0, le=400.0,
        description="Rolling average of active power over a time window (kW)."
    )
    lag1_active_power_kw: float = Field(
        ..., ge=0.0, le=400.0,
        description="Lagged (t-1) active power reading (kW)."
    )
    load_gradient_kw: float = Field(
        ..., ge=-100.0, le=100.0,
        description="Rate of change in load demand (kW/interval)."
    )
    pca_component_1: float = Field(
        ..., ge=-5.0, le=5.0,
        description="First principal component from PCA decomposition."
    )
    pca_component_2: float = Field(
        ..., ge=-5.0, le=5.0,
        description="Second principal component from PCA decomposition."
    )

    class Config:
        json_schema_extra = {
            "example": {
                "voltage_level": 230.5,
                "active_power_kw": 185.0,
                "reactive_power_kvar": 72.5,
                "power_loss_kw": 18.3,
                "resistance_ohm": 0.55,
                "load_type": 1,
                "switch_status": 1,
                "breaker_event": 0,
                "power_factor": 0.935,
                "rolling_avg_power_kw": 160.0,
                "lag1_active_power_kw": 175.0,
                "load_gradient_kw": -12.5,
                "pca_component_1": 0.45,
                "pca_component_2": -0.32,
            }
        }


# ─── Pydantic Data Contract — Output Schema ─────────────────────────────────
class PredictionResponse(BaseModel):
    """Response payload containing the prediction results."""
    fault_probability: float = Field(
        ..., description="Probability of grid instability (0.0 to 1.0)."
    )
    fault_probability_pct: float = Field(
        ..., description="Fault probability expressed as a percentage."
    )
    status: str = Field(
        ..., description="Categorical risk level: NOMINAL / WARNING / CRITICAL INSTABILITY."
    )
    prediction_class: int = Field(
        ..., description="Binary prediction: 0=Stable, 1=Unstable."
    )
    confidence: float = Field(
        ..., description="Model confidence in the predicted class."
    )


# ─── Utility: Classify Status from Probability ──────────────────────────────
def classify_status(probability: float) -> str:
    """Map fault probability to human-readable risk category."""
    if probability >= CRITICAL_THRESHOLD:
        return "CRITICAL INSTABILITY"
    elif probability >= WARNING_THRESHOLD:
        return "WARNING"
    else:
        return "NOMINAL"


# ─── API Endpoints ──────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    """Health check endpoint — confirms the API is operational."""
    return {
        "service": "Power Grid Predictive Monitoring API",
        "status": "online",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "version": "1.0.0",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Detailed health check with component status."""
    return {
        "api": "healthy",
        "model": "loaded" if model is not None else "not loaded",
        "scaler": "loaded" if scaler is not None else "not loaded",
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_grid_stability(payload: GridTelemetryInput):
    """
    Predict grid stability from incoming telemetry features.
    
    Accepts raw feature values, applies the same StandardScaler 
    transformation used during training, and returns the fault
    probability along with a categorical risk assessment.
    """
    # Validate that model and scaler are available
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503,
            detail="Model or scaler not loaded. Ensure 'train_model.py' was executed first.",
        )
    
    try:
        # Assemble the feature vector in the exact order expected by the model
        feature_vector = np.array([[
            payload.voltage_level,
            payload.active_power_kw,
            payload.reactive_power_kvar,
            payload.power_loss_kw,
            payload.resistance_ohm,
            payload.load_type,
            payload.switch_status,
            payload.breaker_event,
            payload.power_factor,
            payload.rolling_avg_power_kw,
            payload.lag1_active_power_kw,
            payload.load_gradient_kw,
            payload.pca_component_1,
            payload.pca_component_2,
        ]])
        
        # Apply the same scaling transformation from the training pipeline
        feature_scaled = scaler.transform(feature_vector)
        
        # Compute probability vector [P(stable), P(unstable)]
        probabilities = model.predict_proba(feature_scaled)[0]
        fault_probability = float(probabilities[1])  # P(unstable)
        
        # Determine the predicted class
        prediction_class = int(model.predict(feature_scaled)[0])
        
        # Compute confidence (probability of the predicted class)
        confidence = float(probabilities[prediction_class])
        
        # Derive categorical status from fault probability
        status = classify_status(fault_probability)
        
        return PredictionResponse(
            fault_probability=round(fault_probability, 4),
            fault_probability_pct=round(fault_probability * 100, 2),
            status=status,
            prediction_class=prediction_class,
            confidence=round(confidence, 4),
        )
    
    except ValueError as ve:
        raise HTTPException(
            status_code=422,
            detail=f"Feature processing error: {str(ve)}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction engine error: {str(e)}",
        )


# ─── Batch Prediction Schemas ───────────────────────────────────────────────
class NodeTelemetryInput(BaseModel):
    """Single node telemetry reading with node_id for batch processing."""
    node_id: int = Field(..., description="Distribution network node identifier.")
    voltage_level: float
    active_power_kw: float
    reactive_power_kvar: float
    power_loss_kw: float
    resistance_ohm: float
    load_type: int
    switch_status: int
    breaker_event: int
    power_factor: float
    rolling_avg_power_kw: float
    lag1_active_power_kw: float
    load_gradient_kw: float
    pca_component_1: float
    pca_component_2: float


class BatchPredictionRequest(BaseModel):
    """Batch request containing telemetry for multiple nodes."""
    nodes: list[NodeTelemetryInput]


class NodePredictionResult(BaseModel):
    """Prediction result for a single node."""
    node_id: int
    fault_probability: float
    fault_probability_pct: float
    status: str
    prediction_class: int
    confidence: float


class BatchPredictionResponse(BaseModel):
    """Response containing predictions for all submitted nodes."""
    total_nodes: int
    critical_count: int
    warning_count: int
    nominal_count: int
    predictions: list[NodePredictionResult]


@app.post("/predict_batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(payload: BatchPredictionRequest):
    """
    Predict grid stability for multiple nodes in a single request.
    Returns per-node predictions along with aggregate health counts.
    """
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503,
            detail="Model or scaler not loaded.",
        )

    try:
        results = []
        for node in payload.nodes:
            feature_vector = np.array([[
                node.voltage_level, node.active_power_kw,
                node.reactive_power_kvar, node.power_loss_kw,
                node.resistance_ohm, node.load_type,
                node.switch_status, node.breaker_event,
                node.power_factor, node.rolling_avg_power_kw,
                node.lag1_active_power_kw, node.load_gradient_kw,
                node.pca_component_1, node.pca_component_2,
            ]])
            feature_scaled = scaler.transform(feature_vector)
            probabilities = model.predict_proba(feature_scaled)[0]
            fault_prob = float(probabilities[1])
            pred_class = int(model.predict(feature_scaled)[0])
            confidence = float(probabilities[pred_class])
            status = classify_status(fault_prob)

            results.append(NodePredictionResult(
                node_id=node.node_id,
                fault_probability=round(fault_prob, 4),
                fault_probability_pct=round(fault_prob * 100, 2),
                status=status,
                prediction_class=pred_class,
                confidence=round(confidence, 4),
            ))

        critical = sum(1 for r in results if r.status == "CRITICAL INSTABILITY")
        warning = sum(1 for r in results if r.status == "WARNING")
        nominal = sum(1 for r in results if r.status == "NOMINAL")

        return BatchPredictionResponse(
            total_nodes=len(results),
            critical_count=critical,
            warning_count=warning,
            nominal_count=nominal,
            predictions=results,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


# ─── Direct Execution (development convenience) ─────────────────────────────
if __name__ == "__main__":
    import uvicorn
    print("\n[INFO] Launching backend server in development mode...")
    uvicorn.run(
        "backend:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info",
    )
