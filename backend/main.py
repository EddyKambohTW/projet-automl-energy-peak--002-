"""
FastAPI Prediction Backend for energy consumption regression.
- Loads the @champion H2O model from MLflow at startup.
- POST /predict accepts a CSV and returns continuous predictions.
"""
import io
import os

import h2o
import mlflow
import mlflow.h2o
import pandas as pd
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from utils.data_processing import match_col_types, separate_id_col

# Configuration from environment
MODEL_NAME = os.getenv("MODEL_NAME", "energy-consumption-automl")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
TARGET_COL = "energie_totale_consommee"

app = FastAPI(
    title="Energy Consumption AutoML API",
    description="Predict total energy consumption (kWh) from weather, thermostat and calendar features.",
    version="1.0.0",
)

# Global model handle
best_model = None


@app.on_event("startup")
def load_model():
    global best_model
    print(f"Connecting to MLflow at {TRACKING_URI}")
    mlflow.set_tracking_uri(TRACKING_URI)
    h2o.init(max_mem_size="2G", nthreads=-1)

    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    print(f"Loading model: {model_uri}")
    best_model = mlflow.h2o.load_model(model_uri)
    print(f"Model loaded successfully: {best_model.model_id}")


@app.get("/health", response_class=PlainTextResponse)
def health():
    return "OK"


@app.get("/", response_class=HTMLResponse)
def root():
    return """
    <html>
        <head><title>Energy Consumption AutoML</title></head>
        <body style="font-family: sans-serif; max-width: 700px; margin: 40px auto;">
            <h1>⚡ Energy Consumption Prediction API</h1>
            <p>H2O AutoML + MLflow + FastAPI</p>
            <ul>
                <li><a href="/docs">Interactive API docs (Swagger)</a></li>
                <li><a href="/health">Health check</a></li>
            </ul>
            <p>POST a CSV file to <code>/predict</code> to obtain continuous energy predictions.</p>
        </body>
    </html>
    """


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accept a CSV file (multipart/form-data) and return a JSON list of predicted
    energy consumption values (float).
    """
    if best_model is None:
        return JSONResponse(status_code=503, content={"error": "Model not loaded yet"})

    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": f"Cannot parse CSV: {e}"})

    # Separate optional ID column
    features, ids = separate_id_col(df)

    # Drop target if present (for labeled evaluation files)
    if TARGET_COL in features.columns:
        features = features.drop(columns=[TARGET_COL])

    # Align column types with training set
    try:
        X_h2o = match_col_types(features)
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": f"Column type alignment failed: {e}"})

    # Predict
    preds = best_model.predict(X_h2o)
    pred_values = preds.as_data_frame()["predict"].tolist()

    # Build response
    if ids is not None:
        result = {str(i): float(p) for i, p in zip(ids, pred_values)}
    else:
        result = [float(p) for p in pred_values]

    return JSONResponse(content=result)
