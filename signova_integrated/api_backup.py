from pathlib import Path
import math
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="SIGNOVA API", description="Integrated stock prediction and monitoring prototype", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])
PROJECT_ROOT = Path.cwd()
OUTPUT_DIR = PROJECT_ROOT / "results" / "integrated"


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if pd.isna(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def read_csv(filename):
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"{filename} not found. Run the SIGNOVA monitoring pipeline first.")
    return pd.read_csv(path)


@app.get("/")
def home():
    return {"project": "SIGNOVA", "status": "running", "version": "0.1.0"}


@app.get("/api/dashboard")
def dashboard():
    perf = read_csv("performance_summary.csv")
    rel = read_csv("relationship_monitor.csv")
    alerts = read_csv("volatility_alerts.csv")
    preds = read_csv("predictions.csv")
    latest = preds.sort_values("Date").groupby("Model").tail(1)
    return clean({
        "ticker": "AAPL",
        "prediction_count": len(preds),
        "performance": perf.to_dict(orient="records"),
        "relationship_shift_count": int((rel["Warning"] == "RELATIONSHIP SHIFT").sum()),
        "volatility_alert_count": len(alerts),
        "latest_predictions": latest.to_dict(orient="records"),
    })


@app.get("/api/predictions")
def predictions():
    return clean(read_csv("predictions.csv").to_dict(orient="records"))


@app.get("/api/performance")
def performance():
    return clean(read_csv("performance_monitor.csv").to_dict(orient="records"))


@app.get("/api/relationships")
def relationships():
    return clean(read_csv("relationship_monitor.csv").to_dict(orient="records"))


@app.get("/api/alerts")
def alerts():
    return clean(read_csv("volatility_alerts.csv").to_dict(orient="records"))
