from pathlib import Path
import math
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="SIGNOVA API",
    description="Stock prediction and model monitoring research API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "research"

FILES = {
    "baseline": "baseline_comparison.csv",
    "predictions": "baseline_predictions.csv",
    "relationship": "research_relationship_results.csv",
    "rolling": "rolling_relationship_results.csv",
    "performance": "research_performance_results.csv",
}


def load_data(name):
    path = RESULTS / FILES[name]

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"{name} results not found"
        )

    return pd.read_csv(path)
def clean_json(data):
    if isinstance(data, dict):
        return {k: clean_json(v) for k, v in data.items()}

    if isinstance(data, list):
        return [clean_json(v) for v in data]

    if hasattr(data, "item"):
        data = data.item()

    if isinstance(data, float) and not math.isfinite(data):
        return None

    if pd.isna(data):
        return None

    return data

@app.get("/")
def home():
    return {
        "project": "SIGNOVA",
        "status": "running",
        "version": "1.0.0"
    }


@app.get("/api/dashboard")
def dashboard():
    baseline = load_data("baseline")
    relationship = load_data("rolling")
    performance = load_data("performance")

    result = {
        "baseline": baseline.to_dict(orient="records"),
        "relationship_warnings": int(
            (relationship["Warning"] == "RELATIONSHIP SHIFT").sum()
        ),
        "performance_warnings": int(
            (performance["Performance_Warning"] == "PERFORMANCE DEGRADATION").sum()
        ),
        "latest_performance": performance.tail(1).to_dict(orient="records")
    }

    return clean_json(result)

@app.get("/api/relationships")
def relationships():
    data = load_data("rolling").to_dict(orient="records")
    return clean_json(data)


@app.get("/api/performance")
def performance():
    data = load_data("performance").to_dict(orient="records")
    return clean_json(data)


@app.get("/api/predictions")
def predictions():
    data = load_data("predictions").to_dict(orient="records")
    return clean_json(data)

@app.get("/api/baseline")
def baseline():
    return load_data("baseline").to_dict(orient="records")