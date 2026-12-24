"""HTTP API for the existing SIGNOVA research outputs.

The API reads the checked-in research result CSVs and only reshapes their
records for the Android client. It does not retrain models or alter findings.
"""

from datetime import datetime
from http import HTTPStatus
import logging
import math
from pathlib import Path
import sys
import threading
import time
import uuid

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from backend.experiments import router as experiments_router
from backend.research_api import (
    datasets as research_datasets,
    false_alarms as research_false_alarms,
    models as research_models,
    router as research_router,
    scenario_results as research_scenario_results,
    scenarios as research_scenarios,
)


http_logger = logging.getLogger("signova.http")
http_logger.setLevel(logging.INFO)
http_logger.propagate = False
if not http_logger.handlers:
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    http_logger.addHandler(console_handler)

app = FastAPI(
    title="SIGNOVA API",
    description="API for SIGNOVA's existing stock prediction and monitoring research",
    version="1.1.0",
)
app.include_router(research_router)
app.include_router(experiments_router)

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
    "baseline": (RESULTS, "baseline_comparison.csv"),
    "predictions": (RESULTS, "baseline_predictions.csv"),
    "relationship": (RESULTS, "research_relationship_results.csv"),
    "rolling": (RESULTS, "rolling_relationship_results.csv"),
    "performance": (RESULTS, "research_performance_results.csv"),
}
_csv_lock = threading.Lock()
_csv_cache: dict[str, tuple[tuple[int, int], pd.DataFrame]] = {}


@app.middleware("http")
async def log_http_request(request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    started = time.perf_counter()
    status_code = 500
    client = request.client.host if request.client else "unknown"
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    except Exception:
        status_code = 500
        http_logger.exception("Unhandled request exception request_id=%s method=%s path=%s", request_id, request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal Server Error"},
            headers={"X-Request-ID": request_id},
        )
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000
        try:
            status_text = HTTPStatus(status_code).phrase
        except ValueError:
            status_text = "UNKNOWN"
        http_logger.info(
            "[REQUEST] %s %s | [REQUEST_ID] %s | [CLIENT] %s | [STATUS] %d %s | [DURATION] %.1f ms | %s",
            request.method,
            request.url.path,
            request_id,
            client,
            status_code,
            status_text,
            elapsed_ms,
            "SUCCESS" if status_code < 400 else "FAILURE",
        )


def load_data(name: str) -> pd.DataFrame:
    directory, filename = FILES[name]
    path = directory / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Research result unavailable: {filename}")
    try:
        stat = path.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
        with _csv_lock:
            cached = _csv_cache.get(name)
            if cached and cached[0] == signature:
                return cached[1]
            frame = pd.read_csv(path)
            _csv_cache[name] = (signature, frame)
            return frame
    except (OSError, pd.errors.ParserError) as exc:
        http_logger.exception("Could not read research result %s", filename)
        raise HTTPException(status_code=500, detail=f"Could not read research result: {filename}") from exc


def clean(value):
    """Convert pandas and numpy values to JSON-safe values."""
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


def current_relationships() -> tuple[pd.DataFrame, list[dict]]:
    frame = load_data("rolling")
    if frame.empty:
        return frame, []
    frame = frame.sort_values(["Signal_Available_Date", "Feature"], kind="stable")
    latest = frame.groupby("Feature", sort=False).tail(1)
    output = []
    for _, row in latest.iterrows():
        # Keep the complete research window sequence for the relationship chart.
        feature_rows = frame[frame["Feature"] == row["Feature"]]
        warning = str(row.get("Warning", "Unavailable"))
        status = "Warning" if "SHIFT" in warning.upper() or "WARN" in warning.upper() else "Stable"
        output.append({
            "name": str(row["Feature"]),
            "status": status,
            "currentValue": row.get("Correlation"),
            "previousValue": row.get("Previous_Correlation"),
            "change": row.get("Correlation_Change"),
            "detectedAt": row.get("Signal_Available_Date"),
            "evidence": (
                f"Backend research warning: {warning}. Rolling correlation "
                f"{row.get('Correlation')}; change from previous window "
                f"{row.get('Correlation_Change')}."
            ),
            "history": [
                {"date": item.get("Signal_Available_Date"), "value": item.get("Correlation")}
                for item in feature_rows.to_dict(orient="records")
            ],
        })
    return frame, clean(output)


def performance_series() -> pd.DataFrame:
    return load_data("performance").sort_values("Performance_Error_Available_Date", kind="stable")


@app.get("/")
def home():
    return {"project": "SIGNOVA", "status": "running", "version": app.version}


@app.get("/api/health")
def health():
    return {"status": "ok", "research_results_available": all((directory / filename).is_file() for directory, filename in FILES.values())}


@app.get("/api/dashboard")
def dashboard():
    baseline = load_data("baseline")
    predictions = load_data("predictions").sort_values("Date", kind="stable")
    rolling, predictors = current_relationships()
    performance = performance_series()
    latest_performance = performance.tail(1)
    rf = baseline[baseline["Model"].astype(str).str.contains("Random.Forest", case=False, regex=True)]
    metric = None if rf.empty else rf.iloc[0]
    latest_prediction = predictions.tail(1)
    model_catalog = research_models()
    scenario_catalog = research_scenarios()["scenarios"]
    dataset_count = research_datasets(scenario=None, seed=None)["total"]
    scenario_summary_count = research_scenario_results(
        scenario=None, model=None, strategy=None, limit=100, offset=0
    )["total"]
    research_summaries = research_scenario_results(
        scenario=None, model=None, strategy=None, limit=100, offset=0
    )["items"]
    false_alarm_summaries = research_false_alarms(
        scenario=None, model=None, strategy=None, limit=500, offset=0
    )
    detection_count = sum(bool(item.get("Detection")) for item in research_summaries)
    pre_change_false_alarm_count = sum(int(item.get("Pre_Change_False_Alarm_Episodes") or 0) for item in false_alarm_summaries["items"])
    nuisance_episode_count = sum(int(item.get("Nuisance_New_Post_Change_Episodes") or 0) for item in false_alarm_summaries["items"])

    warning_count = sum(item["status"] == "Warning" for item in predictors)
    if not latest_performance.empty and "Performance_Warning" in latest_performance:
        perf_warning = str(latest_performance.iloc[0]["Performance_Warning"])
    else:
        perf_warning = "Unavailable"
    warning_count += int("DEGRADATION" in perf_warning.upper())
    overall_status = "Warning" if warning_count else ("Monitoring" if predictors else "Unavailable")

    activities = []
    for predictor in predictors:
        if predictor["status"] == "Warning":
            activities.append({
                "title": "Relationship warning",
                "detail": f"{predictor['name']} · {predictor['evidence']}",
                "time": str(predictor.get("detectedAt") or "Date unavailable"),
                "sortDate": str(predictor.get("detectedAt") or ""),
            })
    warning_rows = performance[performance["Performance_Warning"].astype(str).str.contains("DEGRADATION", case=False)]
    if not warning_rows.empty:
        item = warning_rows.iloc[-1]
        activities.append({
            "title": "Performance degradation warning",
            "detail": f"Rolling MAE {item.get('Rolling_MAE')} · threshold {item.get('Performance_Threshold')}",
            "time": str(item.get("Performance_Error_Available_Date") or "Date unavailable"),
            "sortDate": str(item.get("Performance_Error_Available_Date") or ""),
        })
    if not latest_prediction.empty:
        activities.append({
            "title": "Out-of-sample prediction",
            "detail": "Historical Random Forest result from the baseline evaluation.",
            "time": str(latest_prediction.iloc[0]["Date"]),
            "sortDate": str(latest_prediction.iloc[0]["Date"]),
        })
    activities = sorted(activities, key=lambda item: item["sortDate"], reverse=True)[:8]
    for item in activities:
        item.pop("sortDate", None)

    return clean({
        "ticker": "AAPL",
        "companyName": "Apple Inc.",
        "dataset": "AAPL historical research dataset · 2015–2026",
        "modelId": "Random_Forest · baseline comparison",
        "overallStatus": overall_status,
        "warningCount": warning_count,
        "latestPrediction": None if latest_prediction.empty else latest_prediction.iloc[-1]["Random_Forest_Prediction"],
        "mae": None if metric is None else metric.get("MAE"),
        "rmse": None if metric is None else metric.get("RMSE"),
        "r2": None if metric is None else metric.get("R2"),
        "predictors": predictors,
        "activity": activities,
        "updatedAt": None if rolling.empty else rolling.iloc[-1].get("Signal_Available_Date"),
        "availableModels": [model["id"] for model in model_catalog["models"]],
        "availableScenarios": [
            {"id": item["id"], "label": item["label"]}
            for item in scenario_catalog
        ],
        "controlledDatasetCount": dataset_count,
        "researchSummaryCount": scenario_summary_count,
        "detectionSummaryCount": detection_count,
        "falseAlarmSummaryCount": false_alarm_summaries["total"],
        "preChangeFalseAlarmEpisodeCount": pre_change_false_alarm_count,
        "nuisanceEpisodeCount": nuisance_episode_count,
    })


@app.get("/api/relationships")
def relationships():
    frame, predictors = current_relationships()
    if frame.empty:
        return {"ticker": "AAPL", "period": None, "predictors": [], "updatedAt": None}
    latest = frame.iloc[-1]
    return clean({
        "ticker": "AAPL",
        "period": f"{latest.get('Window_Start')} – {latest.get('Window_End')}",
        "predictors": predictors,
        "updatedAt": latest.get("Signal_Available_Date"),
    })


@app.get("/api/performance")
def performance():
    frame = performance_series()
    baseline = load_data("baseline")
    rf = baseline[baseline["Model"].astype(str).str.contains("Random.Forest", case=False, regex=True)]
    metric = None if rf.empty else rf.iloc[0]
    latest = frame.tail(1)
    if latest.empty:
        degradation = None
        summary = "No out-of-sample performance observations are available."
    else:
        row = latest.iloc[-1]
        degradation = str(row.get("Performance_Warning", "Unavailable"))
        summary = ("MAE, RMSE, and R² are from the backend's baseline holdout evaluation. "
                   f"The trend chart uses walk-forward Rolling_MAE; latest labeled observation "
                   f"available {row.get('Performance_Error_Available_Date')}; research status: {degradation}.")
    chart = frame.tail(250)
    return clean({
        "mae": None if metric is None else metric.get("MAE"),
        "rmse": None if metric is None else metric.get("RMSE"),
        "r2": None if metric is None else metric.get("R2"),
        "maeHistory": [
            {"date": row.get("Performance_Error_Available_Date"), "value": row.get("Rolling_MAE")}
            for row in chart.to_dict(orient="records") if pd.notna(row.get("Rolling_MAE"))
        ],
        "rmseHistory": [],
        "r2History": [],
        "actual": [
            {"date": row.get("Performance_Error_Available_Date"), "value": row.get("Actual_Return")}
            for row in chart.to_dict(orient="records")
        ],
        "predicted": [
            {"date": row.get("Performance_Error_Available_Date"), "value": row.get("Predicted_Return")}
            for row in chart.to_dict(orient="records")
        ],
        "evaluationSummary": summary,
        "degradationIndicator": degradation,
    })


@app.get("/api/predictions")
def predictions():
    frame = load_data("predictions").sort_values("Date", kind="stable")
    if frame.empty:
        return {"ticker": "AAPL", "modelId": "Random_Forest", "horizon": "Future_Return_5", "features": [], "target": "Future_Return_5", "history": [], "actual": [], "predicted": []}
    tail = frame.tail(250)
    latest = frame.iloc[-1]
    return clean({
        "ticker": "AAPL",
        "modelId": "Random_Forest · baseline comparison",
        "predictionDate": latest.get("Date"),
        "horizon": "Five-observation forward return · historical labeled evaluation",
        "predictedReturn": latest.get("Random_Forest_Prediction"),
        "algorithm": "Random Forest (baseline evaluation)",
        "features": ["Daily_Return", "Momentum_5", "Volatility_10", "Price_to_MA10", "Volume_Change"],
        "target": "Future_Return_5",
        "history": [
            {"date": row.get("Date"), "predictedReturn": row.get("Random_Forest_Prediction"), "actualReturn": row.get("Actual_Return"), "status": "Historical out-of-sample"}
            for row in tail.to_dict(orient="records")
        ],
        "actual": [{"date": row.get("Date"), "value": row.get("Actual_Return")} for row in tail.to_dict(orient="records")],
        "predicted": [{"date": row.get("Date"), "value": row.get("Random_Forest_Prediction")} for row in tail.to_dict(orient="records")],
    })


@app.get("/api/baseline")
def baseline():
    frame = load_data("baseline")
    prediction_count = len(load_data("predictions"))
    models = []
    for row in frame.to_dict(orient="records"):
        models.append({
            "model": row.get("Model"),
            "mae": row.get("MAE"),
            "rmse": row.get("RMSE"),
            "r2": row.get("R2"),
            "evaluationStatus": "Historical holdout evaluation",
        })
    prediction_dates = load_data("predictions")["Date"]
    period = f"{prediction_dates.iloc[0]} – {prediction_dates.iloc[-1]}" if not prediction_dates.empty else None
    return clean({"evaluationPeriod": period, "sampleCount": prediction_count, "models": models})
