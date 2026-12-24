from functools import lru_cache
from pathlib import Path
import math
import threading

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="SIGNOVA API",
    description="Integrated stock prediction and monitoring prototype",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Resolve paths from this file, not the shell's current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "results" / "integrated"

# Cache each CSV in memory. The file's modification time and size are part of
# the cache key, so a newly generated pipeline output is picked up automatically.
_cache_lock = threading.Lock()


@lru_cache(maxsize=16)
def _load_csv_cached(filename: str, modified_ns: int, file_size: int) -> pd.DataFrame:
    del modified_ns, file_size  # Included in the cache key to invalidate stale data.
    path = OUTPUT_DIR / filename
    return pd.read_csv(path)


def read_csv(filename: str) -> pd.DataFrame:
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"{filename} not found. Run the SIGNOVA monitoring pipeline first.",
        )

    stat = path.stat()
    with _cache_lock:
        return _load_csv_cached(filename, stat.st_mtime_ns, stat.st_size)


def clean(value):
    """Convert pandas/numpy values into JSON-safe Python values."""
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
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

    if hasattr(value, "isoformat"):
        return value.isoformat()

    # Ensure numpy scalar values that did not convert above are handled.
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    return value


def paginated_response(filename: str, limit: int, offset: int):
    df = read_csv(filename)
    total = len(df)
    page = df.iloc[offset : offset + limit]
    return clean({
        "total": total,
        "limit": limit,
        "offset": offset,
        "returned": len(page),
        "items": page.to_dict(orient="records"),
    })


@app.get("/")
def home():
    return {"project": "SIGNOVA", "status": "running", "version": "0.2.0"}


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "output_directory_exists": OUTPUT_DIR.exists(),
        "output_directory": str(OUTPUT_DIR),
    }


@app.get("/api/dashboard")
def dashboard():
    perf = read_csv("performance_summary.csv")
    rel = read_csv("relationship_monitor.csv")
    alerts_df = read_csv("volatility_alerts.csv")
    preds = read_csv("predictions.csv")

    latest = preds.sort_values("Date").groupby("Model", sort=False).tail(1)

    return clean({
        "ticker": "AAPL",
        "prediction_count": len(preds),
        "performance": perf.to_dict(orient="records"),
        "relationship_shift_count": int(
            (rel["Warning"] == "RELATIONSHIP SHIFT").sum()
        ),
        "volatility_alert_count": len(alerts_df),
        "latest_predictions": latest.to_dict(orient="records"),
    })


@app.get("/api/predictions")
def predictions(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    return paginated_response("predictions.csv", limit, offset)


@app.get("/api/performance")
def performance(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    return paginated_response("performance_monitor.csv", limit, offset)


@app.get("/api/relationships")
def relationships(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    return paginated_response("relationship_monitor.csv", limit, offset)


@app.get("/api/alerts")
def alerts(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    return paginated_response("volatility_alerts.csv", limit, offset)
