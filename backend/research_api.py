"""Read-only API for committed controlled SIGNOVA research artifacts."""

from functools import lru_cache
import json
from pathlib import Path
import threading

import pandas as pd
from fastapi import APIRouter, HTTPException, Query


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "results" / "controlled_experiments" / "stage7A_v3"
STAGE7D_DIR = PROJECT_ROOT / "results" / "controlled_experiments" / "stage7D_multimodel"
STRICT_DIR = PROJECT_ROOT / "results" / "controlled_experiments" / "stage7D_strict_evaluation_v2"

SCENARIOS = {
    "C0": {"id": "C0", "name": "C0_stable", "label": "Stable relationship", "description": "Stable controlled relationship; used to assess false alarms."},
    "C1": {"id": "C1", "name": "C1_gradual_weakening", "label": "Gradual weakening", "description": "The injected primary-feature coefficient weakens gradually after the change point."},
    "C2": {"id": "C2", "name": "C2_disappearance", "label": "Relationship disappearance", "description": "The injected primary-feature coefficient becomes zero after the change point."},
    "C3": {"id": "C3", "name": "C3_reversal", "label": "Relationship reversal", "description": "The injected primary-feature coefficient reverses sign after the change point."},
    "C4": {"id": "C4", "name": "C4_nuisance_variation", "label": "Nuisance variation", "description": "The primary predictor's marginal distribution changes while its structural coefficient remains unchanged."},
}
SCENARIO_BY_NAME = {item["name"]: key for key, item in SCENARIOS.items()}
MODELS = [
    {"id": "Ridge", "label": "Ridge Regression", "implementation": "Standardized NumPy Ridge with alpha=1.0 in the Stage 7D runner."},
    {"id": "Random_Forest", "label": "Random Forest", "implementation": "RandomForestRegressor using the predeclared Stage 7D parameters."},
    {"id": "Gradient_Boosting", "label": "Gradient Boosting", "implementation": "GradientBoostingRegressor using the predeclared Stage 7D parameters."},
]
MODEL_IDS = {item["id"] for item in MODELS}
STRATEGIES = {"Relationship", "Performance", "Combined"}

router = APIRouter(prefix="/api/research", tags=["research"])
_cache_lock = threading.Lock()


@lru_cache(maxsize=16)
def _read_csv_cached(path_text: str, modified_ns: int, size: int) -> pd.DataFrame:
    del modified_ns, size
    return pd.read_csv(path_text)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Research artifact unavailable: {path.name}")
    stat = path.stat()
    with _cache_lock:
        return _read_csv_cached(str(path), stat.st_mtime_ns, stat.st_size).copy()


def _scenario_name(scenario: str | None) -> str | None:
    if scenario is None:
        return None
    if scenario not in SCENARIOS and scenario not in SCENARIO_BY_NAME:
        raise HTTPException(status_code=422, detail="scenario must be one of C0, C1, C2, C3, or C4")
    return SCENARIOS[scenario]["name"] if scenario in SCENARIOS else scenario


def _filter(frame: pd.DataFrame, scenario: str | None, model: str | None, strategy: str | None) -> pd.DataFrame:
    scenario_name = _scenario_name(scenario)
    if scenario_name is not None and "Scenario" in frame:
        frame = frame.loc[frame["Scenario"].astype(str) == scenario_name]
    if model is not None:
        if model not in MODEL_IDS:
            raise HTTPException(status_code=422, detail=f"model must be one of {sorted(MODEL_IDS)}")
        if "Model" in frame:
            frame = frame.loc[frame["Model"].astype(str) == model]
    if strategy is not None:
        if strategy not in STRATEGIES:
            raise HTTPException(status_code=422, detail=f"strategy must be one of {sorted(STRATEGIES)}")
        if "Strategy" in frame:
            frame = frame.loc[frame["Strategy"].astype(str) == strategy]
    return frame


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            pass
    if pd.isna(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _page(frame: pd.DataFrame, limit: int, offset: int) -> dict:
    return {
        "total": len(frame),
        "limit": limit,
        "offset": offset,
        "returned": min(limit, max(0, len(frame) - offset)),
        "items": _clean(frame.iloc[offset:offset + limit].to_dict(orient="records")),
    }


@router.get("/models")
def models():
    metrics = _read_csv(STAGE7D_DIR / "stage7D_prediction_metrics.csv")
    available = set(metrics["Model"].astype(str))
    return {
        "models": [{**model, "hasEvaluationResults": model["id"] in available} for model in MODELS],
        "features": ["Daily_Return", "Momentum_5", "Volatility_10", "Price_to_MA10", "Volume_Change"],
        "target": "Future_Return_5",
        "primaryRelationshipFeature": "Momentum_5",
        "evaluationSource": "stage7D_prediction_metrics.csv",
    }


@router.get("/scenarios")
def scenarios():
    metadata_path = DATASET_DIR / "metadata.json"
    if not metadata_path.is_file():
        raise HTTPException(status_code=404, detail="Stage 7A v3 scenario metadata unavailable")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    run_counts = {}
    seeds = {}
    for run in metadata.get("runs", []):
        code = SCENARIO_BY_NAME.get(str(run.get("scenario")))
        if code is not None:
            run_counts[code] = run_counts.get(code, 0) + 1
            seeds.setdefault(code, []).append(int(run["seed"]))
    return {
        "stage": metadata.get("stage"),
        "rowCountPerDataset": metadata.get("reference_rows"),
        "features": metadata.get("features", []),
        "target": metadata.get("target"),
        "primaryFeature": metadata.get("primary_feature"),
        "scenarios": [
            {**SCENARIOS[code], "datasetCount": run_counts.get(code, 0), "seeds": sorted(seeds.get(code, []))}
            for code in SCENARIOS
        ],
    }


@router.get("/datasets")
def datasets(
    scenario: str | None = None,
    seed: int | None = Query(default=None, ge=0),
):
    metadata_path = DATASET_DIR / "metadata.json"
    if not metadata_path.is_file():
        raise HTTPException(status_code=404, detail="Stage 7A v3 dataset metadata unavailable")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    scenario_name = _scenario_name(scenario)
    runs = []
    for run in metadata.get("runs", []):
        name = str(run.get("scenario"))
        if scenario_name is not None and name != scenario_name:
            continue
        if seed is not None and int(run.get("seed", -1)) != seed:
            continue
        code = SCENARIO_BY_NAME.get(name)
        path = DATASET_DIR / str(run.get("filename", ""))
        if code is None or path.parent != DATASET_DIR or not path.is_file():
            continue
        runs.append({
            "id": path.stem,
            "file": path.name,
            "scenario": code,
            "scenarioName": name,
            "seed": int(run["seed"]),
            "rows": int(run.get("rows", metadata.get("reference_rows", 0))),
            "changePoint": None if code == "C0" else int(run.get("change_point", 0)),
        })
    return {"total": len(runs), "datasets": sorted(runs, key=lambda item: (item["scenario"], item["seed"]))}


@router.get("/model-comparison")
def model_comparison(
    scenario: str | None = None,
    model: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    frame = _read_csv(STAGE7D_DIR / "stage7D_prediction_metrics.csv")
    return _page(_filter(frame, scenario, model, None), limit, offset)


@router.get("/evaluations")
def evaluations(
    scenario: str | None = None,
    model: str | None = None,
    strategy: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    frame = _read_csv(STRICT_DIR / "stage7D_v2_strict_dataset_results.csv")
    return _page(_filter(frame, scenario, model, strategy), limit, offset)


@router.get("/scenario-results")
def scenario_results(
    scenario: str | None = None,
    model: str | None = None,
    strategy: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    frame = _read_csv(STRICT_DIR / "stage7D_v2_strict_scenario_summary.csv")
    return _page(_filter(frame, scenario, model, strategy), limit, offset)


@router.get("/episodes")
def episodes(
    scenario: str | None = None,
    model: str | None = None,
    strategy: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    frame = _read_csv(STRICT_DIR / "stage7D_v2_strict_episode_details.csv")
    return _page(_filter(frame, scenario, model, strategy), limit, offset)


@router.get("/false-alarms")
def false_alarms(
    scenario: str | None = None,
    model: str | None = None,
    strategy: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    scenario_name = _scenario_name(scenario)
    if scenario_name is not None and scenario_name not in {SCENARIOS["C0"]["name"], SCENARIOS["C4"]["name"]}:
        raise HTTPException(status_code=422, detail="false-alarm analysis supports C0 and C4")
    frame = _read_csv(STRICT_DIR / "stage7D_v2_strict_dataset_results.csv")
    frame = frame.loc[frame["Scenario"].isin([SCENARIOS["C0"]["name"], SCENARIOS["C4"]["name"]])]
    if scenario_name is not None:
        frame = frame.loc[frame["Scenario"] == scenario_name]
    return _page(_filter(frame, None, model, strategy), limit, offset)


@router.get("/monitoring")
def monitoring(
    scenario: str,
    seed: int = Query(ge=0),
    model: str = Query(...),
    strategy: str = "Combined",
    limit: int = Query(default=500, ge=1, le=3000),
    offset: int = Query(default=0, ge=0),
):
    scenario_name = _scenario_name(scenario)
    if model not in MODEL_IDS:
        raise HTTPException(status_code=422, detail=f"model must be one of {sorted(MODEL_IDS)}")
    if strategy not in {"Relationship", "Performance", "Combined"}:
        raise HTTPException(status_code=422, detail="strategy must be Relationship, Performance, or Combined")
    timeline = _read_csv(STAGE7D_DIR / "stage7D_detection_timeline.csv")
    frame = timeline.loc[
        (timeline["Scenario"].astype(str) == scenario_name)
        & (timeline["Seed"].astype(int) == seed)
        & (timeline["Model"].astype(str) == model)
    ].copy()
    if frame.empty:
        raise HTTPException(status_code=404, detail="No Stage 7D monitoring timeline matches this selection")
    alert_column = {"Relationship": "Relationship_Alert", "Performance": "Performance_Alert", "Combined": "Combined_Alert"}[strategy]
    frame["Selected_Strategy"] = strategy
    frame["Selected_Alert"] = frame[alert_column].astype(bool)
    result = _page(frame, limit, offset)
    calibrated = _read_csv(STAGE7D_DIR / "stage7D_dataset_results.csv")
    selected = calibrated.loc[
        (calibrated["Scenario"].astype(str) == scenario_name)
        & (calibrated["Seed"].astype(int) == seed)
        & (calibrated["Model"].astype(str) == model)
    ]
    calibration = selected.iloc[0] if not selected.empty else None
    result["monitoring"] = {
        "scenario": scenario_name,
        "seed": seed,
        "model": model,
        "strategy": strategy,
        "changePoint": None if scenario_name == SCENARIOS["C0"]["name"] else int(frame["Ground_Truth_Change_Point"].iloc[0]),
        "baselineRelationshipSlope": None if calibration is None else _clean(calibration.get("Baseline_Relationship_Slope")),
        "relationshipThreshold": None if calibration is None else _clean(calibration.get("Relationship_Threshold")),
        "performanceThreshold": None if calibration is None else _clean(calibration.get("Performance_Threshold")),
    }
    return result
