"""Validated single-dataset Stage 7D experiment API and persistent history."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
import threading
import uuid
from typing import Literal
from contextlib import closing

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.research_api import DATASET_DIR, SCENARIOS, _clean


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "results" / "experiment_history.sqlite3"
router = APIRouter(prefix="/api/experiments", tags=["experiments"])
_execution_lock = threading.Lock()
_logger = logging.getLogger("signova.experiments")
MODEL_IDS = Literal["Ridge", "Random_Forest", "Gradient_Boosting"]
SCENARIO_IDS = Literal["C0", "C1", "C2", "C3", "C4"]
STRATEGY_IDS = Literal["Relationship", "Performance", "Combined"]
STRATEGY_COLUMNS = {
    "Relationship": ("Relationship_Only", "Relationship_Alert"),
    "Performance": ("Performance_Only", "Performance_Alert"),
    "Combined": ("Combined", "Combined_Alert"),
}


class ExperimentRequest(BaseModel):
    model: MODEL_IDS
    scenario: SCENARIO_IDS
    seed: int = Field(ge=42, le=46)
    strategy: STRATEGY_IDS
    idempotencyKey: str | None = Field(default=None, min_length=1, max_length=100, pattern=r"^[A-Za-z0-9._:-]+$")


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            experiment_id TEXT PRIMARY KEY,
            idempotency_key TEXT UNIQUE,
            configuration_json TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('running', 'completed', 'failed')),
            created_at TEXT NOT NULL,
            completed_at TEXT,
            result_json TEXT,
            error_message TEXT
        )
    """)
    connection.commit()
    return connection


def _scenario_name(code: str) -> str:
    return SCENARIOS[code]["name"]


def _configuration(request: ExperimentRequest) -> dict:
    scenario_name = _scenario_name(request.scenario)
    dataset_name = f"{scenario_name}_seed_{request.seed}.csv"
    dataset_path = DATASET_DIR / dataset_name
    # Names are selected from the scenario/seed allowlist; user input never forms a path.
    if not dataset_path.is_file() or dataset_path.parent != DATASET_DIR:
        raise HTTPException(status_code=404, detail="No controlled dataset exists for this scenario and seed")
    return {
        "model": request.model,
        "scenario": request.scenario,
        "scenarioName": scenario_name,
        "seed": request.seed,
        "strategy": request.strategy,
        "dataset": dataset_name,
        "features": ["Daily_Return", "Momentum_5", "Volatility_10", "Price_to_MA10", "Volume_Change"],
        "target": "Future_Return_5",
        "primaryRelationshipFeature": "Momentum_5",
        "runner": "Stage 7D multi-model controlled early-warning experiment",
    }


def _public_record(row: sqlite3.Row, include_result: bool = True) -> dict:
    record = {
        "experimentId": row["experiment_id"],
        "configuration": json.loads(row["configuration_json"]),
        "status": row["status"],
        "createdAt": row["created_at"],
        "completedAt": row["completed_at"],
        "error": row["error_message"],
    }
    if include_result and row["result_json"]:
        record["result"] = json.loads(row["result_json"])
    return record


def _get_by_id(experiment_id: str) -> dict | None:
    with closing(_connect()) as connection:
        row = connection.execute("SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,)).fetchone()
        return None if row is None else _public_record(row)


@router.post("")
def create_experiment(request: ExperimentRequest):
    configuration = _configuration(request)
    configuration_json = json.dumps(configuration, sort_keys=True)
    key = request.idempotencyKey
    if not _execution_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Another experiment is running; retry after it completes")

    experiment_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc).isoformat()
    try:
        with closing(_connect()) as connection:
            if key:
                existing = connection.execute("SELECT * FROM experiments WHERE idempotency_key = ?", (key,)).fetchone()
                if existing is not None:
                    if existing["configuration_json"] != configuration_json:
                        raise HTTPException(status_code=409, detail="idempotencyKey was already used for a different configuration")
                    return _public_record(existing)
            connection.execute(
                "INSERT INTO experiments(experiment_id, idempotency_key, configuration_json, status, created_at) VALUES (?, ?, ?, 'running', ?)",
                (experiment_id, key, configuration_json, created_at),
            )
            connection.commit()

        dataset_path = DATASET_DIR / configuration["dataset"]
        from src.controlled_experiments.run_stage7D_multimodel import run_dataset_model

        summary, timeline, prediction_metrics = run_dataset_model(dataset_path, request.model)
        runner_strategy, alert_column = STRATEGY_COLUMNS[request.strategy]
        selected_summary = summary.loc[summary["Strategy"] == runner_strategy]
        if selected_summary.empty:
            raise RuntimeError("The Stage 7D runner did not return the selected monitoring strategy")
        selected_alerts = timeline.copy()
        selected_alerts["Selected_Strategy"] = request.strategy
        selected_alerts["Selected_Alert"] = selected_alerts[alert_column].astype(bool)
        output = _clean({
            "summary": selected_summary.iloc[0].to_dict(),
            "predictionMetrics": prediction_metrics,
            "monitoring": selected_alerts.to_dict(orient="records"),
        })
        completed_at = datetime.now(timezone.utc).isoformat()
        with closing(_connect()) as connection:
            connection.execute(
                "UPDATE experiments SET status='completed', completed_at=?, result_json=?, error_message=NULL WHERE experiment_id=?",
                (completed_at, json.dumps(output, allow_nan=False), experiment_id),
            )
            connection.commit()
        return _get_by_id(experiment_id)
    except HTTPException:
        raise
    except Exception as exc:
        _logger.exception("Experiment execution failed id=%s", experiment_id)
        with closing(_connect()) as connection:
            connection.execute(
                "UPDATE experiments SET status='failed', completed_at=?, error_message=? WHERE experiment_id=?",
                (datetime.now(timezone.utc).isoformat(), "Experiment execution failed. Check server logs for details.", experiment_id),
            )
            connection.commit()
        raise HTTPException(status_code=500, detail="Experiment execution failed; its failure was saved to history") from exc
    finally:
        _execution_lock.release()


@router.get("")
def list_experiments(
    model: str | None = None,
    scenario: str | None = None,
    status: Literal["running", "completed", "failed"] | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    clauses = []
    values: list[object] = []
    if model is not None:
        if model not in {"Ridge", "Random_Forest", "Gradient_Boosting"}:
            raise HTTPException(status_code=422, detail="Unknown model")
        clauses.append("json_extract(configuration_json, '$.model') = ?")
        values.append(model)
    if scenario is not None:
        if scenario not in SCENARIOS:
            raise HTTPException(status_code=422, detail="scenario must be one of C0, C1, C2, C3, or C4")
        clauses.append("json_extract(configuration_json, '$.scenario') = ?")
        values.append(scenario)
    if status is not None:
        clauses.append("status = ?")
        values.append(status)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with closing(_connect()) as connection:
        total = connection.execute(f"SELECT COUNT(*) FROM experiments{where}", values).fetchone()[0]
        rows = connection.execute(
            f"SELECT * FROM experiments{where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            [*values, limit, offset],
        ).fetchall()
    return {"total": total, "limit": limit, "offset": offset, "items": [_public_record(row, include_result=False) for row in rows]}


@router.get("/{experiment_id}")
def get_experiment(experiment_id: str):
    if not experiment_id or len(experiment_id) > 64:
        raise HTTPException(status_code=422, detail="Invalid experiment ID")
    record = _get_by_id(experiment_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return record
