from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["Daily_Return", "Momentum_5", "Volatility_10", "Price_to_MA10", "Volume_Change"]
TARGET = "Future_Return_5"
DATE = "Date"
PURGE_GAP = 5
INITIAL_TRAIN_SIZE = 1000
REFIT_INTERVAL = 63
ROLLING_MAE_WINDOW = 21
PERFORMANCE_MULTIPLIER = 1.5
RELATIONSHIP_WINDOW = 252
RELATIONSHIP_STEP = 21
RELATIONSHIP_THRESHOLD = 0.20
VOLATILITY_LOOKBACK_MIN = 252
VOLATILITY_PERCENTILE = 0.85
ALERT_COOLDOWN_DAYS = 7


def validate_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    required = [DATE, *FEATURES, TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df[DATE] = pd.to_datetime(df[DATE], errors="coerce")
    if df[DATE].isna().any():
        raise ValueError("Date contains invalid values.")
    df = df.sort_values(DATE).reset_index(drop=True)
    if df[DATE].duplicated().any():
        raise ValueError("Duplicate dates detected.")
    numeric = df[FEATURES + [TARGET]].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("Missing or non-numeric values found in model columns.")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Infinite values found in model columns.")
    df[FEATURES + [TARGET]] = numeric
    if len(df) <= INITIAL_TRAIN_SIZE + PURGE_GAP + ROLLING_MAE_WINDOW:
        raise ValueError("Not enough rows for the configured training and monitoring windows.")
    return df


def model_factories():
    return {
        "Mean_Benchmark": lambda: DummyRegressor(strategy="mean"),
        "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        # 50 trees and a 63-observation refit cadence keep the prototype practical;
        # the research comparison used 300 trees and separate experiment schedules.
        "Random_Forest": lambda: RandomForestRegressor(
            n_estimators=50, max_depth=8, min_samples_leaf=5,
            random_state=42, n_jobs=1
        ),
    }


def make_predictions(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    factories = model_factories()
    fitted = {}
    first_test = INITIAL_TRAIN_SIZE + PURGE_GAP
    for i in range(first_test, len(df)):
        if not fitted or (i - first_test) % REFIT_INTERVAL == 0:
            train_end = i - PURGE_GAP
            x_train = df.loc[:train_end - 1, FEATURES]
            y_train = df.loc[:train_end - 1, TARGET]
            fitted = {}
            for name, factory in factories.items():
                estimator = factory()
                estimator.fit(x_train, y_train)
                fitted[name] = estimator
        row = df.iloc[i]
        for name, estimator in fitted.items():
            pred = float(estimator.predict(row[FEATURES].to_frame().T)[0])
            actual = float(row[TARGET])
            records.append({
                "Date": row[DATE], "Model": name,
                "Actual_Return": actual, "Predicted_Return": pred,
                "Absolute_Error": abs(actual - pred),
                "Squared_Error": (actual - pred) ** 2,
                "Prediction_Available_Date": row[DATE],
                "Performance_Error_Available_Date": (
                    df.loc[i + PURGE_GAP, DATE] if i + PURGE_GAP < len(df) else pd.NaT
                ),
            })
    return pd.DataFrame(records)


def monitor_performance(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    summaries = []
    for model, group in predictions.groupby("Model", sort=False):
        g = group.sort_values("Date").copy().reset_index(drop=True)
        g["Rolling_MAE"] = g["Absolute_Error"].rolling(ROLLING_MAE_WINDOW, min_periods=ROLLING_MAE_WINDOW).mean()
        first_complete = g["Rolling_MAE"].first_valid_index()
        baseline = float(g.loc[first_complete, "Rolling_MAE"]) if first_complete is not None else np.nan
        threshold = baseline * PERFORMANCE_MULTIPLIER if np.isfinite(baseline) else np.nan
        g["Performance_Threshold"] = threshold
        g["Performance_Warning"] = np.select(
            [g["Rolling_MAE"].isna(), g["Rolling_MAE"] >= threshold],
            ["INSUFFICIENT HISTORY", "PERFORMANCE DEGRADATION"],
            default="Normal",
        )
        g["Model"] = model
        frames.append(g)
        summaries.append({
            "Model": model,
            "Prediction_Count": len(g),
            "Initial_Rolling_MAE": baseline,
            "Degradation_Threshold": threshold,
            "Warning_Count": int((g["Performance_Warning"] == "PERFORMANCE DEGRADATION").sum()),
            "Insufficient_History_Count": int((g["Performance_Warning"] == "INSUFFICIENT HISTORY").sum()),
            "Latest_Rolling_MAE": float(g["Rolling_MAE"].dropna().iloc[-1]) if g["Rolling_MAE"].notna().any() else None,
        })
    return pd.concat(frames, ignore_index=True), pd.DataFrame(summaries)


def monitor_relationships(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for end in range(RELATIONSHIP_WINDOW, len(df) + 1, RELATIONSHIP_STEP):
        start = end - RELATIONSHIP_WINDOW
        window = df.iloc[start:end]
        end_idx = end - 1
        available_idx = end_idx + PURGE_GAP
        available_date = df.loc[available_idx, DATE] if available_idx < len(df) else pd.NaT
        for feature in FEATURES:
            corr = float(window[feature].corr(window[TARGET]))
            rows.append({
                "Window_Start": window[DATE].iloc[0],
                "Window_End": window[DATE].iloc[-1],
                "Signal_Available_Date": available_date,
                "Feature": feature,
                "Correlation": corr,
            })
    result = pd.DataFrame(rows)
    result["Previous_Correlation"] = result.groupby("Feature")["Correlation"].shift(1)
    result["Correlation_Change"] = result["Correlation"] - result["Previous_Correlation"]
    result["Absolute_Change"] = result["Correlation_Change"].abs()
    result["Warning"] = np.select(
        [result["Previous_Correlation"].isna(), result["Absolute_Change"] >= RELATIONSHIP_THRESHOLD],
        ["INSUFFICIENT HISTORY", "RELATIONSHIP SHIFT"],
        default="Stable",
    )
    return result


def make_volatility_alerts(df: pd.DataFrame) -> pd.DataFrame:
    # Each day's threshold uses only observations strictly before that day.
    vol = df["Volatility_10"]
    threshold = vol.shift(1).expanding(min_periods=VOLATILITY_LOOKBACK_MIN).quantile(VOLATILITY_PERCENTILE)
    high = vol > threshold
    onset = high & ~high.shift(1, fill_value=False)
    candidates = df.loc[onset, [DATE, "Volatility_10"]].copy()
    candidates["Volatility_P85_Threshold"] = threshold.loc[candidates.index].values
    kept = []
    last_alert_date = None
    for row in candidates.itertuples(index=False):
        alert_date, volatility, cutoff = row
        if last_alert_date is None or (alert_date - last_alert_date).days >= ALERT_COOLDOWN_DAYS:
            kept.append({
                "Alert_Date": alert_date,
                "Volatility_10": float(volatility),
                "Volatility_Threshold": float(cutoff),
                "Alert_Type": "HIGH VOLATILITY ONSET",
                "Cooldown_Days": ALERT_COOLDOWN_DAYS,
                "Threshold_Percentile": VOLATILITY_PERCENTILE,
            })
            last_alert_date = alert_date
    return pd.DataFrame(kept, columns=["Alert_Date", "Volatility_10", "Volatility_Threshold", "Alert_Type", "Cooldown_Days", "Threshold_Percentile"])


def main():
    parser = argparse.ArgumentParser(description="Run the integrated SIGNOVA monitoring prototype.")
    parser.add_argument("--data", default="data/expanded_processed/AAPL_features.csv", help="Path to processed feature CSV, relative to project root or absolute.")
    parser.add_argument("--output", default="results/integrated", help="Output directory, relative to project root or absolute.")
    args = parser.parse_args()
    project_root = Path.cwd()
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    df = validate_data(data_path)
    predictions = make_predictions(df)
    performance, performance_summary = monitor_performance(predictions)
    relationships = monitor_relationships(df)
    alerts = make_volatility_alerts(df)

    predictions.to_csv(output_dir / "predictions.csv", index=False)
    performance.to_csv(output_dir / "performance_monitor.csv", index=False)
    performance_summary.to_csv(output_dir / "performance_summary.csv", index=False)
    relationships.to_csv(output_dir / "relationship_monitor.csv", index=False)
    alerts.to_csv(output_dir / "volatility_alerts.csv", index=False)

    metadata = {
        "project": "SIGNOVA", "prototype_version": "0.1.0",
        "ticker": "AAPL", "rows": int(len(df)),
        "date_start": str(df[DATE].min().date()), "date_end": str(df[DATE].max().date()),
        "features": FEATURES, "target": TARGET,
        "settings": {
            "initial_train_size": INITIAL_TRAIN_SIZE, "purge_gap_trading_days": PURGE_GAP,
            "refit_interval_trading_days": REFIT_INTERVAL,
            "rolling_mae_window": ROLLING_MAE_WINDOW,
            "performance_threshold_multiplier": PERFORMANCE_MULTIPLIER,
            "relationship_window": RELATIONSHIP_WINDOW, "relationship_step": RELATIONSHIP_STEP,
            "relationship_change_threshold": RELATIONSHIP_THRESHOLD,
            "volatility_percentile": VOLATILITY_PERCENTILE,
            "volatility_minimum_history": VOLATILITY_LOOKBACK_MIN,
            "alert_cooldown_calendar_days": ALERT_COOLDOWN_DAYS,
        },
        "notes": [
            "Historical research prototype; not a live market-data service or investment recommendation.",
            "Random Forest uses 50 trees and a 63-observation refit cadence for practical prototype runtime; original model comparison used 300 trees.",
            "Five-observation target maturity is represented in availability-date columns.",
            "The last five rows cannot have an observed five-day forward target in a live feed; this CSV contains only labeled historical rows.",
        ],
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nSIGNOVA INTEGRATED MONITORING RUN COMPLETE")
    print(f"Input rows: {len(df)} | Dates: {df[DATE].min().date()} to {df[DATE].max().date()}")
    print(f"Predictions: {len(predictions)} | Relationship records: {len(relationships)} | Volatility alerts: {len(alerts)}")
    print("\nPerformance summary:")
    print(performance_summary.to_string(index=False))
    print(f"\nOutputs saved to: {output_dir.resolve()}")

if __name__ == "__main__":
    main()
