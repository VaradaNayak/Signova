from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


# ============================================================
# SIGNOVA — STAGE 7D
# MULTI-MODEL CONTROLLED EARLY-WARNING EXPERIMENT
#
# This is a NEW experiment. It does not modify Stage 7B or 7C.
# Performance and relationship calibration use only mature,
# post-training observations (strict out-of-sample calibration).
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "results" / "controlled_experiments" / "stage7A_v3"
OUTPUT_DIR = ROOT / "results" / "controlled_experiments" / "stage7D_carm_hac"

FEATURES = [
    "Daily_Return",
    "Momentum_5",
    "Volatility_10",
    "Price_to_MA10",
    "Volume_Change",
]
PRIMARY_FEATURE = "Momentum_5"
TARGET = "Future_Return_5"

MATURITY_GAP = 5
RELATIONSHIP_WINDOW = 252
PERFORMANCE_WINDOW = 21

TRAIN_FRACTION = 0.50
CALIBRATION_FRACTION = 0.75
CALIBRATION_QUANTILE = 0.99
PERSISTENCE = 3

# Fixed, pre-declared model settings. No tuning on evaluation data.
RANDOM_FOREST_PARAMS = {
    "n_estimators": 300,
    "max_features": 1.0,
    "min_samples_leaf": 5,
    "random_state": 42,
    "n_jobs": -1,
}
GRADIENT_BOOSTING_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.03,
    "max_depth": 2,
    "min_samples_leaf": 5,
    "loss": "huber",
    "random_state": 42,
}

MODEL_NAMES = ["Ridge", "Random_Forest", "Gradient_Boosting"]

REQUIRED_COLUMNS = FEATURES + [
    TARGET,
    "Scenario",
    "Seed",
    "Observation",
    "Ground_Truth_Change",
    "Ground_Truth_Coefficient",
    "Ground_Truth_Change_Point",
]


def load_dataset(path):
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")

    df = df.sort_values("Observation").reset_index(drop=True)

    numeric = df[FEATURES + [TARGET]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError(f"{path.name}: missing or infinite numeric values")

    if not np.array_equal(df["Observation"].to_numpy(), np.arange(len(df))):
        raise ValueError(f"{path.name}: observation sequence is invalid")
    if df["Scenario"].nunique() != 1 or df["Seed"].nunique() != 1:
        raise ValueError(f"{path.name}: expected exactly one scenario and seed")

    return df


# ------------------------------------------------------------
# RIDGE: same standardized NumPy implementation as Stage 7B
# ------------------------------------------------------------

def fit_ridge(X, y):
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-12] = 1.0
    Z = (X - mean) / scale

    y_mean = y.mean()
    centered_y = y - y_mean

    alpha = 1.0
    beta = np.linalg.solve(
        Z.T @ Z + alpha * np.eye(Z.shape[1]),
        Z.T @ centered_y,
    )
    return {"mean": mean, "scale": scale, "y_mean": y_mean, "beta": beta}


def predict_ridge(model, X):
    Z = (X - model["mean"]) / model["scale"]
    return model["y_mean"] + Z @ model["beta"]


def build_models():
    return {
        "Ridge": None,  # fitted by fit_ridge
        "Random_Forest": RandomForestRegressor(**RANDOM_FOREST_PARAMS),
        "Gradient_Boosting": GradientBoostingRegressor(**GRADIENT_BOOSTING_PARAMS),
    }



def relationship_slope_hac(x, y, max_lag=5):
    """
    OLS slope and Newey-West HAC standard error.

    Uses only observed predictor and target values.
    No injected diagnostic or ground-truth columns.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    n = len(x)

    if n <= max_lag + 2:
        return np.nan, np.nan

    X = np.column_stack([np.ones(n), x])

    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ y

    residuals = y - X @ beta

    # Per-observation regression scores
    scores = X * residuals[:, None]

    meat = scores.T @ scores

    # Newey-West Bartlett kernel
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1)

        gamma = scores[lag:].T @ scores[:-lag]

        meat += weight * (gamma + gamma.T)

    covariance = xtx_inv @ meat @ xtx_inv

    # Small-sample correction
    covariance *= n / (n - X.shape[1])

    slope = float(beta[1])
    slope_se = float(np.sqrt(max(covariance[1, 1], 0.0)))

    return slope, slope_se


def relationship_uncertainty_score(
    x, y, baseline_slope, baseline_se
):
    slope, rolling_se = relationship_slope_hac(x, y)

    if not np.isfinite(slope) or not np.isfinite(rolling_se):
        return np.nan

    denominator = np.sqrt(
        rolling_se ** 2 + baseline_se ** 2
    )

    if denominator < 1e-12:
        return np.nan

    return abs(slope - baseline_slope) / denominator



def persistent_alert(values):
    raw = np.asarray(values, dtype=bool)
    result = np.zeros(len(raw), dtype=bool)
    count = 0
    for i, value in enumerate(raw):
        count = count + 1 if value else 0
        if count >= PERSISTENCE:
            result[i] = True
    return result


def rolling_values(values, window):
    """Return rolling means ending at each index; NaN until full window."""
    result = np.full(len(values), np.nan, dtype=float)
    if len(values) < window:
        return result
    cumulative = np.concatenate(([0.0], np.cumsum(values, dtype=float)))
    result[window - 1:] = (
        cumulative[window:] - cumulative[:-window]
    ) / window
    return result


def fit_and_predict(model_name, X, y, train_indices):
    if model_name == "Ridge":
        model = fit_ridge(X[train_indices], y[train_indices])
        predictions = predict_ridge(model, X)
    else:
        model = build_models()[model_name]
        model.fit(X[train_indices], y[train_indices])
        predictions = model.predict(X)
    return np.asarray(predictions, dtype=float)


def run_dataset_model(path, model_name):
    df = load_dataset(path)
    n = len(df)

    scenario = str(df["Scenario"].iloc[0])
    seed = int(df["Seed"].iloc[0])
    change_point = int(df["Ground_Truth_Change_Point"].iloc[0])

    # C0 has no injected change; the full dataset is stable.
    stable_limit = change_point if change_point >= 0 else n
    train_end = int(stable_limit * TRAIN_FRACTION)
    calibration_end = int(stable_limit * CALIBRATION_FRACTION)

    if train_end <= RELATIONSHIP_WINDOW + MATURITY_GAP:
        raise ValueError(f"{path.name}: insufficient training observations")

    X = df[FEATURES].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float)
    primary = df[PRIMARY_FEATURE].to_numpy(dtype=float)

    # Training labels must have matured before the training cutoff.
    train_indices = np.arange(0, train_end - MATURITY_GAP)
    if len(train_indices) < 100:
        raise ValueError(f"{path.name}: insufficient mature training targets")

    predictions = fit_and_predict(model_name, X, y, train_indices)
    absolute_errors = np.abs(y - predictions)

    baseline_slope, baseline_se = relationship_slope_hac(
        primary[train_indices], y[train_indices]
    )
    if (
        not np.isfinite(baseline_slope)
        or not np.isfinite(baseline_se)
    ):
        raise ValueError(f"{path.name}: invalid baseline relationship estimate")

    # --------------------------------------------------------
    # STRICT OUT-OF-SAMPLE CALIBRATION
    #
    # At time t, only target labels through t - MATURITY_GAP
    # are mature. Every row in both calibration windows must
    # also be at or after train_end. Thus no training-period
    # observations enter either calibration window.
    # --------------------------------------------------------

    relationship_calibration = []
    performance_calibration = []

    first_calibration_t = max(
        train_end + MATURITY_GAP + RELATIONSHIP_WINDOW - 1,
        train_end + MATURITY_GAP + PERFORMANCE_WINDOW - 1,
    )

    for t in range(first_calibration_t, calibration_end):
        mature_end = t - MATURITY_GAP

        rel_start = mature_end - RELATIONSHIP_WINDOW + 1
        if rel_start >= train_end:
            rel_x = primary[rel_start:mature_end + 1]
            rel_y = y[rel_start:mature_end + 1]
            if len(rel_x) == RELATIONSHIP_WINDOW:
                score = relationship_uncertainty_score(
                    rel_x, rel_y, baseline_slope, baseline_se
                )
                if np.isfinite(score):
                    relationship_calibration.append(float(score))

        perf_start = mature_end - PERFORMANCE_WINDOW + 1
        if perf_start >= train_end:
            errors = absolute_errors[perf_start:mature_end + 1]
            if len(errors) == PERFORMANCE_WINDOW:
                performance_calibration.append(float(errors.mean()))

    if len(relationship_calibration) < 20:
        raise ValueError(
            f"{path.name}/{model_name}: only "
            f"{len(relationship_calibration)} strict relationship calibration windows"
        )
    if len(performance_calibration) < 20:
        raise ValueError(
            f"{path.name}/{model_name}: only "
            f"{len(performance_calibration)} strict performance calibration windows"
        )

    relationship_threshold = float(
        np.quantile(relationship_calibration, CALIBRATION_QUANTILE)
    )
    performance_threshold = float(
        np.quantile(performance_calibration, CALIBRATION_QUANTILE)
    )

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    timeline_rows = []
    for t in range(calibration_end, n):
        mature_end = t - MATURITY_GAP

        relationship_deviation = np.nan
        rolling_mae = np.nan

        rel_start = mature_end - RELATIONSHIP_WINDOW + 1
        if rel_start >= 0:
            rel_x = primary[rel_start:mature_end + 1]
            rel_y = y[rel_start:mature_end + 1]
            if len(rel_x) == RELATIONSHIP_WINDOW:
                relationship_deviation = relationship_uncertainty_score(
                    rel_x, rel_y, baseline_slope, baseline_se
                )

        perf_start = mature_end - PERFORMANCE_WINDOW + 1
        if perf_start >= 0:
            errors = absolute_errors[perf_start:mature_end + 1]
            if len(errors) == PERFORMANCE_WINDOW:
                rolling_mae = float(errors.mean())

        relationship_raw = (
            np.isfinite(relationship_deviation)
            and relationship_deviation > relationship_threshold
        )
        performance_raw = (
            np.isfinite(rolling_mae)
            and rolling_mae > performance_threshold
        )

        timeline_rows.append({
            "Observation": t,
            "Mature_Target_Through": mature_end,
            "Model": model_name,
            "Relationship_Uncertainty_Score": relationship_deviation,
            "Rolling_MAE": rolling_mae,
            "Relationship_Raw": bool(relationship_raw),
            "Performance_Raw": bool(performance_raw),
        })

    timeline = pd.DataFrame(timeline_rows)
    timeline["Relationship_Alert"] = persistent_alert(
        timeline["Relationship_Raw"].to_numpy()
    )
    timeline["Performance_Alert"] = persistent_alert(
        timeline["Performance_Raw"].to_numpy()
    )
    timeline["Combined_Alert"] = (
        timeline["Relationship_Alert"] | timeline["Performance_Alert"]
    )

    # Attach ground truth only after detector decisions are complete.
    timeline["Scenario"] = scenario
    timeline["Seed"] = seed
    timeline["Ground_Truth_Change_Point"] = change_point
    obs = timeline["Observation"].to_numpy(dtype=int)
    timeline["Ground_Truth_Coefficient"] = (
        df["Ground_Truth_Coefficient"].to_numpy()[obs]
    )
    timeline["Ground_Truth_Change"] = (
        df["Ground_Truth_Change"].to_numpy()[obs]
    )

    strategies = {
        "Relationship_Only": "Relationship_Alert",
        "Performance_Only": "Performance_Alert",
        "Combined": "Combined_Alert",
    }

    summary_rows = []
    for strategy, column in strategies.items():
        alerts = timeline.loc[timeline[column].astype(bool)]
        if change_point >= 0:
            evaluation = timeline.loc[
                timeline["Observation"] >= change_point
            ]
            pre_change = timeline.loc[
                timeline["Observation"] < change_point
            ]
            evaluation_alerts = evaluation.loc[
                evaluation[column].astype(bool)
            ]
            first_detection = (
                int(evaluation_alerts["Observation"].iloc[0])
                if not evaluation_alerts.empty else None
            )
            detected = first_detection is not None
            delay = (
                first_detection - change_point if detected else np.nan
            )
            false_alert_count = int(pre_change[column].astype(bool).sum())
            post_change_alert_rate = (
                float(evaluation[column].astype(bool).mean())
                if not evaluation.empty else np.nan
            )
        else:
            first_detection = None
            detected = False
            delay = np.nan
            false_alert_count = int(timeline[column].astype(bool).sum())
            post_change_alert_rate = np.nan

        summary_rows.append({
            "Dataset": path.name,
            "Scenario": scenario,
            "Seed": seed,
            "Model": model_name,
            "Strategy": strategy,
            "Change_Point": change_point,
            "Detected": bool(detected),
            "Detection_Observation": first_detection,
            "Detection_Delay_Observations": delay,
            "Total_Alerts": int(len(alerts)),
            "False_Alerts_Before_Change": false_alert_count,
            "Post_Change_Alert_Rate": post_change_alert_rate,
            "Relationship_Threshold": relationship_threshold,
            "Performance_Threshold": performance_threshold,
            "Baseline_Relationship_Slope": baseline_slope,
            "Baseline_Relationship_HAC_SE": baseline_se,
            "HAC_Max_Lag": 5,
            "Relationship_Calibration_Windows": len(relationship_calibration),
            "Performance_Calibration_Windows": len(performance_calibration),
            "First_Strict_Calibration_Observation": first_calibration_t,
            "Training_End_Exclusive": train_end,
            "Calibration_End_Exclusive": calibration_end,
        })

    # Predictive metrics on the chronological post-training evaluation region.
    # For C0, use the same final evaluation segment after calibration.
    eval_start = calibration_end
    eval_end = n
    eval_idx = np.arange(eval_start, eval_end)
    y_eval = y[eval_idx]
    pred_eval = predictions[eval_idx]
    mae = float(np.mean(np.abs(y_eval - pred_eval)))
    rmse = float(np.sqrt(np.mean((y_eval - pred_eval) ** 2)))
    denominator = float(np.sum((y_eval - y_eval.mean()) ** 2))
    r2 = (
        float(1.0 - np.sum((y_eval - pred_eval) ** 2) / denominator)
        if denominator > 1e-12 else np.nan
    )

    prediction_row = {
        "Dataset": path.name,
        "Scenario": scenario,
        "Seed": seed,
        "Model": model_name,
        "Evaluation_Start": eval_start,
        "Evaluation_End_Exclusive": eval_end,
        "Evaluation_MAE": mae,
        "Evaluation_RMSE": rmse,
        "Evaluation_R2": r2,
        "Training_Observations": len(train_indices),
    }

    return pd.DataFrame(summary_rows), timeline, prediction_row


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: {OUTPUT_DIR}"
        )

    files = sorted(INPUT_DIR.glob("C[0-4]_*.csv"))
    if len(files) != 25:
        raise RuntimeError(f"Expected 25 Stage 7A datasets, found {len(files)}")

    print("=" * 72)
    print("SIGNOVA — CARM HAC-AWARE CONTROLLED EXPERIMENT")
    print("=" * 72)
    print("Models:", ", ".join(MODEL_NAMES))
    print("Datasets:", len(files))
    print("Calibration: strict post-training, mature out-of-sample windows")
    print("Existing Stage 7B/7C outputs will not be modified.")
    print()

    all_summaries = []
    all_timelines = []
    all_prediction_metrics = []

    total = len(files) * len(MODEL_NAMES)
    counter = 0
    for path in files:
        for model_name in MODEL_NAMES:
            counter += 1
            print(f"[{counter}/{total}] {path.name} | {model_name}")
            summary, timeline, prediction_metrics = run_dataset_model(
                path, model_name
            )
            all_summaries.append(summary)
            all_timelines.append(timeline)
            all_prediction_metrics.append(prediction_metrics)

    results = pd.concat(all_summaries, ignore_index=True)
    timelines = pd.concat(all_timelines, ignore_index=True)
    prediction_metrics = pd.DataFrame(all_prediction_metrics)

    # Create output directory only after every run succeeds.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    results.to_csv(OUTPUT_DIR / "carm_hac_dataset_results.csv", index=False)
    timelines.to_csv(OUTPUT_DIR / "carm_hac_detection_timeline.csv", index=False)
    prediction_metrics.to_csv(
        OUTPUT_DIR / "carm_hac_prediction_metrics.csv", index=False
    )

    scenario_summary = (
        results.groupby(
            ["Scenario", "Model", "Strategy"], as_index=False
        )
        .agg(
            Dataset_Count=("Dataset", "count"),
            Detection_Rate=("Detected", "mean"),
            Mean_Detection_Delay=("Detection_Delay_Observations", "mean"),
            Mean_Total_Alerts=("Total_Alerts", "mean"),
            Mean_False_Alerts=("False_Alerts_Before_Change", "mean"),
            Mean_Post_Change_Alert_Rate=("Post_Change_Alert_Rate", "mean"),
            Mean_Relationship_Calibration_Windows=(
                "Relationship_Calibration_Windows", "mean"
            ),
            Mean_Performance_Calibration_Windows=(
                "Performance_Calibration_Windows", "mean"
            ),
        )
    )
    scenario_summary.to_csv(
        OUTPUT_DIR / "carm_hac_scenario_summary.csv", index=False
    )

    config = [
        "SIGNOVA CARM — HAC-Aware Multi-Model Controlled Early-Warning Experiment",
        "",
        "Input: Stage 7A V3 controlled scenario datasets",
        "Datasets: 25 (5 scenarios x 5 seeds)",
        "Models: Ridge, Random Forest, Gradient Boosting",
        "Model settings are fixed before evaluation; no evaluation-set tuning.",
        "",
        f"Features: {', '.join(FEATURES)}",
        f"Primary relationship predictor: {PRIMARY_FEATURE}",
        f"Target: {TARGET}",
        f"Target maturity delay: {MATURITY_GAP}",
        f"Relationship window: {RELATIONSHIP_WINDOW}",
        f"Performance window: {PERFORMANCE_WINDOW}",
        f"Training fraction of stable period: {TRAIN_FRACTION}",
        f"Calibration endpoint fraction: {CALIBRATION_FRACTION}",
        f"Calibration quantile: {CALIBRATION_QUANTILE}",
        f"Persistence: {PERSISTENCE} consecutive observations",
        "",
        "Ridge: standardized NumPy Ridge, alpha=1.0 (same model form as Stage 7B).",
        f"Random Forest parameters: {RANDOM_FOREST_PARAMS}",
        f"Gradient Boosting parameters: {GRADIENT_BOOSTING_PARAMS}",
        "",
        "Strict calibration rule:",
        "Every target in each calibration window must be mature by time t.",
        "Every row in each calibration window must be at or after train_end.",
        "Thus performance calibration uses only frozen-model out-of-sample errors.",
        "Relationship calibration also uses only post-training stable observations.",
        "",
        "CARM relationship detector: HAC-standardized rolling slope difference from training baseline.",
        "Performance detector: frozen model and rolling MAE.",
        "Combined detector: logical OR of relationship and performance alerts.",
        "Relationship score: absolute slope difference divided by combined baseline and rolling HAC standard errors.",
        "HAC max lag: 5; empirical threshold calibrated at the configured stable-period quantile.",
        "Ground-truth fields are attached only after detector decisions.",
        "Injected_Signal and Injected_Noise are not detector inputs.",
        "C4 post-change alerts are nuisance alerts, not successful detections.",
        "",
        "Important comparability note:",
        "Stage 7D uses stricter calibration than original Stage 7B.",
        "Stage 7D results must not be presented as a direct apples-to-apples",
        "replication of Stage 7B without disclosing this protocol difference.",
        "This is a controlled single-primary-predictor benchmark, not live-market proof.",
    ]
    (OUTPUT_DIR / "carm_hac_configuration.txt").write_text(
        "\n".join(config), encoding="utf-8"
    )

    print("\n" + "=" * 72)
    print("CARM HAC-AWARE EXPERIMENT COMPLETE")
    print("=" * 72)
    print("\nScenario summary:")
    print(scenario_summary.to_string(index=False))
    print("\nPrediction metrics:")
    print(prediction_metrics.groupby("Model")[
        ["Evaluation_MAE", "Evaluation_RMSE", "Evaluation_R2"]
    ].mean().to_string())
    print("\nFiles saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
