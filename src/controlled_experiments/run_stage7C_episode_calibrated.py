from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# SIGNOVA — STAGE 7C
# Episode-calibrated relationship threshold candidate
#
# Reads the existing Stage 7A V3 datasets.
# Does NOT modify Stage 7A, Stage 7B, or Stage 7B V4 outputs.
#
# Stage 7C changes ONLY the relationship-threshold selection:
# the threshold is the smallest value that prevents any run of
# PERSISTENCE consecutive relationship breaches in the stable
# calibration sequence.
#
# The performance detector remains identical to Stage 7B.
# This is a candidate method, not a claimed improvement.
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "results" / "controlled_experiments" / "stage7A_v3"
OUTPUT_DIR = ROOT / "results" / "controlled_experiments" / "stage7C"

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
PERFORMANCE_CALIBRATION_QUANTILE = 0.99
PERSISTENCE = 3
RIDGE_ALPHA = 1.0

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

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")

    df = df.sort_values("Observation").reset_index(drop=True)

    numeric = df[FEATURES + [TARGET]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError(f"{path.name}: missing or infinite numeric values")

    if not np.array_equal(df["Observation"].to_numpy(), np.arange(len(df))):
        raise ValueError(f"{path.name}: observation sequence is invalid")

    if df["Scenario"].nunique() != 1 or df["Seed"].nunique() != 1:
        raise ValueError(f"{path.name}: expected exactly one scenario and one seed")

    return df


def fit_ridge(X, y):
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-12] = 1.0
    Z = (X - mean) / scale

    y_mean = y.mean()
    centered_y = y - y_mean

    beta = np.linalg.solve(
        Z.T @ Z + RIDGE_ALPHA * np.eye(Z.shape[1]),
        Z.T @ centered_y,
    )

    return {"mean": mean, "scale": scale, "y_mean": y_mean, "beta": beta}


def predict_ridge(model, X):
    Z = (X - model["mean"]) / model["scale"]
    return model["y_mean"] + Z @ model["beta"]


def relationship_slope(x, y):
    x_mean = x.mean()
    y_mean = y.mean()
    denominator = np.sum((x - x_mean) ** 2)

    if denominator < 1e-12:
        return np.nan

    return np.sum((x - x_mean) * (y - y_mean)) / denominator


def persistent_alert(values):
    raw = np.asarray(values, dtype=bool)
    result = np.zeros(len(raw), dtype=bool)
    count = 0

    for i, value in enumerate(raw):
        count = count + 1 if value else 0
        if count >= PERSISTENCE:
            result[i] = True

    return result


def count_episodes(values):
    values = np.asarray(values, dtype=bool)
    if len(values) == 0:
        return 0

    starts = values & ~np.r_[False, values[:-1]]
    return int(starts.sum())


def episode_calibrated_threshold(scores, persistence):
    """
    Return the smallest threshold that yields zero confirmed alert
    episodes on the stable calibration sequence under the existing
    rule: score > threshold for `persistence` consecutive points.

    For every consecutive block of length PERSISTENCE, at least one
    score must be <= threshold. Therefore the smallest valid threshold
    is max over blocks(min(block)).

    Strict `>` is used by the detector, so equality does not breach.
    """
    values = np.asarray(scores, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < persistence:
        raise ValueError("Insufficient finite relationship calibration scores")

    block_minima = np.array([
        np.min(values[i:i + persistence])
        for i in range(len(values) - persistence + 1)
    ])

    threshold = float(np.max(block_minima))

    calibration_raw = values > threshold
    calibration_confirmed = persistent_alert(calibration_raw)
    calibration_episodes = count_episodes(calibration_confirmed)

    if calibration_episodes != 0:
        raise RuntimeError(
            "Episode-calibration invariant failed: calibration produced "
            f"{calibration_episodes} confirmed episodes."
        )

    return threshold, calibration_episodes, len(values), float(np.max(values))


def run_dataset(path):
    df = load_dataset(path)
    n = len(df)

    scenario = str(df["Scenario"].iloc[0])
    seed = int(df["Seed"].iloc[0])
    change_point = int(df["Ground_Truth_Change_Point"].iloc[0])

    stable_limit = change_point if change_point >= 0 else n
    train_end = int(stable_limit * TRAIN_FRACTION)
    calibration_end = int(stable_limit * CALIBRATION_FRACTION)

    if train_end <= RELATIONSHIP_WINDOW + MATURITY_GAP:
        raise ValueError("Insufficient training observations")
    if calibration_end - train_end < RELATIONSHIP_WINDOW:
        raise ValueError("Insufficient stable calibration observations")

    X = df[FEATURES].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float)
    primary = df[PRIMARY_FEATURE].to_numpy(dtype=float)

    # Training: only targets mature before train_end are used.
    train_indices = np.arange(0, train_end - MATURITY_GAP)
    if len(train_indices) < 100:
        raise ValueError("Insufficient mature training targets")

    model = fit_ridge(X[train_indices], y[train_indices])
    predictions = predict_ridge(model, X)
    absolute_errors = np.abs(y - predictions)

    baseline_slope = relationship_slope(primary[train_indices], y[train_indices])
    if not np.isfinite(baseline_slope):
        raise ValueError("Invalid baseline relationship slope")

    calibration_relationship_deviations = []
    calibration_performance_mae = []

    # Calibration sequence contains stable observations only.
    # At time t, target values through t - MATURITY_GAP are mature.
    for t in range(train_end, calibration_end):
        mature_end = t - MATURITY_GAP
        if mature_end < 0:
            continue

        rel_start = mature_end - RELATIONSHIP_WINDOW + 1
        if rel_start >= train_end - MATURITY_GAP:
            rel_x = primary[rel_start:mature_end + 1]
            rel_y = y[rel_start:mature_end + 1]

            if len(rel_x) == RELATIONSHIP_WINDOW:
                slope = relationship_slope(rel_x, rel_y)
                if np.isfinite(slope):
                    calibration_relationship_deviations.append(
                        abs(slope - baseline_slope)
                    )

        perf_start = mature_end - PERFORMANCE_WINDOW + 1
        if perf_start >= 0:
            errors = absolute_errors[perf_start:mature_end + 1]
            if len(errors) == PERFORMANCE_WINDOW:
                calibration_performance_mae.append(float(errors.mean()))

    if len(calibration_relationship_deviations) < 20:
        raise ValueError("Insufficient relationship calibration windows")
    if len(calibration_performance_mae) < 20:
        raise ValueError("Insufficient performance calibration windows")

    relationship_threshold, calibration_episode_count, calibration_score_count, calibration_max = (
        episode_calibrated_threshold(
            calibration_relationship_deviations,
            PERSISTENCE,
        )
    )

    # Performance detector is intentionally unchanged from Stage 7B.
    performance_threshold = float(
        np.quantile(
            calibration_performance_mae,
            PERFORMANCE_CALIBRATION_QUANTILE,
        )
    )

    timeline = []

    for t in range(calibration_end, n):
        mature_end = t - MATURITY_GAP
        relationship_deviation = np.nan
        rolling_mae = np.nan

        rel_start = mature_end - RELATIONSHIP_WINDOW + 1
        if rel_start >= 0:
            rel_x = primary[rel_start:mature_end + 1]
            rel_y = y[rel_start:mature_end + 1]

            if len(rel_x) == RELATIONSHIP_WINDOW:
                current_slope = relationship_slope(rel_x, rel_y)
                if np.isfinite(current_slope):
                    relationship_deviation = abs(current_slope - baseline_slope)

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

        timeline.append({
            "Observation": t,
            "Mature_Target_Through": mature_end,
            "Relationship_Slope_Deviation": relationship_deviation,
            "Rolling_MAE": rolling_mae,
            "Relationship_Raw": bool(relationship_raw),
            "Performance_Raw": bool(performance_raw),
        })

    timeline = pd.DataFrame(timeline)
    timeline["Relationship_Alert"] = persistent_alert(timeline["Relationship_Raw"])
    timeline["Performance_Alert"] = persistent_alert(timeline["Performance_Raw"])
    timeline["Combined_Alert"] = (
        timeline["Relationship_Alert"] | timeline["Performance_Alert"]
    )

    # Ground truth is attached only after all detector decisions are complete.
    timeline["Scenario"] = scenario
    timeline["Seed"] = seed
    timeline["Ground_Truth_Change_Point"] = change_point
    timeline["Ground_Truth_Coefficient"] = (
        df["Ground_Truth_Coefficient"].to_numpy()[
            timeline["Observation"].to_numpy(dtype=int)
        ]
    )
    timeline["Ground_Truth_Change"] = (
        df["Ground_Truth_Change"].to_numpy()[
            timeline["Observation"].to_numpy(dtype=int)
        ]
    )

    strategies = {
        "Relationship_Only": "Relationship_Alert",
        "Performance_Only": "Performance_Alert",
        "Combined": "Combined_Alert",
    }

    summary_rows = []
    if change_point >= 0:
        evaluation = timeline[timeline["Observation"] >= change_point]
    else:
        evaluation = timeline.copy()

    for strategy, column in strategies.items():
        alerts = timeline[timeline[column]]
        evaluation_alerts = evaluation[evaluation[column]]

        first_detection = (
            int(evaluation_alerts["Observation"].iloc[0])
            if len(evaluation_alerts) else None
        )

        detection_delay = (
            first_detection - change_point
            if change_point >= 0 and first_detection is not None
            else np.nan
        )

        if change_point >= 0:
            detected = first_detection is not None
            false_alert_count = int(
                timeline.loc[timeline["Observation"] < change_point, column].sum()
            )
        else:
            detected = False
            false_alert_count = int(timeline[column].sum())

        summary_rows.append({
            "Dataset": path.name,
            "Scenario": scenario,
            "Seed": seed,
            "Strategy": strategy,
            "Change_Point": change_point,
            "Detected": detected,
            "Detection_Observation": first_detection,
            "Detection_Delay_Observations": detection_delay,
            "Total_Alerts": len(alerts),
            "False_Alerts_Before_Change": false_alert_count,
            "Post_Change_Alert_Rate": (
                float(evaluation[column].mean()) if len(evaluation) else np.nan
            ),
            "Relationship_Threshold": relationship_threshold,
            "Performance_Threshold": performance_threshold,
            "Baseline_Relationship_Slope": baseline_slope,
            "Calibration_Relationship_Windows": len(calibration_relationship_deviations),
            "Calibration_Performance_Windows": len(calibration_performance_mae),
            "Calibration_Confirmed_Relationship_Episodes": calibration_episode_count,
            "Calibration_Relationship_Max_Deviation": calibration_max,
            "Calibration_Relationship_Score_Count": calibration_score_count,
            "Relationship_Threshold_Method": "minimum threshold yielding zero calibration episodes",
        })

    return pd.DataFrame(summary_rows), timeline


def main():
    files = sorted(INPUT_DIR.glob("C[0-4]_*.csv"))
    if len(files) != 25:
        raise RuntimeError(f"Expected 25 Stage 7A datasets, found {len(files)}")

    # Refuse to overwrite an existing Stage 7C run.
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"Output directory already contains files: {OUTPUT_DIR}\n"
            "Move/rename it manually before a new run. Nothing was overwritten."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []
    timelines = []

    print("=" * 72)
    print("SIGNOVA — STAGE 7C EPISODE-CALIBRATED CANDIDATE")
    print("=" * 72)

    for index, path in enumerate(files, start=1):
        print(f"[{index}/25] Processing {path.name}")
        summary, timeline = run_dataset(path)
        summaries.append(summary)
        timelines.append(timeline)

    results = pd.concat(summaries, ignore_index=True)
    all_timelines = pd.concat(timelines, ignore_index=True)

    scenario_summary = (
        results.groupby(["Scenario", "Strategy"], as_index=False)
        .agg(
            Dataset_Count=("Dataset", "count"),
            Detection_Rate=("Detected", "mean"),
            Mean_Detection_Delay=("Detection_Delay_Observations", "mean"),
            Mean_Total_Alerts=("Total_Alerts", "mean"),
            Mean_False_Alerts=("False_Alerts_Before_Change", "mean"),
            Mean_Post_Change_Alert_Rate=("Post_Change_Alert_Rate", "mean"),
            Mean_Relationship_Threshold=("Relationship_Threshold", "mean"),
            Mean_Calibration_Episodes=("Calibration_Confirmed_Relationship_Episodes", "mean"),
        )
    )

    results.to_csv(OUTPUT_DIR / "stage7C_dataset_results.csv", index=False)
    all_timelines.to_csv(OUTPUT_DIR / "stage7C_detection_timeline.csv", index=False)
    scenario_summary.to_csv(OUTPUT_DIR / "stage7C_summary.csv", index=False)

    config = [
        "SIGNOVA Stage 7C — Episode-calibrated relationship-threshold candidate",
        "Input: Existing Stage 7A V3 controlled datasets (25 datasets)",
        "Training, feature set, target, Ridge model, relationship score,",
        "maturity gap, relationship window, performance detector and persistence",
        "are retained from Stage 7B.",
        "",
        "Relationship threshold: smallest threshold yielding zero confirmed",
        "relationship-alert episodes in the stable calibration score sequence.",
        "This is the minimum threshold satisfying the zero-calibration-episode",
        "constraint under the existing PERSISTENCE consecutive-breach rule.",
        "Performance threshold: unchanged 99th percentile of calibration rolling MAE.",
        "Persistence: 3 consecutive raw breaches.",
        "Ground truth is attached only after detector decisions are complete.",
        "This is a candidate calibration method, not a guaranteed improvement.",
        "Calibration episode control does not guarantee the same false-alarm rate",
        "on the unseen evaluation period.",
    ]
    (OUTPUT_DIR / "stage7C_configuration.txt").write_text(
        "\n".join(config), encoding="utf-8"
    )

    print("\nSTAGE 7C COMPLETE")
    print(scenario_summary.to_string(index=False))
    print("\nOutputs:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
