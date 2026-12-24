
from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# SIGNOVA — STAGE 7B
# Controlled Early-Warning Evaluation
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "results" / "controlled_experiments" / "stage7A_v3"
OUTPUT_DIR = ROOT / "results" / "controlled_experiments" / "stage7B"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
RIDGE_ALPHA = 1.0

REQUIRED_COLUMNS = (
    FEATURES
    + [
        TARGET,
        "Scenario",
        "Seed",
        "Observation",
        "Ground_Truth_Change",
        "Ground_Truth_Coefficient",
        "Ground_Truth_Change_Point",
    ]
)


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset(path):

    df = pd.read_csv(path)

    missing = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{path.name}: missing columns {missing}"
        )

    df = df.sort_values("Observation").reset_index(drop=True)

    numeric = df[FEATURES + [TARGET]].to_numpy(dtype=float)

    if not np.isfinite(numeric).all():
        raise ValueError(
            f"{path.name}: missing or infinite numeric values"
        )

    if not np.array_equal(
        df["Observation"].to_numpy(),
        np.arange(len(df))
    ):
        raise ValueError(
            f"{path.name}: observation sequence is invalid"
        )

    if df["Scenario"].nunique() != 1:
        raise ValueError("Multiple scenarios in one dataset")

    if df["Seed"].nunique() != 1:
        raise ValueError("Multiple seeds in one dataset")

    return df


# ============================================================
# RIDGE MODEL — NUMPY IMPLEMENTATION
# ============================================================

def fit_ridge(X, y):

    mean = X.mean(axis=0)
    scale = X.std(axis=0)

    scale[scale < 1e-12] = 1.0

    Z = (X - mean) / scale

    y_mean = y.mean()
    centered_y = y - y_mean

    identity = np.eye(Z.shape[1])

    beta = np.linalg.solve(
        Z.T @ Z + RIDGE_ALPHA * identity,
        Z.T @ centered_y
    )

    return {
        "mean": mean,
        "scale": scale,
        "y_mean": y_mean,
        "beta": beta,
    }


def predict_ridge(model, X):

    Z = (X - model["mean"]) / model["scale"]

    return model["y_mean"] + Z @ model["beta"]


# ============================================================
# ROLLING RELATIONSHIP SLOPE
# ============================================================

def relationship_slope(x, y):

    x_mean = x.mean()
    y_mean = y.mean()

    denominator = np.sum((x - x_mean) ** 2)

    if denominator < 1e-12:
        return np.nan

    return np.sum(
        (x - x_mean) * (y - y_mean)
    ) / denominator


# ============================================================
# PERSISTENCE FILTER
# ============================================================

def persistent_alert(values, threshold):

    raw = np.asarray(values, dtype=bool)

    result = np.zeros(len(raw), dtype=bool)

    count = 0

    for i, value in enumerate(raw):

        if value:
            count += 1
        else:
            count = 0

        if count >= PERSISTENCE:
            result[i] = True

    return result


# ============================================================
# ONE DATASET EXPERIMENT
# ============================================================

def run_dataset(path):

    df = load_dataset(path)

    n = len(df)

    scenario = str(df["Scenario"].iloc[0])
    seed = int(df["Seed"].iloc[0])

    change_point = int(
        df["Ground_Truth_Change_Point"].iloc[0]
    )

    # For C0, the complete dataset is stable.
    stable_limit = change_point if change_point >= 0 else n

    train_end = int(stable_limit * TRAIN_FRACTION)

    calibration_end = int(
        stable_limit * CALIBRATION_FRACTION
    )

    if train_end <= RELATIONSHIP_WINDOW + MATURITY_GAP:
        raise ValueError("Insufficient training observations")

    if calibration_end - train_end < RELATIONSHIP_WINDOW:
        raise ValueError("Insufficient stable calibration observations")

    X = df[FEATURES].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float)

    primary = df[PRIMARY_FEATURE].to_numpy(dtype=float)

    # --------------------------------------------------------
    # TRAINING DATA
    # Only targets mature before the training cutoff are used.
    # --------------------------------------------------------

    train_indices = np.arange(
        0,
        train_end - MATURITY_GAP
    )

    if len(train_indices) < 100:
        raise ValueError("Insufficient mature training targets")

    model = fit_ridge(
        X[train_indices],
        y[train_indices]
    )

    predictions = predict_ridge(model, X)

    absolute_errors = np.abs(y - predictions)

    # --------------------------------------------------------
    # BASELINE RELATIONSHIP
    # --------------------------------------------------------

    baseline_slope = relationship_slope(
        primary[train_indices],
        y[train_indices]
    )

    if not np.isfinite(baseline_slope):
        raise ValueError("Invalid baseline relationship slope")

    # --------------------------------------------------------
    # CALIBRATION
    #
    # At observation t, only targets from rows <= t - 5
    # are considered mature and available.
    # --------------------------------------------------------

    calibration_relationship_deviations = []
    calibration_performance_mae = []

    for t in range(train_end, calibration_end):

        mature_end = t - MATURITY_GAP

        if mature_end < 0:
            continue

        # Relationship monitor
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

        # Performance monitor
        perf_start = mature_end - PERFORMANCE_WINDOW + 1

        if perf_start >= 0:

            errors = absolute_errors[
                perf_start:mature_end + 1
            ]

            if len(errors) == PERFORMANCE_WINDOW:

                calibration_performance_mae.append(
                    errors.mean()
                )

    if len(calibration_relationship_deviations) < 20:
        raise ValueError(
            "Insufficient relationship calibration windows"
        )

    if len(calibration_performance_mae) < 20:
        raise ValueError(
            "Insufficient performance calibration windows"
        )

    relationship_threshold = float(
        np.quantile(
            calibration_relationship_deviations,
            CALIBRATION_QUANTILE
        )
    )

    performance_threshold = float(
        np.quantile(
            calibration_performance_mae,
            CALIBRATION_QUANTILE
        )
    )

    # --------------------------------------------------------
    # EVALUATION
    # --------------------------------------------------------

    timeline = []

    for t in range(calibration_end, n):

        mature_end = t - MATURITY_GAP

        relationship_deviation = np.nan
        rolling_mae = np.nan

        # Relationship estimate
        rel_start = mature_end - RELATIONSHIP_WINDOW + 1

        if rel_start >= 0:

            rel_x = primary[rel_start:mature_end + 1]
            rel_y = y[rel_start:mature_end + 1]

            if len(rel_x) == RELATIONSHIP_WINDOW:

                current_slope = relationship_slope(
                    rel_x,
                    rel_y
                )

                if np.isfinite(current_slope):

                    relationship_deviation = abs(
                        current_slope - baseline_slope
                    )

        # Performance estimate
        perf_start = mature_end - PERFORMANCE_WINDOW + 1

        if perf_start >= 0:

            errors = absolute_errors[
                perf_start:mature_end + 1
            ]

            if len(errors) == PERFORMANCE_WINDOW:
                rolling_mae = errors.mean()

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
            "Relationship_Raw": relationship_raw,
            "Performance_Raw": performance_raw,
        })

    timeline = pd.DataFrame(timeline)

    # Persistence is applied independently to both detectors.
    timeline["Relationship_Alert"] = persistent_alert(
        timeline["Relationship_Raw"],
        relationship_threshold
    )

    timeline["Performance_Alert"] = persistent_alert(
        timeline["Performance_Raw"],
        performance_threshold
    )

    timeline["Combined_Alert"] = (
        timeline["Relationship_Alert"]
        | timeline["Performance_Alert"]
    )

    # --------------------------------------------------------
    # GROUND TRUTH — EVALUATION ONLY
    # --------------------------------------------------------

    timeline["Scenario"] = scenario
    timeline["Seed"] = seed
    timeline["Ground_Truth_Change_Point"] = change_point

    timeline["Ground_Truth_Coefficient"] = (
        df["Ground_Truth_Coefficient"]
        .to_numpy()[timeline["Observation"].to_numpy()]
    )

    timeline["Ground_Truth_Change"] = (
        df["Ground_Truth_Change"]
        .to_numpy()[timeline["Observation"].to_numpy()]
    )

    # --------------------------------------------------------
    # DETECTION METRICS
    # --------------------------------------------------------

    strategies = {
        "Relationship_Only": "Relationship_Alert",
        "Performance_Only": "Performance_Alert",
        "Combined": "Combined_Alert",
    }

    summary_rows = []

    if change_point >= 0:

        evaluation = timeline[
            timeline["Observation"] >= change_point
        ]

    else:

        evaluation = timeline.copy()

    for strategy, column in strategies.items():

        alerts = timeline[
            timeline[column]
        ]

        evaluation_alerts = evaluation[
            evaluation[column]
        ]

        first_detection = (
            int(evaluation_alerts["Observation"].iloc[0])
            if len(evaluation_alerts)
            else None
        )

        if change_point >= 0 and first_detection is not None:

            detection_delay = first_detection - change_point

        else:

            detection_delay = np.nan

        if change_point >= 0:

            detected = first_detection is not None

            false_alert_count = int(
                timeline.loc[
                    timeline["Observation"] < change_point,
                    column
                ].sum()
            )

        else:

            detected = False

            false_alert_count = int(
                timeline[column].sum()
            )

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
                float(evaluation[column].mean())
                if len(evaluation)
                else np.nan
            ),
            "Relationship_Threshold": relationship_threshold,
            "Performance_Threshold": performance_threshold,
            "Baseline_Relationship_Slope": baseline_slope,
            "Calibration_Relationship_Windows": len(
                calibration_relationship_deviations
            ),
            "Calibration_Performance_Windows": len(
                calibration_performance_mae
            ),
        })

    return (
        pd.DataFrame(summary_rows),
        timeline
    )


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    files = sorted(
        INPUT_DIR.glob("C[0-4]_*.csv")
    )

    if len(files) != 25:
        raise RuntimeError(
            f"Expected 25 scenario datasets, found {len(files)}"
        )

    all_summaries = []
    all_timelines = []

    print("=" * 65)
    print("SIGNOVA — STAGE 7B CONTROLLED EARLY-WARNING EXPERIMENT")
    print("=" * 65)

    for index, path in enumerate(files, start=1):

        print(
            f"[{index}/25] Processing {path.name} ..."
        )

        summary, timeline = run_dataset(path)

        all_summaries.append(summary)
        all_timelines.append(timeline)

    results = pd.concat(
        all_summaries,
        ignore_index=True
    )

    timelines = pd.concat(
        all_timelines,
        ignore_index=True
    )

    # Save detailed outputs
    results.to_csv(
        OUTPUT_DIR / "stage7B_dataset_results.csv",
        index=False
    )

    timelines.to_csv(
        OUTPUT_DIR / "stage7B_detection_timeline.csv",
        index=False
    )

    # Scenario-level summary
    scenario_summary = (
        results
        .groupby(
            ["Scenario", "Strategy"],
            as_index=False
        )
        .agg(
            Dataset_Count=("Dataset", "count"),
            Detection_Rate=("Detected", "mean"),
            Mean_Detection_Delay=(
                "Detection_Delay_Observations",
                "mean"
            ),
            Mean_Total_Alerts=("Total_Alerts", "mean"),
            Mean_False_Alerts=(
                "False_Alerts_Before_Change",
                "mean"
            ),
            Mean_Post_Change_Alert_Rate=(
                "Post_Change_Alert_Rate",
                "mean"
            ),
        )
    )

    scenario_summary.to_csv(
        OUTPUT_DIR / "stage7B_summary.csv",
        index=False
    )

    # Configuration and methodological record
    config = [
        "SIGNOVA Stage 7B — Controlled Early-Warning Evaluation",
        "",
        "Input: Stage 7A V3 controlled scenario datasets",
        "Datasets: 25 (5 scenarios x 5 seeds)",
        "Observations per dataset: 2970",
        "",
        f"Primary predictor: {PRIMARY_FEATURE}",
        f"Target: {TARGET}",
        f"Target maturity delay: {MATURITY_GAP} observations",
        f"Relationship window: {RELATIONSHIP_WINDOW}",
        f"Performance window: {PERFORMANCE_WINDOW}",
        f"Training fraction of stable period: {TRAIN_FRACTION}",
        f"Calibration endpoint fraction: {CALIBRATION_FRACTION}",
        f"Calibration quantile: {CALIBRATION_QUANTILE}",
        f"Persistence: {PERSISTENCE} consecutive observations",
        f"Ridge alpha: {RIDGE_ALPHA}",
        "",
        "Relationship detector: rolling univariate regression slope",
        "Performance detector: frozen ridge model and rolling MAE",
        "Combined detector: logical union of both alerts",
        "",
        "Ground-truth columns are excluded from detector inputs.",
        "Ground truth is used only for evaluation.",
        "Injected_Signal and Injected_Noise are not detector inputs.",
        "Calibration uses stable observations only.",
        "No existing Stage 7A or historical research outputs are overwritten.",
        "",
        "Important: This is a controlled single-primary-predictor benchmark.",
        "It is not yet evidence of live-market early-warning performance.",
    ]

    (OUTPUT_DIR / "stage7B_configuration.txt").write_text(
        "\n".join(config),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("STAGE 7B COMPLETE")
    print("=" * 65)

    print("\nScenario-level results:")
    print(scenario_summary.to_string(index=False))

    print("\nFiles saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
