import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------
# LOAD FEATURE DATA
# -------------------------------------------------

def load_feature_data(filename):
    """Load and prepare feature data chronologically."""

    file_path = PROCESSED_DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"])

    return df.sort_values("Date").reset_index(drop=True)


# -------------------------------------------------
# PREPARE FEATURES
# -------------------------------------------------

FEATURES = [
    "Daily_Return",
    "Momentum_5",
    "Volatility_10",
    "Price_to_MA10",
    "Volume_Change"
]

TARGET = "Future_Return_5"


# -------------------------------------------------
# WALK-FORWARD PERFORMANCE MONITORING
# -------------------------------------------------

def monitor_performance(df, initial_train_size=50):
    """
    Train on past data and predict one observation at a time.

    This simulates how a model would be monitored as new
    market data becomes available.
    """

    results = []

    for i in range(initial_train_size, len(df)):

        # Only use information available before this point
        train_data = df.iloc[:i]
        test_data = df.iloc[i:i + 1]

        X_train = train_data[FEATURES]
        y_train = train_data[TARGET]

        X_test = test_data[FEATURES]
        y_test = test_data[TARGET]

        # Train baseline model
        model = RandomForestRegressor(
            n_estimators=200,
            random_state=42
        )

        model.fit(X_train, y_train)

        # Predict the next observation
        prediction = model.predict(X_test)[0]
        actual = y_test.iloc[0]

        # Absolute prediction error
        absolute_error = abs(actual - prediction)

        results.append({
            "Date": test_data["Date"].iloc[0],
            "Actual_Return": actual,
            "Predicted_Return": prediction,
            "Absolute_Error": absolute_error
        })

    return pd.DataFrame(results)


# -------------------------------------------------
# DETECT PERFORMANCE DEGRADATION
# -------------------------------------------------

def detect_performance_degradation(
    results_df,
    rolling_window=10
):
    """
    Track rolling MAE to observe whether model
    prediction error increases over time.
    """

    results_df = results_df.copy()

    results_df["Rolling_MAE"] = (
        results_df["Absolute_Error"]
        .rolling(window=rolling_window)
        .mean()
    )

    # Use the first valid rolling MAE as a baseline
    baseline_mae = results_df["Rolling_MAE"].dropna().iloc[0]

    # Initial warning threshold:
    # 50% higher error than baseline
    threshold = baseline_mae * 1.5

    results_df["Performance_Warning"] = np.where(
        results_df["Rolling_MAE"] >= threshold,
        "PERFORMANCE DEGRADATION",
        "Normal"
    )

    return results_df, baseline_mae, threshold


# -------------------------------------------------
# SAVE RESULTS
# -------------------------------------------------

def save_results(results_df):
    """Save performance monitoring results."""

    file_path = RESULTS_DIR / "performance_monitoring_results.csv"

    results_df.to_csv(file_path, index=False)

    print("\nPerformance monitoring results saved!")
    print(f"Location: {file_path}")


# -------------------------------------------------
# RUN PERFORMANCE MONITOR
# -------------------------------------------------

if __name__ == "__main__":

    INPUT_FILE = "AAPL_features.csv"

    # 1. Load data
    df = load_feature_data(INPUT_FILE)

    print("SIGNOVA Performance Monitoring Engine")
    print("=" * 50)
    print(f"Total observations: {len(df)}")

    # 2. Walk-forward monitoring
    results_df = monitor_performance(
        df,
        initial_train_size=50
    )

    print(
        f"\nWalk-forward predictions completed: "
        f"{len(results_df)}"
    )

    # 3. Detect degradation
    results_df, baseline_mae, threshold = (
        detect_performance_degradation(
            results_df,
            rolling_window=10
        )
    )

    print("\nPerformance Analysis")
    print("-" * 50)
    print(f"Initial Rolling MAE: {baseline_mae:.6f}")
    print(f"Warning Threshold:   {threshold:.6f}")

    warnings = results_df[
        results_df["Performance_Warning"]
        == "PERFORMANCE DEGRADATION"
    ]

    if not warnings.empty:
        first_warning_date = warnings["Date"].iloc[0]

        print(
            f"\n⚠️ First performance degradation "
            f"detected: {first_warning_date.date()}"
        )
    else:
        print(
            "\nNo performance degradation detected."
        )

    # 4. Save
    save_results(results_df)

    print("\nSIGNOVA performance monitoring completed!")