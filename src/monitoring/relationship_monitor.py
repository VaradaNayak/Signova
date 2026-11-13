import pandas as pd
import numpy as np
from pathlib import Path


# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------

def load_data(file_path):
    """Load any SIGNOVA feature or scenario dataset."""

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"])

    return df.sort_values("Date").reset_index(drop=True)


# -------------------------------------------------
# CALCULATE PREDICTOR–RETURN RELATIONSHIPS
# -------------------------------------------------

def calculate_relationships(df, features, target):
    """Calculate correlation between each feature and target."""

    relationships = {}

    for feature in features:
        relationships[feature] = df[feature].corr(
            df[target]
        )

    return relationships


# -------------------------------------------------
# COMPARE TWO TIME PERIODS
# -------------------------------------------------

def compare_periods(df, features, target):
    """Compare predictor-return relationships over time."""

    midpoint = len(df) // 2

    earlier_period = df.iloc[:midpoint]
    later_period = df.iloc[midpoint:]

    earlier_relationships = calculate_relationships(
        earlier_period, features, target
    )

    later_relationships = calculate_relationships(
        later_period, features, target
    )

    results = []

    for feature in features:

        earlier_corr = earlier_relationships[feature]
        later_corr = later_relationships[feature]

        change = abs(later_corr - earlier_corr)

        results.append({
            "Feature": feature,
            "Earlier_Correlation": earlier_corr,
            "Later_Correlation": later_corr,
            "Relationship_Change": change
        })

    return pd.DataFrame(results)


# -------------------------------------------------
# GENERATE WARNINGS
# -------------------------------------------------

def generate_warning(results_df, threshold=0.20):
    """Flag substantial predictor-return relationship shifts."""

    results_df = results_df.copy()

    results_df["Warning"] = np.where(
        results_df["Relationship_Change"] >= threshold,
        "RELATIONSHIP SHIFT DETECTED",
        "Stable"
    )

    return results_df


# -------------------------------------------------
# RUN MONITOR ON ANY DATASET
# -------------------------------------------------

def run_relationship_monitor(
    input_file,
    output_filename,
    threshold=0.20
):
    """
    Run the SIGNOVA relationship monitor on any
    feature or controlled scenario dataset.
    """

    FEATURES = [
        "Daily_Return",
        "Momentum_5",
        "Volatility_10",
        "Price_to_MA10",
        "Volume_Change"
    ]

    TARGET = "Future_Return_5"

    # Load data
    df = load_data(input_file)

    # Compare periods
    results_df = compare_periods(
        df,
        FEATURES,
        TARGET
    )

    # Generate warnings
    results_df = generate_warning(
        results_df,
        threshold
    )

    # Save results
    output_path = RESULTS_DIR / output_filename

    results_df.to_csv(
        output_path,
        index=False
    )

    # Display summary
    print("\nSIGNOVA Relationship Monitoring")
    print("=" * 50)
    print(f"Dataset: {Path(input_file).name}")
    print(f"Observations: {len(df)}")
    print("\nResults:")
    print(results_df.to_string(index=False))

    print(
        f"\nResults saved to: {output_path}"
    )

    return results_df


# -------------------------------------------------
# DEFAULT RUN
# -------------------------------------------------

if __name__ == "__main__":

    PROCESSED_DATA_DIR = (
        PROJECT_ROOT / "data" / "processed"
    )

    run_relationship_monitor(
        input_file=(
            PROCESSED_DATA_DIR /
            "AAPL_features.csv"
        ),
        output_filename=(
            "relationship_monitoring_results.csv"
        )
    )