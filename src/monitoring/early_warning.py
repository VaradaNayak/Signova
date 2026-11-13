import pandas as pd
from pathlib import Path


# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"


# -------------------------------------------------
# LOAD MONITORING RESULTS
# -------------------------------------------------

def load_results(filename):
    """Load a CSV file from the results directory."""

    file_path = RESULTS_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Results file not found: {file_path}"
        )

    return pd.read_csv(file_path)


# -------------------------------------------------
# ANALYSE EARLY WARNING STATUS
# -------------------------------------------------

def analyse_early_warning(
    relationship_df,
    performance_df
):
    """
    Compare relationship monitoring with
    model performance monitoring.

    The current version reports whether
    relationship shifts exist and whether
    performance degradation has occurred.
    """

    shifted_features = relationship_df[
        relationship_df["Warning"]
        == "RELATIONSHIP SHIFT DETECTED"
    ]

    performance_warnings = performance_df[
        performance_df["Performance_Warning"]
        == "PERFORMANCE DEGRADATION"
    ]

    return shifted_features, performance_warnings


# -------------------------------------------------
# RUN EARLY WARNING ANALYSIS
# -------------------------------------------------

if __name__ == "__main__":

    print("SIGNOVA Early Warning Analysis")
    print("=" * 50)

    # Load previous monitoring results
    relationship_df = load_results(
        "relationship_monitoring_results.csv"
    )

    performance_df = load_results(
        "performance_monitoring_results.csv"
    )

    # Analyse results
    shifted_features, performance_warnings = (
        analyse_early_warning(
            relationship_df,
            performance_df
        )
    )

    print("\nRelationship Monitoring")
    print("-" * 50)

    if not shifted_features.empty:
        print(
            f"Relationship shifts detected in "
            f"{len(shifted_features)} feature(s):"
        )

        for feature in shifted_features["Feature"]:
            print(f"⚠️ {feature}")
    else:
        print("No significant relationship shifts detected.")

    print("\nPerformance Monitoring")
    print("-" * 50)

    if not performance_warnings.empty:
        first_date = pd.to_datetime(
            performance_warnings["Date"].iloc[0]
        )

        print(
            "⚠️ Performance degradation detected on: "
            f"{first_date.date()}"
        )
    else:
        print(
            "✓ No performance degradation detected "
            "in the current monitoring period."
        )

    print("\nSIGNOVA EARLY WARNING STATUS")
    print("=" * 50)

    if (
        not shifted_features.empty
        and performance_warnings.empty
    ):
        print(
            "EARLY SIGNAL OBSERVED: Predictor-return "
            "relationships have shifted, while the model "
            "has not yet crossed the performance "
            "degradation threshold."
        )

        print(
            "\nNote: This is an observational signal from "
            "the current dataset, not yet proof of early "
            "model failure detection."
        )

    elif (
        not shifted_features.empty
        and not performance_warnings.empty
    ):
        print(
            "Both relationship shifts and performance "
            "degradation were detected."
        )

        print(
            "Further timeline analysis is required to "
            "measure whether SIGNOVA provided an earlier "
            "warning."
        )

    else:
        print(
            "No early warning signal detected in the "
            "current monitoring period."
        )

    print("\nSIGNOVA early warning analysis completed!")