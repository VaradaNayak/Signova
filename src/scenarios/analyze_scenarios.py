import pandas as pd
from pathlib import Path


# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results"


# -------------------------------------------------
# LOAD SCENARIO RESULTS
# -------------------------------------------------

def load_results(filename, scenario_name):
    """Load monitoring results for one scenario."""

    file_path = RESULTS_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Result file not found: {file_path}"
        )

    df = pd.read_csv(file_path)
    df["Scenario"] = scenario_name

    return df


# -------------------------------------------------
# ANALYZE ALL SCENARIOS
# -------------------------------------------------

def analyze_scenarios():

    scenarios = [
        (
            "stable_relationship_results.csv",
            "Stable"
        ),
        (
            "gradual_relationship_results.csv",
            "Gradual Shift"
        ),
        (
            "strong_relationship_results.csv",
            "Strong Shift"
        )
    ]

    all_results = []

    for filename, scenario_name in scenarios:

        df = load_results(
            filename,
            scenario_name
        )

        all_results.append(df)

    combined_df = pd.concat(
        all_results,
        ignore_index=True
    )

    # Count detected relationship shifts
    summary = (
        combined_df.groupby("Scenario")
        .agg(
            Features_Analyzed=(
                "Feature",
                "count"
            ),
            Shifts_Detected=(
                "Warning",
                lambda x: (
                    x == "RELATIONSHIP SHIFT DETECTED"
                ).sum()
            ),
            Average_Relationship_Change=(
                "Relationship_Change",
                "mean"
            ),
            Maximum_Relationship_Change=(
                "Relationship_Change",
                "max"
            )
        )
        .reset_index()
    )

    return combined_df, summary


# -------------------------------------------------
# RUN ANALYSIS
# -------------------------------------------------

if __name__ == "__main__":

    print("SIGNOVA Scenario Experiment Analysis")
    print("=" * 50)

    combined_df, summary_df = analyze_scenarios()

    print("\nScenario Comparison Summary:")
    print("-" * 50)

    print(summary_df.to_string(index=False))

    # Save combined results
    combined_path = (
        RESULTS_DIR /
        "scenario_comparison_detailed.csv"
    )

    combined_df.to_csv(
        combined_path,
        index=False
    )

    # Save summary
    summary_path = (
        RESULTS_DIR /
        "scenario_comparison_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print("\nAnalysis results saved successfully!")

    print(f"Detailed results: {combined_path}")
    print(f"Summary results: {summary_path}")