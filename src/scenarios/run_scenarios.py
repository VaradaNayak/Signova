from pathlib import Path
import sys


# -------------------------------------------------
# MAKE SRC AVAILABLE FOR IMPORTS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"

sys.path.append(str(SRC_DIR))


from monitoring.relationship_monitor import (
    run_relationship_monitor
)


# -------------------------------------------------
# SCENARIO PATHS
# -------------------------------------------------

SCENARIO_DATA_DIR = (
    PROJECT_ROOT / "data" / "scenarios"
)


# -------------------------------------------------
# RUN ALL SIGNOVA EXPERIMENTS
# -------------------------------------------------

def run_all_scenarios():

    scenarios = [
        {
            "name": "STABLE SCENARIO",
            "input_file": (
                SCENARIO_DATA_DIR /
                "stable_scenario.csv"
            ),
            "output_file": (
                "stable_relationship_results.csv"
            )
        },
        {
            "name": "GRADUAL SHIFT SCENARIO",
            "input_file": (
                SCENARIO_DATA_DIR /
                "gradual_shift_scenario.csv"
            ),
            "output_file": (
                "gradual_relationship_results.csv"
            )
        },
        {
            "name": "STRONG SHIFT SCENARIO",
            "input_file": (
                SCENARIO_DATA_DIR /
                "strong_shift_scenario.csv"
            ),
            "output_file": (
                "strong_relationship_results.csv"
            )
        }
    ]

    print("\nSIGNOVA CONTROLLED SCENARIO EXPERIMENTS")
    print("=" * 60)

    all_results = {}

    for scenario in scenarios:

        print("\n" + "#" * 60)
        print(scenario["name"])
        print("#" * 60)

        results = run_relationship_monitor(
            input_file=scenario["input_file"],
            output_filename=scenario["output_file"],
            threshold=0.20
        )

        # Count detected relationship shifts
        shift_count = (
            results["Warning"]
            == "RELATIONSHIP SHIFT DETECTED"
        ).sum()

        all_results[
            scenario["name"]
        ] = shift_count

    # -------------------------------------------------
    # FINAL SUMMARY
    # -------------------------------------------------

    print("\n" + "=" * 60)
    print("SIGNOVA SCENARIO EXPERIMENT SUMMARY")
    print("=" * 60)

    for scenario_name, shift_count in (
        all_results.items()
    ):
        print(
            f"{scenario_name}: "
            f"{shift_count} relationship shift(s) detected"
        )

    print(
        "\nAll controlled scenario experiments "
        "completed successfully!"
    )


# -------------------------------------------------
# RUN
# -------------------------------------------------

if __name__ == "__main__":
    run_all_scenarios()