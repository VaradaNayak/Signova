from pathlib import Path
import pandas as pd

# ============================================================
# SIGNOVA — STAGE 7B vs STAGE 7C COMPARISON
# Reads only the already-generated V4 evaluation summaries.
# Does not rerun either detector and does not overwrite inputs.
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

B_FILE = (
    ROOT / "results" / "controlled_experiments"
    / "stage7B_v4_evaluation" / "stage7B_v4_scenario_summary.csv"
)
C_FILE = (
    ROOT / "results" / "controlled_experiments"
    / "stage7C_v1_evaluation" / "stage7C_v1_scenario_summary.csv"
)
OUTPUT_DIR = ROOT / "results" / "controlled_experiments" / "stage7B_vs_stage7C"
OUTPUT_FILE = OUTPUT_DIR / "stage7B_vs_stage7C_comparison.csv"


def main():
    for path in [B_FILE, C_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"Required evaluation summary not found: {path}")

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Comparison output already exists: {OUTPUT_FILE}. "
            "Move/rename it manually; nothing was overwritten."
        )

    b = pd.read_csv(B_FILE)
    c = pd.read_csv(C_FILE)

    keys = ["Scenario", "Strategy"]
    metrics = [
        "Detection",
        "Detection_Delay",
        "Pre_Change_False_Alarm_Episodes",
        "False_Alarms_Per_1000_Pre_Change_Observations",
        "Nuisance_New_Post_Change_Episodes",
        "Nuisance_Alerts_Per_1000_Post_Change_Observations",
        "Post_Change_Alert_Rate",
    ]

    missing_b = [m for m in metrics if m not in b.columns]
    missing_c = [m for m in metrics if m not in c.columns]
    if missing_b or missing_c:
        raise ValueError(
            f"Missing metrics. Stage 7B: {missing_b}; Stage 7C: {missing_c}"
        )

    b = b[keys + metrics].copy()
    c = c[keys + metrics].copy()
    b = b.rename(columns={m: f"Stage7B_{m}" for m in metrics})
    c = c.rename(columns={m: f"Stage7C_{m}" for m in metrics})

    comparison = b.merge(c, on=keys, how="outer", validate="one_to_one")

    for metric in metrics:
        comparison[f"Change_Stage7C_minus_Stage7B_{metric}"] = (
            comparison[f"Stage7C_{metric}"] - comparison[f"Stage7B_{metric}"]
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_FILE, index=False)

    print("STAGE 7B vs STAGE 7C COMPARISON CREATED")
    print(comparison.to_string(index=False))
    print("\nOutput:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
