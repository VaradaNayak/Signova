
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FILE = (
    ROOT / "results" / "controlled_experiments"
    / "stage7B_v3_evaluation"
    / "stage7B_v3_dataset_results.csv"
)

df = pd.read_csv(FILE)

structural = df[
    df["Scenario"].isin([
        "C1_gradual_weakening",
        "C2_disappearance",
        "C3_reversal",
    ])
].copy()

structural["Timing_Category"] = "Not detected"

structural.loc[
    structural["Signed_Detection_Timing"] < 0,
    "Timing_Category"
] = "Early warning"

structural.loc[
    structural["Signed_Detection_Timing"] == 0,
    "Timing_Category"
] = "At change point"

structural.loc[
    structural["Signed_Detection_Timing"] > 0,
    "Timing_Category"
] = "After change"

print("\nINDIVIDUAL SEED RESULTS")
print("-----------------------")

columns = [
    "Scenario",
    "Seed",
    "Strategy",
    "Detection",
    "Signed_Detection_Timing",
    "Lead_Time",
    "Detection_Delay",
    "Timing_Category",
]

print(
    structural[columns]
    .sort_values(["Scenario", "Strategy", "Seed"])
    .to_string(index=False)
)

print("\nTIMING CATEGORY COUNTS")
print("----------------------")

counts = (
    structural
    .groupby(["Scenario", "Strategy", "Timing_Category"])
    .size()
    .unstack(fill_value=0)
)

print(counts.to_string())

print("\nDETECTION TIMING VARIABILITY")
print("----------------------------")

timing = (
    structural[structural["Detection"] == 1]
    .groupby(["Scenario", "Strategy"])
    ["Signed_Detection_Timing"]
    .agg(["count", "mean", "median", "std", "min", "max"])
    .reset_index()
)

print(timing.to_string(index=False))
