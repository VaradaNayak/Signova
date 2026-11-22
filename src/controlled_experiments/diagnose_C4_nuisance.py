
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "results" / "controlled_experiments"
    / "stage7B" / "stage7B_detection_timeline.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "controlled_experiments"
    / "stage7B_v4_evaluation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

CHANGE_POINT = 1782

def as_bool(series):
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).ne(0)

    return series.astype(str).str.lower().isin(
        ["true", "1", "yes"]
    )


for col in ["Relationship_Raw", "Relationship_Alert"]:
    df[col] = as_bool(df[col])

rows = []

# C0 is divided at the same observation as C4
# to provide comparable reference periods.
for scenario in ["C0_stable", "C4_nuisance_variation"]:

    subset = df[df["Scenario"] == scenario].copy()

    for seed, group in subset.groupby("Seed"):

        group = group.sort_values("Observation")

        periods = {
            "Before_1782": group[
                group["Observation"] < CHANGE_POINT
            ],
            "After_1782": group[
                group["Observation"] >= CHANGE_POINT
            ],
        }

        for period_name, period in periods.items():

            if period.empty:
                continue

            score = period[
                "Relationship_Slope_Deviation"
            ].dropna()

            raw = period["Relationship_Raw"]
            confirmed = period["Relationship_Alert"]

            rows.append({
                "Scenario": scenario,
                "Seed": int(seed),
                "Period": period_name,
                "Observations": len(period),
                "Score_Mean": score.mean(),
                "Score_Median": score.median(),
                "Score_95th_Percentile": score.quantile(0.95),
                "Score_99th_Percentile": score.quantile(0.99),
                "Score_Max": score.max(),
                "Raw_Alert_Count": int(raw.sum()),
                "Raw_Alert_Rate": raw.mean(),
                "Confirmed_Alert_Count": int(confirmed.sum()),
                "Confirmed_Alert_Rate": confirmed.mean(),
            })

results = pd.DataFrame(rows)

output_file = (
    OUTPUT_DIR / "stage7B_C4_nuisance_diagnostic.csv"
)

results.to_csv(output_file, index=False)

print("\nC4 NUISANCE DIAGNOSTIC")
print("=" * 75)
print(results.to_string(index=False))

print("\nAVERAGE ACROSS SEEDS")
print("=" * 75)

summary = (
    results
    .groupby(["Scenario", "Period"])
    .mean(numeric_only=True)
    .reset_index()
)

print(summary.to_string(index=False))

print("\nSaved:", output_file)
