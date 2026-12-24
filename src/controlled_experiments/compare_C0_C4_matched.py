
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "results" / "controlled_experiments"
    / "stage7B" / "stage7B_detection_timeline.csv"
)

OUTPUT = (
    ROOT / "results" / "controlled_experiments"
    / "stage7B_v4_evaluation"
    / "stage7B_C0_C4_matched_comparison.csv"
)

df = pd.read_csv(INPUT)

def to_bool(series):
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).ne(0)

    return series.astype(str).str.lower().isin(
        ["true", "1", "yes"]
    )


df["Relationship_Alert"] = to_bool(
    df["Relationship_Alert"]
)

rows = []

for seed in sorted(df["Seed"].unique()):

    c0 = df[
        (df["Scenario"] == "C0_stable")
        & (df["Seed"] == seed)
    ].copy()

    c4 = df[
        (df["Scenario"] == "C4_nuisance_variation")
        & (df["Seed"] == seed)
    ].copy()

    # Compare only observations present in both timelines.
    common = sorted(
        set(c0["Observation"].astype(int))
        & set(c4["Observation"].astype(int))
    )

    if not common:
        print(f"No overlapping observations for seed {seed}")
        continue

    c0 = c0[
        c0["Observation"].isin(common)
    ].sort_values("Observation")

    c4 = c4[
        c4["Observation"].isin(common)
    ].sort_values("Observation")

    # Ensure exactly matching observation indices.
    assert (
        c0["Observation"].astype(int).tolist()
        == c4["Observation"].astype(int).tolist()
    )

    for scenario, group in [
        ("C0_stable", c0),
        ("C4_nuisance_variation", c4),
    ]:

        score = group[
            "Relationship_Slope_Deviation"
        ].dropna()

        alerts = group["Relationship_Alert"]

        rows.append({
            "Seed": int(seed),
            "Scenario": scenario,
            "Common_Start": int(group["Observation"].min()),
            "Common_End": int(group["Observation"].max()),
            "Common_Observations": len(group),
            "Score_Mean": score.mean(),
            "Score_Median": score.median(),
            "Score_95th_Percentile": score.quantile(0.95),
            "Score_99th_Percentile": score.quantile(0.99),
            "Alert_Count": int(alerts.sum()),
            "Alert_Rate": alerts.mean(),
        })

results = pd.DataFrame(rows)

results.to_csv(OUTPUT, index=False)

print("\nMATCHED C0 VS C4 COMPARISON")
print("=" * 70)
print(results.to_string(index=False))

print("\nAVERAGE ACROSS SEEDS")
print("=" * 70)

summary = (
    results
    .groupby("Scenario")
    .mean(numeric_only=True)
    .reset_index()
)

print(summary.to_string(index=False))

print("\nSaved:", OUTPUT)
