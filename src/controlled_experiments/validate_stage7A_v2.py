
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "results" / "controlled_experiments" / "stage7A_v2"

SCENARIOS = [
    "C0_stable",
    "C1_gradual_weakening",
    "C2_disappearance",
    "C3_reversal",
    "C4_nuisance_variation",
]

PRIMARY = "Momentum_5"
TARGET = "Future_Return_5"

print("SIGNOVA STAGE 7A V2 VALIDATION")
print("=" * 55)

for scenario in SCENARIOS:
    path = DATA_DIR / f"{scenario}_seed_42.csv"
    df = pd.read_csv(path)

    cp = int(df["Ground_Truth_Change_Point"].iloc[0])

    before = df.iloc[:cp] if cp > 0 else df
    after = df.iloc[cp:] if cp > 0 else None

    print(f"\n{scenario}")
    print("-" * 40)

    print("Rows:", len(df))
    print(
        "Coefficient:",
        round(df["Ground_Truth_Coefficient"].iloc[0], 4),
        "->",
        round(df["Ground_Truth_Coefficient"].iloc[-1], 4),
    )

    print(
        "Before correlation:",
        round(before[PRIMARY].corr(before[TARGET]), 4),
    )

    if after is not None and len(after) > 1:
        print(
            "After correlation:",
            round(after[PRIMARY].corr(after[TARGET]), 4),
        )

        print(
            "Predictor mean:",
            round(before[PRIMARY].mean(), 4),
            "->",
            round(after[PRIMARY].mean(), 4),
        )

        print(
            "Predictor std:",
            round(before[PRIMARY].std(), 4),
            "->",
            round(after[PRIMARY].std(), 4),
        )

    print("Missing values:", int(df.isna().sum().sum()))

files = list(DATA_DIR.glob("*.csv"))
print("\nTotal CSV datasets:", len(files))
print("Expected datasets: 25")
print("\nValidation inspection complete.")
