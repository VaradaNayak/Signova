
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "results" / "controlled_experiments" / "stage7A_v2"
SOURCE = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"

FEATURE = "Momentum_5"
TARGET = "Future_Return_5"

target_scale = pd.read_csv(SOURCE)[TARGET].std()


def estimate_slope(df):
    x = df[FEATURE].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float)

    design = np.column_stack([np.ones(len(x)), x])
    slope = np.linalg.lstsq(design, y, rcond=None)[0][1]

    return slope / target_scale


print("CONDITIONAL SLOPE VALIDATION")
print("=" * 55)

scenarios = [
    "C0_stable",
    "C1_gradual_weakening",
    "C2_disappearance",
    "C3_reversal",
    "C4_nuisance_variation",
]

for scenario in scenarios:
    df = pd.read_csv(DATA_DIR / f"{scenario}_seed_42.csv")

    cp = int(df["Ground_Truth_Change_Point"].iloc[0])

    if cp < 0:
        print(
            f"\n{scenario}: full-sample slope = "
            f"{estimate_slope(df):.4f}"
        )
        continue

    before = df.iloc[:cp]
    after = df.iloc[cp:]

    print(f"\n{scenario}")
    print("Before estimated slope:", round(estimate_slope(before), 4))
    print("After estimated slope: ", round(estimate_slope(after), 4))
    print(
        "Ground-truth coefficient:",
        round(df["Ground_Truth_Coefficient"].iloc[0], 4),
        "->",
        round(df["Ground_Truth_Coefficient"].iloc[-1], 4),
    )
