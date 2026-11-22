
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "controlled_experiments" / "stage7A_v3"
SOURCE = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"

FEATURE = "Momentum_5"
TARGET = "Future_Return_5"

target_scale = pd.read_csv(SOURCE)[TARGET].std()

scenarios = [
    "C0_stable",
    "C1_gradual_weakening",
    "C2_disappearance",
    "C3_reversal",
    "C4_nuisance_variation",
]


def normalized_slope(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x_centered = x - x.mean()
    y_centered = y - y.mean()

    return (
        np.sum(x_centered * y_centered)
        / np.sum(x_centered ** 2)
        / target_scale
    )


print("SIGNOVA STAGE 7A V3 DIAGNOSTICS")
print("=" * 65)

for scenario in scenarios:
    df = pd.read_csv(DATA / f"{scenario}_seed_42.csv")

    cp = int(df["Ground_Truth_Change_Point"].iloc[0])

    periods = [
        ("Before", df.iloc[:cp] if cp > 0 else df),
    ]

    if cp > 0:
        periods.append(("After", df.iloc[cp:]))

    print(f"\n{scenario}")

    for label, part in periods:
        signal_slope = normalized_slope(
            part[FEATURE],
            part["Injected_Signal"],
        )

        noise_corr = part[FEATURE].corr(
            part["Injected_Noise"]
        )

        target_corr = part[FEATURE].corr(part[TARGET])

        print(
            f"{label}: "
            f"signal_slope={signal_slope:.4f}, "
            f"noise_corr={noise_corr:.4f}, "
            f"target_corr={target_corr:.4f}"
        )

    reconstructed = (
        df["Injected_Signal"] + df["Injected_Noise"]
    )

    reconstruction_error = np.max(
        np.abs(reconstructed - df[TARGET])
    )

    print("Reconstruction error:", reconstruction_error)

print("\nDiagnostic inspection complete.")
