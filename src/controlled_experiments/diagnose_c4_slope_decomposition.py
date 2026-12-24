
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "controlled_experiments" / "stage7A_v3"
SOURCE = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"

FEATURE = "Momentum_5"
target_scale = pd.read_csv(SOURCE)["Future_Return_5"].std()


def normalized_slope(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    xc = x - x.mean()
    yc = y - y.mean()

    return np.sum(xc * yc) / np.sum(xc ** 2) / target_scale


print("C4 OLS SLOPE DECOMPOSITION")
print("=" * 70)

for seed in [42, 43, 44, 45, 46]:
    df = pd.read_csv(
        DATA / f"C4_nuisance_variation_seed_{seed}.csv"
    )

    cp = int(df["Ground_Truth_Change_Point"].iloc[0])

    for period, part in [
        ("Before", df.iloc[:cp]),
        ("After", df.iloc[cp:]),
    ]:
        signal_slope = normalized_slope(
            part[FEATURE], part["Injected_Signal"]
        )

        noise_slope = normalized_slope(
            part[FEATURE], part["Injected_Noise"]
        )

        target_slope = normalized_slope(
            part[FEATURE], part["Future_Return_5"]
        )

        reconstructed = signal_slope + noise_slope

        print(
            f"Seed {seed} | {period} | "
            f"Signal={signal_slope:.4f} | "
            f"Noise={noise_slope:+.4f} | "
            f"Target={target_slope:.4f} | "
            f"Check={reconstructed:.4f}"
        )

print("\nExpected structural coefficient: 0.35")
