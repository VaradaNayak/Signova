
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "controlled_experiments" / "stage7A_v3"

FEATURES = [
    "Daily_Return",
    "Momentum_5",
    "Volatility_10",
    "Price_to_MA10",
    "Volume_Change",
]

print("NOISE CORRELATION WITH ALL PREDICTORS")
print("=" * 65)

for seed in [42, 43, 44, 45, 46]:
    df = pd.read_csv(
        DATA / f"C4_nuisance_variation_seed_{seed}.csv"
    )

    cp = int(df["Ground_Truth_Change_Point"].iloc[0])

    before = df.iloc[:cp]
    after = df.iloc[cp:]

    print(f"\nSEED {seed}")

    for feature in FEATURES:
        before_corr = before[feature].corr(
            before["Injected_Noise"]
        )
        after_corr = after[feature].corr(
            after["Injected_Noise"]
        )

        print(
            f"{feature:20s} "
            f"before={before_corr:+.4f} "
            f"after={after_corr:+.4f}"
        )

print("\nDiagnostic complete.")
