
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "controlled_experiments" / "stage7A_v3"

SCENARIOS = [
    "C0_stable",
    "C1_gradual_weakening",
    "C2_disappearance",
    "C3_reversal",
    "C4_nuisance_variation",
]

FEATURE = "Momentum_5"
NOISE = "Injected_Noise"

print("NOISE-PREDICTOR CORRELATION ACROSS SEEDS")
print("=" * 65)

for scenario in SCENARIOS:
    print(f"\n{scenario}")

    for seed in [42, 43, 44, 45, 46]:
        df = pd.read_csv(
            DATA / f"{scenario}_seed_{seed}.csv"
        )

        cp = int(df["Ground_Truth_Change_Point"].iloc[0])

        before = df.iloc[:cp] if cp > 0 else df
        after = df.iloc[cp:] if cp > 0 else None

        before_corr = before[FEATURE].corr(before[NOISE])

        if after is not None:
            after_corr = after[FEATURE].corr(after[NOISE])
            print(
                f"Seed {seed}: "
                f"before={before_corr:.4f}, "
                f"after={after_corr:.4f}"
            )
        else:
            print(f"Seed {seed}: full={before_corr:.4f}")

print("\nInspection complete.")
