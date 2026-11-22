
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "controlled_experiments" / "stage7A_v2"
SOURCE = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"

FEATURE = "Momentum_5"
TARGET = "Future_Return_5"

target_scale = pd.read_csv(SOURCE)[TARGET].std()


def ols_hc3(df):
    x = df[FEATURE].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float)

    X = np.column_stack([np.ones(len(x)), x])

    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y

    residuals = y - X @ beta
    leverage = np.sum((X @ xtx_inv) * X, axis=1)

    adjusted = (residuals / (1 - leverage)) ** 2
    meat = X.T @ (X * adjusted[:, None])

    covariance = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.diag(covariance))

    # Normalize slope and standard error consistently.
    return beta[1] / target_scale, se[1] / target_scale


print("C4 NORMALIZED HC3 SLOPE UNCERTAINTY")
print("=" * 60)

for seed in [42, 43, 44, 45, 46]:
    df = pd.read_csv(
        DATA / f"C4_nuisance_variation_seed_{seed}.csv"
    )

    cp = int(df["Ground_Truth_Change_Point"].iloc[0])

    before, before_se = ols_hc3(df.iloc[:cp])
    after, after_se = ols_hc3(df.iloc[cp:])

    print(f"\nSeed {seed}")
    print(f"Before: {before:.4f} +/- {1.96 * before_se:.4f}")
    print(f"After:  {after:.4f} +/- {1.96 * after_se:.4f}")
    print(f"Difference: {after - before:.4f}")

print("\nGround-truth coefficient: 0.35 before and after")
print("Note: HC3 intervals do not account for serial dependence.")
