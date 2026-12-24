
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "controlled_experiments" / "stage7A_v2"
SOURCE = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"

FEATURE = "Momentum_5"
TARGET = "Future_Return_5"

BLOCK_SIZE = 20
BOOTSTRAPS = 1000

target_scale = pd.read_csv(SOURCE)[TARGET].std()


def slope(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x_centered = x - x.mean()
    y_centered = y - y.mean()

    return np.sum(x_centered * y_centered) / np.sum(x_centered ** 2)


def moving_block_bootstrap(df, rng):
    x = df[FEATURE].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float)

    n = len(df)
    sampled_x = []
    sampled_y = []

    while len(sampled_x) < n:
        start = int(rng.integers(0, n))
        indices = (start + np.arange(BLOCK_SIZE)) % n

        sampled_x.extend(x[indices])
        sampled_y.extend(y[indices])

    sampled_x = np.asarray(sampled_x[:n])
    sampled_y = np.asarray(sampled_y[:n])

    return slope(sampled_x, sampled_y) / target_scale


print("C4 MOVING-BLOCK BOOTSTRAP")
print("=" * 60)

for seed in [42, 43, 44, 45, 46]:
    df = pd.read_csv(DATA / f"C4_nuisance_variation_seed_{seed}.csv")

    cp = int(df["Ground_Truth_Change_Point"].iloc[0])

    before = df.iloc[:cp]
    after = df.iloc[cp:]

    rng_before = np.random.default_rng(seed + 20000)
    rng_after = np.random.default_rng(seed + 30000)

    before_slopes = np.array([
        moving_block_bootstrap(before, rng_before)
        for _ in range(BOOTSTRAPS)
    ])

    after_slopes = np.array([
        moving_block_bootstrap(after, rng_after)
        for _ in range(BOOTSTRAPS)
    ])

    differences = after_slopes - before_slopes

    print(f"\nSeed {seed}")
    print(f"Before mean: {before_slopes.mean():.4f}")
    print(f"After mean:  {after_slopes.mean():.4f}")
    print(
        "Difference 95% interval:",
        np.round(np.quantile(differences, [0.025, 0.975]), 4)
    )

print("\nGround-truth coefficient: 0.35 in both periods.")
print("Bootstrap block size:", BLOCK_SIZE)
print("Bootstrap repetitions:", BOOTSTRAPS)
