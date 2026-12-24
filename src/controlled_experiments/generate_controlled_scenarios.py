
from pathlib import Path
import json

import numpy as np
import pandas as pd


# --------------------------------------------------
# SIGNOVA STAGE 7A
# Controlled Predictor-Return Relationship Generator
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"
OUTPUT = ROOT / "results" / "controlled_experiments" / "stage7A"

FEATURES = [
    "Daily_Return",
    "Momentum_5",
    "Volatility_10",
    "Price_to_MA10",
    "Volume_Change",
]

TARGET = "Future_Return_5"

SEEDS = [42, 43, 44, 45, 46]
BLOCK_SIZE = 20
CHANGE_POINT_FRACTION = 0.60
WEAKENING_LENGTH = 500

PRIMARY_FEATURE = "Momentum_5"


def load_reference():
    data = pd.read_csv(SOURCE)

    required = FEATURES + [TARGET]

    if not all(c in data.columns for c in required):
        raise ValueError("Required feature or target columns missing.")

    data = data[required].replace([np.inf, -np.inf], np.nan)
    data = data.dropna().reset_index(drop=True)

    if len(data) < 1000:
        raise ValueError("Insufficient historical observations.")

    return data


def block_bootstrap_indices(n, block_size, rng):
    """Sample contiguous historical blocks with replacement."""
    indices = []

    while len(indices) < n:
        start = int(rng.integers(0, n))
        block = [
            (start + j) % n
            for j in range(block_size)
        ]
        indices.extend(block)

    return np.asarray(indices[:n])


def generate_scenario(reference, scenario, seed):
    rng = np.random.default_rng(seed)

    n = len(reference)
    change_point = int(n * CHANGE_POINT_FRACTION)

    # Sample historical feature rows in blocks.
    indices = block_bootstrap_indices(
        n, BLOCK_SIZE, rng
    )

    X = reference[FEATURES].to_numpy()[indices].copy()

    # Standardize using historical calibration statistics.
    means = reference[FEATURES].mean().to_numpy()
    stds = reference[FEATURES].std().to_numpy()

    stds = np.where(stds == 0, 1.0, stds)

    X = (X - means) / stds

    # Historical target scale is used for noise calibration.
    target_std = reference[TARGET].std()

    # A controlled signal is deliberately injected.
    # This is NOT an estimate of the real AAPL coefficient.
    beta_initial = 0.35
    beta_final = 0.35

    primary_idx = FEATURES.index(PRIMARY_FEATURE)

    coefficients = np.zeros(n)
    coefficients[:] = beta_initial

    # Ground-truth relationship changes.
    if scenario == "C1_gradual_weakening":
        end = min(change_point + WEAKENING_LENGTH, n)

        coefficients[change_point:end] = np.linspace(
            beta_initial, 0.0, end - change_point
        )

        coefficients[end:] = 0.0

    elif scenario == "C2_disappearance":
        coefficients[change_point:] = 0.0

    elif scenario == "C3_reversal":
        coefficients[change_point:] = -beta_final

    elif scenario == "C4_nuisance_variation":
        # Distribution changes, relationship coefficient stays fixed.
        X[change_point:, primary_idx] = (
            1.5 * X[change_point:, primary_idx] + 0.75
        )

    elif scenario != "C0_stable":
        raise ValueError(f"Unknown scenario: {scenario}")

    # Historical target noise, resampled in contiguous blocks.
    historical_target = reference[TARGET].to_numpy()
    noise = historical_target[indices].copy()

    noise = noise - noise.mean()
    noise_std = noise.std()

    if noise_std == 0:
        raise ValueError("Historical noise has zero variance.")

    noise = noise / noise_std * target_std

    # Inject the controlled relationship.
    signal = coefficients * X[:, primary_idx] * target_std

    y = signal + noise

    output = pd.DataFrame(
        X, columns=FEATURES
    )

    output[TARGET] = y

    output["Scenario"] = scenario
    output["Seed"] = seed
    output["Observation"] = np.arange(n)

    output["Ground_Truth_Change"] = (
        np.arange(n) >= change_point
        if scenario != "C0_stable"
        else False
    )

    output["Ground_Truth_Coefficient"] = coefficients

    output["Ground_Truth_Change_Point"] = (
        change_point if scenario != "C0_stable" else -1
    )

    return output, change_point


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    reference = load_reference()

    scenarios = [
        "C0_stable",
        "C1_gradual_weakening",
        "C2_disappearance",
        "C3_reversal",
        "C4_nuisance_variation",
    ]

    metadata = {
        "project": "SIGNOVA",
        "stage": "7A",
        "source": str(SOURCE),
        "reference_rows": len(reference),
        "features": FEATURES,
        "target": TARGET,
        "primary_feature": PRIMARY_FEATURE,
        "block_size": BLOCK_SIZE,
        "seeds": SEEDS,
        "change_point_fraction": CHANGE_POINT_FRACTION,
        "initial_controlled_coefficient": 0.35,
        "warning": (
            "Synthetic coefficients are experimental settings, "
            "not estimated historical AAPL relationships."
        ),
        "runs": [],
    }

    for scenario in scenarios:
        for seed in SEEDS:
            generated, change_point = generate_scenario(
                reference, scenario, seed
            )

            filename = f"{scenario}_seed_{seed}.csv"

            generated.to_csv(
                OUTPUT / filename,
                index=False
            )

            metadata["runs"].append({
                "scenario": scenario,
                "seed": seed,
                "filename": filename,
                "rows": len(generated),
                "change_point": change_point,
            })

            print(
                f"Generated {filename} | "
                f"rows={len(generated)} | "
                f"change_point={change_point}"
            )

    with open(OUTPUT / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print("\nSTAGE 7A GENERATION COMPLETE")
    print("Scenarios:", len(scenarios))
    print("Seeds:", len(SEEDS))
    print("Total datasets:", len(scenarios) * len(SEEDS))
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
