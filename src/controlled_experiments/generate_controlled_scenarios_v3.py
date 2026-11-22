
from pathlib import Path
import json

import numpy as np
import pandas as pd


# --------------------------------------------------
# SIGNOVA STAGE 7A V2
# Controlled Predictor-Return Relationship Generator
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"
OUTPUT = ROOT / "results" / "controlled_experiments" / "stage7A_v3"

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
BETA_INITIAL = 0.35


def load_reference():
    data = pd.read_csv(SOURCE)

    required = FEATURES + [TARGET]

    if not all(c in data.columns for c in required):
        raise ValueError("Required columns missing.")

    data = data[required].replace([np.inf, -np.inf], np.nan)
    data = data.dropna().reset_index(drop=True)

    if len(data) < 1000:
        raise ValueError("Insufficient historical observations.")

    return data


def block_bootstrap_indices(n, block_size, rng):
    indices = []

    while len(indices) < n:
        start = int(rng.integers(0, n))
        block = [(start + j) % n for j in range(block_size)]
        indices.extend(block)

    return np.asarray(indices[:n])


def estimate_historical_residuals(reference):
    """
    Estimate residuals from a linear model using historical
    predictors. These residuals are used only for noise calibration.
    """

    X = reference[FEATURES].to_numpy(dtype=float)
    y = reference[TARGET].to_numpy(dtype=float)

    X_design = np.column_stack([np.ones(len(X)), X])

    coefficients, _, _, _ = np.linalg.lstsq(
        X_design, y, rcond=None
    )

    residuals = y - X_design @ coefficients

    residuals = residuals - residuals.mean()

    if residuals.std() == 0:
        raise ValueError("Historical residuals have zero variance.")

    return residuals


def generate_scenario(reference, residuals, scenario, seed):
    rng_features = np.random.default_rng(seed)
    rng_noise = np.random.default_rng(seed + 10000)

    n = len(reference)
    change_point = int(n * CHANGE_POINT_FRACTION)

    # Independently sample feature and noise blocks.
    feature_indices = block_bootstrap_indices(
        n, BLOCK_SIZE, rng_features
    )

    noise_indices = block_bootstrap_indices(
        n, BLOCK_SIZE, rng_noise
    )

    X = reference[FEATURES].to_numpy()[feature_indices].copy()

    means = reference[FEATURES].mean().to_numpy()
    stds = reference[FEATURES].std().to_numpy()
    stds = np.where(stds == 0, 1.0, stds)

    X = (X - means) / stds

    # Independent block-bootstrap sample of historical residuals.
    noise = residuals[noise_indices].copy()

    noise = noise - noise.mean()
    noise = noise / noise.std() * reference[TARGET].std()

    primary_idx = FEATURES.index(PRIMARY_FEATURE)

    coefficients = np.full(n, BETA_INITIAL, dtype=float)

    if scenario == "C1_gradual_weakening":
        end = min(change_point + WEAKENING_LENGTH, n)

        coefficients[change_point:end] = np.linspace(
            BETA_INITIAL, 0.0, end - change_point
        )

        coefficients[end:] = 0.0

    elif scenario == "C2_disappearance":
        coefficients[change_point:] = 0.0

    elif scenario == "C3_reversal":
        coefficients[change_point:] = -BETA_INITIAL

    elif scenario == "C4_nuisance_variation":
        # Change the marginal distribution of the predictor.
        # Keep its structural coefficient unchanged.
        X[change_point:, primary_idx] = (
            1.5 * X[change_point:, primary_idx] + 0.75
        )

    elif scenario != "C0_stable":
        raise ValueError(f"Unknown scenario: {scenario}")

    signal = (
    coefficients
    * X[:, primary_idx]
    * reference[TARGET].std()
)

    y = signal + noise

    output = pd.DataFrame(X, columns=FEATURES)

    output[TARGET] = y
    output["Injected_Signal"] = signal
    output["Injected_Noise"] = noise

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
    residuals = estimate_historical_residuals(reference)

    scenarios = [
        "C0_stable",
        "C1_gradual_weakening",
        "C2_disappearance",
        "C3_reversal",
        "C4_nuisance_variation",
    ]

    metadata = {
        "project": "SIGNOVA",
        "stage": "7A_v3",
"diagnostic_columns": [
    "Injected_Signal",
    "Injected_Noise"
],
        "source": str(SOURCE),
        "reference_rows": len(reference),
        "features": FEATURES,
        "target": TARGET,
        "primary_feature": PRIMARY_FEATURE,
        "block_size": BLOCK_SIZE,
        "seeds": SEEDS,
        "change_point_fraction": CHANGE_POINT_FRACTION,
        "initial_controlled_coefficient": BETA_INITIAL,
        "noise_method": (
            "Independent block bootstrap of residuals from "
            "historical multivariate linear regression"
        ),
        "warning": (
            "Synthetic coefficients are controlled experimental "
            "settings, not estimated historical AAPL relationships."
        ),
        "runs": [],
    }

    for scenario in scenarios:
        for seed in SEEDS:
            generated, change_point = generate_scenario(
                reference, residuals, scenario, seed
            )

            filename = f"{scenario}_seed_{seed}.csv"

            generated.to_csv(OUTPUT / filename, index=False)

            metadata["runs"].append({
                "scenario": scenario,
                "seed": seed,
                "filename": filename,
                "rows": len(generated),
                "change_point": change_point,
            })

            print(f"Generated {filename}")

    with open(OUTPUT / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)

    print("\nSTAGE 7A V2 GENERATION COMPLETE")
    print("Datasets:", len(scenarios) * len(SEEDS))
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
