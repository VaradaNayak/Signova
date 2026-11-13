import pandas as pd
import numpy as np
from pathlib import Path


# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
SCENARIO_DATA_DIR = PROJECT_ROOT / "data" / "scenarios"

SCENARIO_DATA_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------
# LOAD ORIGINAL FEATURE DATA
# -------------------------------------------------

def load_feature_data(filename="AAPL_features.csv"):
    """Load the original feature dataset safely."""

    file_path = PROCESSED_DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"])

    return df.copy()


# -------------------------------------------------
# STANDARDIZE A FEATURE
# -------------------------------------------------

def standardize(series):
    """Standardize a feature for controlled experiments."""

    std = series.std()

    if std == 0:
        return pd.Series(
            np.zeros(len(series)),
            index=series.index
        )

    return (series - series.mean()) / std


# -------------------------------------------------
# CREATE CONTROLLED BASE TARGET
# -------------------------------------------------

def create_base_target(df, rng):
    """
    Create a controlled predictor-return relationship.

    This is used only for synthetic scenario datasets.
    The original AAPL data is never modified.
    """

    momentum = standardize(df["Momentum_5"])
    volatility = standardize(df["Volatility_10"])
    price_ma = standardize(df["Price_to_MA10"])

    noise = rng.normal(
        loc=0,
        scale=0.35,
        size=len(df)
    )

    return (
        0.015 * momentum
        - 0.010 * volatility
        + 0.008 * price_ma
        + 0.010 * noise
    )


# -------------------------------------------------
# SCENARIO 1: STABLE
# -------------------------------------------------

def create_stable_scenario(df):
    """
    Creates a controlled stable scenario where the
    predictor-return relationship remains consistent.
    """

    scenario_df = df.copy()

    rng = np.random.default_rng(42)

    scenario_df["Future_Return_5"] = create_base_target(
        scenario_df,
        rng
    )

    scenario_df["Scenario"] = "Stable"

    return scenario_df


# -------------------------------------------------
# SCENARIO 2: GRADUAL RELATIONSHIP SHIFT
# -------------------------------------------------

def create_gradual_shift_scenario(df):
    """
    Creates a scenario where the influence of volatility
    gradually changes during the second half.
    """

    scenario_df = df.copy()

    rng = np.random.default_rng(42)

    # Start from the same controlled baseline
    base_target = create_base_target(
        scenario_df,
        rng
    )

    n = len(scenario_df)
    start = n // 2

    volatility = standardize(
        scenario_df["Volatility_10"]
    )

    # Shift grows gradually from 0 to a moderate value
    shift_strength = np.linspace(
        0,
        0.030,
        n - start
    )

    shift = np.zeros(n)

    shift[start:] = (
        volatility.iloc[start:].to_numpy()
        * shift_strength
    )

    scenario_df["Future_Return_5"] = (
        base_target + shift
    )

    scenario_df["Scenario"] = "Gradual_Shift"

    return scenario_df


# -------------------------------------------------
# SCENARIO 3: STRONG RELATIONSHIP SHIFT
# -------------------------------------------------

def create_strong_shift_scenario(df):
    """
    Creates a clear predictor-return relationship change
    during the second half of the dataset.
    """

    scenario_df = df.copy()

    rng = np.random.default_rng(42)

    # Start from the same controlled baseline
    base_target = create_base_target(
        scenario_df,
        rng
    )

    n = len(scenario_df)
    start = n // 2

    volatility = standardize(
        scenario_df["Volatility_10"]
    )

    # Strong relationship change in the second half
    shift = np.zeros(n)

    shift[start:] = (
        volatility.iloc[start:].to_numpy()
        * 0.050
    )

    scenario_df["Future_Return_5"] = (
        base_target + shift
    )

    scenario_df["Scenario"] = "Strong_Shift"

    return scenario_df


# -------------------------------------------------
# SAVE SCENARIO
# -------------------------------------------------

def save_scenario(df, filename):
    """Save scenario data separately from real data."""

    output_path = SCENARIO_DATA_DIR / filename

    df.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")


# -------------------------------------------------
# RUN SCENARIO GENERATION
# -------------------------------------------------

if __name__ == "__main__":

    print("SIGNOVA Controlled Scenario Generator")
    print("=" * 50)

    original_df = load_feature_data()

    print(
        f"\nOriginal observations: {len(original_df)}"
    )

    stable_df = create_stable_scenario(original_df)
    gradual_df = create_gradual_shift_scenario(original_df)
    strong_df = create_strong_shift_scenario(original_df)

    save_scenario(
        stable_df,
        "stable_scenario.csv"
    )

    save_scenario(
        gradual_df,
        "gradual_shift_scenario.csv"
    )

    save_scenario(
        strong_df,
        "strong_shift_scenario.csv"
    )

    print("\nScenarios created successfully!")

    print(
        "\nIMPORTANT: Original AAPL feature data "
        "was not modified."
    )