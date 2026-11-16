import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ---------------------------------------
# PROJECT PATHS
# ---------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    ROOT / "data" /
    "expanded_processed" /
    "AAPL_features.csv"
)

RESULTS_DIR = ROOT / "results" / "research"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------
# CONFIGURATION
# ---------------------------------------

FEATURES = [
    "Daily_Return",
    "Momentum_5",
    "Volatility_10",
    "Price_to_MA10",
    "Volume_Change"
]

TARGET = "Future_Return_5"

TEST_SIZE = 0.20
PURGE_GAP = 5


# ---------------------------------------
# LOAD DATA
# ---------------------------------------

df = pd.read_csv(DATA_FILE)

df["Date"] = pd.to_datetime(df["Date"])

df = (
    df.sort_values("Date")
    .reset_index(drop=True)
)

assert not df[FEATURES + [TARGET]].isna().any().any()

print("SIGNOVA RESEARCH BASELINE")
print("=" * 50)

print("Observations:", len(df))
print("Start date:", df["Date"].min())
print("End date:", df["Date"].max())


# ---------------------------------------
# CHRONOLOGICAL SPLIT
# ---------------------------------------

split_index = int(len(df) * (1 - TEST_SIZE))

train_end = split_index - PURGE_GAP

X_train = df[FEATURES].iloc[:train_end]
y_train = df[TARGET].iloc[:train_end]

X_test = df[FEATURES].iloc[split_index:]
y_test = df[TARGET].iloc[split_index:]

print("\nTraining observations:", len(X_train))
print("Purged observations:", PURGE_GAP)
print("Testing observations:", len(X_test))


# ---------------------------------------
# BASELINE COMPARISON
# ---------------------------------------

models = {

    "Mean_Benchmark": DummyRegressor(
        strategy="mean"
    ),

    "Random_Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
}


results = []

prediction_records = pd.DataFrame({
    "Date": df["Date"].iloc[split_index:].values,
    "Actual_Return": y_test.values
})


# ---------------------------------------
# TRAIN AND EVALUATE
# ---------------------------------------

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test, predictions
        )
    )

    r2 = r2_score(
        y_test, predictions
    )

    results.append({

        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2

    })

    prediction_records[
        name + "_Prediction"
    ] = predictions

    print("\nModel:", name)
    print("MAE:", round(mae, 6))
    print("RMSE:", round(rmse, 6))
    print("R2:", round(r2, 6))


# ---------------------------------------
# SAVE RESULTS
# ---------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_DIR / "baseline_comparison.csv",
    index=False
)

prediction_records.to_csv(
    RESULTS_DIR / "baseline_predictions.csv",
    index=False
)

print("\nResearch baseline completed!")
print("Results saved in:", RESULTS_DIR)