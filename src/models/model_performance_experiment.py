import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# SIGNOVA MODEL PERFORMANCE EXPERIMENT
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"
RESULTS_DIR = ROOT / "results" / "research"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# CONFIGURATION
# ==========================================

FEATURES = [
    "Daily_Return",
    "Momentum_5",
    "Volatility_10",
    "Price_to_MA10",
    "Volume_Change"
]

TARGET = "Future_Return_5"

INITIAL_TRAIN_SIZE = 1000
TEST_SIZE = 252
PURGE_GAP = 5


# ==========================================
# LOAD AND VALIDATE DATA
# ==========================================

df = pd.read_csv(DATA_FILE)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

if df[FEATURES + [TARGET]].isna().any().any():
    raise ValueError("Missing values found in dataset.")

if not df["Date"].is_monotonic_increasing:
    raise ValueError("Dataset is not chronologically sorted.")

if df["Date"].duplicated().any():
    raise ValueError("Duplicate dates detected.")

print("\nSIGNOVA MODEL PERFORMANCE EXPERIMENT")
print("=" * 55)
print("Observations:", len(df))
print("Date range:", df["Date"].min(), "to", df["Date"].max())


# ==========================================
# MODEL DEFINITIONS
# ==========================================

def build_models():

    return {
        "Mean_Benchmark": DummyRegressor(
            strategy="mean"
        ),

        "Ridge": make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0)
        ),

        "Random_Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        ),

        "Extra_Trees": ExtraTreesRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient_Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.03,
            max_depth=2,
            min_samples_leaf=5,
            loss="huber",
            random_state=42
        )
    }


# ==========================================
# EXPANDING-WINDOW VALIDATION
# ==========================================

results = []
prediction_records = []

fold = 0
test_start = INITIAL_TRAIN_SIZE + PURGE_GAP

while test_start + TEST_SIZE <= len(df):

    fold += 1

    train_end = test_start - PURGE_GAP
    test_end = test_start + TEST_SIZE

    X_train = df[FEATURES].iloc[:train_end]
    y_train = df[TARGET].iloc[:train_end]

    X_test = df[FEATURES].iloc[test_start:test_end]
    y_test = df[TARGET].iloc[test_start:test_end]

    dates = df["Date"].iloc[test_start:test_end]

    print(f"\nFOLD {fold}")
    print("Training observations:", len(X_train))
    print("Testing observations:", len(X_test))
    print("Test period:", dates.min().date(), "to", dates.max().date())

    for name, model in build_models().items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        results.append({
            "Fold": fold,
            "Model": name,
            "Train_Size": len(X_train),
            "Test_Size": len(X_test),
            "Test_Start": dates.min(),
            "Test_End": dates.max(),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        for date, actual, predicted in zip(
            dates, y_test, predictions
        ):
            prediction_records.append({
                "Fold": fold,
                "Date": date,
                "Model": name,
                "Actual_Return": actual,
                "Predicted_Return": predicted
            })

        print(
            f"{name}: MAE={mae:.6f}, "
            f"RMSE={rmse:.6f}, R2={r2:.6f}"
        )

    test_start = test_end


# ==========================================
# SAVE RESULTS
# ==========================================

if not results:
    raise RuntimeError("No validation folds generated.")

results_df = pd.DataFrame(results)

predictions_df = pd.DataFrame(prediction_records)

results_df.to_csv(
    RESULTS_DIR / "model_performance_folds.csv",
    index=False
)

predictions_df.to_csv(
    RESULTS_DIR / "model_performance_predictions.csv",
    index=False
)


# ==========================================
# MODEL SUMMARY
# ==========================================

summary = (
    results_df
    .groupby("Model")
    .agg(
        Mean_MAE=("MAE", "mean"),
        Mean_RMSE=("RMSE", "mean"),
        Mean_R2=("R2", "mean"),
        MAE_Std=("MAE", "std"),
        Fold_Count=("Fold", "count")
    )
    .reset_index()
)

benchmark_mae = summary.loc[
    summary["Model"] == "Mean_Benchmark",
    "Mean_MAE"
].iloc[0]

summary["MAE_Improvement_vs_Benchmark_%"] = (
    (benchmark_mae - summary["Mean_MAE"])
    / benchmark_mae
) * 100

summary = summary.sort_values("Mean_MAE").reset_index(drop=True)

summary.to_csv(
    RESULTS_DIR / "model_performance_summary.csv",
    index=False
)


# ==========================================
# FINAL REPORT
# ==========================================

print("\n" + "=" * 65)
print("FINAL MODEL PERFORMANCE COMPARISON")
print("=" * 65)

print(summary.to_string(
    index=False,
    float_format=lambda x: f"{x:.6f}"
))

best_model = summary.iloc[0]

print("\nLowest average MAE:", best_model["Model"])

if best_model["Model"] == "Mean_Benchmark":
    print("No machine-learning model beat the benchmark.")
else:
    print(
        "MAE improvement over benchmark:",
        round(best_model["MAE_Improvement_vs_Benchmark_%"], 2),
        "%"
    )

print("\nResults saved in:", RESULTS_DIR)
print("Experiment completed successfully.")