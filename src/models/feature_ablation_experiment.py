from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "expanded_processed"
    / "AAPL_features.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "research"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Future_Return_5"

FEATURES = [
    "Daily_Return",
    "Momentum_5",
    "Volatility_10",
    "Price_to_MA10",
    "Volume_Change",
]

INITIAL_TRAIN_SIZE = 1000
TEST_SIZE = 252
PURGE_GAP = 5

RIDGE_ALPHA = 10.0


# --------------------------------------------------
# 2. DEFINE FEATURE EXPERIMENTS
# --------------------------------------------------

EXPERIMENTS = {
    "All_Features": FEATURES,
    "Without_Daily_Return": [
        f for f in FEATURES if f != "Daily_Return"
    ],
    "Without_Momentum_5": [
        f for f in FEATURES if f != "Momentum_5"
    ],
    "Without_Volatility_10": [
        f for f in FEATURES if f != "Volatility_10"
    ],
    "Without_Price_to_MA10": [
        f for f in FEATURES if f != "Price_to_MA10"
    ],
    "Without_Volume_Change": [
        f for f in FEATURES if f != "Volume_Change"
    ],
}


# --------------------------------------------------
# 3. LOAD AND VALIDATE DATA
# --------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

required_columns = ["Date", TARGET] + FEATURES

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df[required_columns].isnull().any().any():
    raise ValueError(
        "Missing values detected. Check the dataset before continuing."
    )

if df["Date"].duplicated().any():
    raise ValueError("Duplicate dates detected.")

if not df["Date"].is_monotonic_increasing:
    raise ValueError("Dates are not chronologically sorted.")

print(f"Dataset rows: {len(df)}")
print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")


# --------------------------------------------------
# 4. CREATE WALK-FORWARD VALIDATION FOLDS
# --------------------------------------------------

folds = []

test_start = INITIAL_TRAIN_SIZE + PURGE_GAP
fold_number = 1

while test_start + TEST_SIZE <= len(df):

    train_end = test_start - PURGE_GAP
    test_end = test_start + TEST_SIZE

    folds.append({
        "Fold": fold_number,
        "Train_Start": 0,
        "Train_End": train_end,
        "Test_Start": test_start,
        "Test_End": test_end,
    })

    fold_number += 1
    test_start = test_end

if not folds:
    raise ValueError("No validation folds could be created.")

print(f"\nValidation folds: {len(folds)}")


# --------------------------------------------------
# 5. RUN FEATURE ABLATION EXPERIMENTS
# --------------------------------------------------

fold_results = []
prediction_results = []

for fold in folds:

    fold_id = fold["Fold"]

    train_df = df.iloc[
        fold["Train_Start"]:fold["Train_End"]
    ].copy()

    test_df = df.iloc[
        fold["Test_Start"]:fold["Test_End"]
    ].copy()

    X_test_dates = test_df["Date"].values
    y_train = train_df[TARGET]
    y_test = test_df[TARGET]

    # Mean benchmark: predicts the training target mean.
    benchmark_prediction = np.full(
        len(y_test),
        y_train.mean()
    )

    benchmark_mae = mean_absolute_error(
        y_test,
        benchmark_prediction
    )

    benchmark_rmse = np.sqrt(
        mean_squared_error(y_test, benchmark_prediction)
    )

    benchmark_r2 = r2_score(
        y_test,
        benchmark_prediction
    )

    fold_results.append({
        "Fold": fold_id,
        "Experiment": "Mean_Benchmark",
        "Features": "None",
        "Train_End_Date": train_df["Date"].max(),
        "Test_Start_Date": test_df["Date"].min(),
        "Test_End_Date": test_df["Date"].max(),
        "MAE": benchmark_mae,
        "RMSE": benchmark_rmse,
        "R2": benchmark_r2,
    })

    for experiment_name, selected_features in EXPERIMENTS.items():

        X_train = train_df[selected_features]
        X_test = test_df[selected_features]

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=RIDGE_ALPHA)),
        ])

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(
            y_test,
            predictions
        )

        fold_results.append({
            "Fold": fold_id,
            "Experiment": experiment_name,
            "Features": ", ".join(selected_features),
            "Train_End_Date": train_df["Date"].max(),
            "Test_Start_Date": test_df["Date"].min(),
            "Test_End_Date": test_df["Date"].max(),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })

        for date, actual, predicted in zip(
            X_test_dates,
            y_test,
            predictions
        ):
            prediction_results.append({
                "Fold": fold_id,
                "Experiment": experiment_name,
                "Date": date,
                "Actual": actual,
                "Predicted": predicted,
                "Absolute_Error": abs(actual - predicted),
            })

    print(f"Completed fold {fold_id}")


# --------------------------------------------------
# 6. CREATE RESULTS TABLES
# --------------------------------------------------

fold_results_df = pd.DataFrame(fold_results)
predictions_df = pd.DataFrame(prediction_results)

summary_df = (
    fold_results_df
    .groupby("Experiment")
    .agg(
        Mean_MAE=("MAE", "mean"),
        Mean_RMSE=("RMSE", "mean"),
        Mean_R2=("R2", "mean"),
        MAE_Std=("MAE", "std"),
        Number_of_Folds=("Fold", "count"),
    )
    .reset_index()
)

benchmark_mae = summary_df.loc[
    summary_df["Experiment"] == "Mean_Benchmark",
    "Mean_MAE"
].iloc[0]

summary_df["MAE_Improvement_vs_Benchmark_%"] = (
    (benchmark_mae - summary_df["Mean_MAE"])
    / benchmark_mae
) * 100

all_features_mae = summary_df.loc[
    summary_df["Experiment"] == "All_Features",
    "Mean_MAE"
].iloc[0]

summary_df["MAE_Improvement_vs_All_Features_%"] = (
    (all_features_mae - summary_df["Mean_MAE"])
    / all_features_mae
) * 100

summary_df = summary_df.sort_values(
    "Mean_MAE"
).reset_index(drop=True)


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

fold_results_df.to_csv(
    OUTPUT_DIR / "feature_ablation_folds.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT_DIR / "feature_ablation_predictions.csv",
    index=False
)

summary_df.to_csv(
    OUTPUT_DIR / "feature_ablation_summary.csv",
    index=False
)


# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 70)
print("FEATURE ABLATION SUMMARY")
print("=" * 70)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nResults saved in:")
print(OUTPUT_DIR)

print("\nFeature ablation experiment completed.")