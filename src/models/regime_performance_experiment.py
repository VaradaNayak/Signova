from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"
OUT = ROOT / "results" / "research"
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "Future_Return_5"

FEATURES = [
    "Daily_Return",
    "Momentum_5",
    "Volatility_10",
    "Price_to_MA10",
    "Volume_Change",
]

CONFIGS = {
    "Full_Ridge": FEATURES,
    "Ridge_Without_Volume_Change": [
        f for f in FEATURES if f != "Volume_Change"
    ],
}

INITIAL_TRAIN = 1000
TEST_SIZE = 252
PURGE = 5
ALPHA = 10.0

df = pd.read_csv(DATA)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

required = ["Date", TARGET] + FEATURES
if df[required].isna().any().any():
    raise ValueError("Missing values detected.")

if df["Date"].duplicated().any():
    raise ValueError("Duplicate dates detected.")

fold_results = []
prediction_results = []

test_start = INITIAL_TRAIN + PURGE
fold = 1

while test_start + TEST_SIZE <= len(df):

    train_end = test_start - PURGE
    test_end = test_start + TEST_SIZE

    train = df.iloc[:train_end]
    test = df.iloc[test_start:test_end]

    y_train = train[TARGET]
    y_test = test[TARGET]

    benchmark = np.full(len(test), y_train.mean())

    models = {
        "Mean_Benchmark": None,
        **CONFIGS,
    }

    for name, features in models.items():

        if name == "Mean_Benchmark":
            predictions = benchmark
        else:
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=ALPHA)),
            ])

            model.fit(train[features], y_train)
            predictions = model.predict(test[features])

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        fold_results.append({
            "Fold": fold,
            "Model": name,
            "Train_End_Date": train["Date"].max(),
            "Test_Start_Date": test["Date"].min(),
            "Test_End_Date": test["Date"].max(),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })

        for date, actual, predicted in zip(
            test["Date"], y_test, predictions
        ):
            prediction_results.append({
                "Fold": fold,
                "Model": name,
                "Date": date,
                "Actual": actual,
                "Predicted": predicted,
                "Absolute_Error": abs(actual - predicted),
            })

    print(f"Completed fold {fold}")

    fold += 1
    test_start = test_end

fold_df = pd.DataFrame(fold_results)
pred_df = pd.DataFrame(prediction_results)

summary = (
    fold_df.groupby("Model")
    .agg(
        Mean_MAE=("MAE", "mean"),
        Mean_RMSE=("RMSE", "mean"),
        Mean_R2=("R2", "mean"),
        MAE_Std=("MAE", "std"),
        Folds=("Fold", "count"),
    )
    .reset_index()
)

benchmark_mae = summary.loc[
    summary["Model"] == "Mean_Benchmark", "Mean_MAE"
].iloc[0]

summary["Improvement_vs_Benchmark_%"] = (
    (benchmark_mae - summary["Mean_MAE"]) / benchmark_mae * 100
)

fold_df.to_csv(OUT / "regime_performance_folds.csv", index=False)
pred_df.to_csv(OUT / "regime_performance_predictions.csv", index=False)
summary.to_csv(OUT / "regime_performance_summary.csv", index=False)

print("\nREGIME PERFORMANCE SUMMARY")
print(summary.to_string(index=False))
print("\nResults saved:", OUT)