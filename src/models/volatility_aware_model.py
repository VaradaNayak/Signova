from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"
OUTPUT_DIR = ROOT / "results" / "research"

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
ALPHA = 10


def make_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=ALPHA)),
    ])


def metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    if df["Date"].duplicated().any():
        raise ValueError("Duplicate dates detected.")

    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Missing values detected.")

    fold_rows = []
    prediction_rows = []

    fold = 0
    test_start = INITIAL_TRAIN_SIZE + PURGE_GAP

    while test_start < len(df):
        fold += 1

        train_end = test_start - PURGE_GAP
        test_end = min(test_start + TEST_SIZE, len(df))

        train = df.iloc[:train_end]
        test = df.iloc[test_start:test_end]

        X_train = train[FEATURES]
        y_train = train[TARGET]

        X_test = test[FEATURES]
        y_test = test[TARGET]

        model = make_model()
        model.fit(X_train, y_train)

        ridge_predictions = model.predict(X_test)

        benchmark_predictions = np.full(
            len(test), y_train.mean()
        )

        # Volatility thresholds are calculated from training data only.
        low_threshold = train["Volatility_10"].quantile(0.33)
        high_threshold = train["Volatility_10"].quantile(0.67)

        regimes = np.where(
            test["Volatility_10"] <= low_threshold,
            "Low",
            np.where(
                test["Volatility_10"] <= high_threshold,
                "Medium",
                "High",
            ),
        )

        # Exploratory switching rule:
        # Ridge for low/medium volatility, benchmark for high volatility.
        switching_predictions = np.where(
            regimes == "High",
            benchmark_predictions,
            ridge_predictions,
        )

        model_predictions = {
            "Full_Ridge": ridge_predictions,
            "Mean_Benchmark": benchmark_predictions,
            "Volatility_Aware_Switch": switching_predictions,
        }

        for model_name, predictions in model_predictions.items():
            result = metrics(y_test, predictions)

            fold_rows.append({
                "Fold": fold,
                "Model": model_name,
                "Train_End": train["Date"].iloc[-1],
                "Test_Start": test["Date"].iloc[0],
                "Test_End": test["Date"].iloc[-1],
                **result,
            })

            for date, actual, predicted, regime in zip(
                test["Date"], y_test, predictions, regimes
            ):
                prediction_rows.append({
                    "Fold": fold,
                    "Model": model_name,
                    "Date": date,
                    "Actual": actual,
                    "Predicted": predicted,
                    "Volatility_Regime": regime,
                })

        test_start += TEST_SIZE

    folds = pd.DataFrame(fold_rows)
    predictions = pd.DataFrame(prediction_rows)

    summary = (
        folds.groupby("Model")
        .agg(
            Mean_MAE=("MAE", "mean"),
            Mean_RMSE=("RMSE", "mean"),
            Mean_R2=("R2", "mean"),
            MAE_Std=("MAE", "std"),
            Folds=("Fold", "nunique"),
        )
        .reset_index()
    )

    folds.to_csv(
        OUTPUT_DIR / "volatility_aware_folds.csv", index=False
    )
    predictions.to_csv(
        OUTPUT_DIR / "volatility_aware_predictions.csv", index=False
    )
    summary.to_csv(
        OUTPUT_DIR / "volatility_aware_summary.csv", index=False
    )

    print("\nVOLATILITY-AWARE MODEL")
    print(summary.to_string(index=False))
    print("\nResults saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()