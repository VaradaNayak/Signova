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

BASE_FEATURES = [
    "Daily_Return",
    "Momentum_5",
    "Volatility_10",
    "Price_to_MA10",
    "Volume_Change",
]

INTERACTIONS = {
    "Momentum_x_Volatility":
        ("Momentum_5", "Volatility_10"),
    "DailyReturn_x_Volatility":
        ("Daily_Return", "Volatility_10"),
    "Momentum_x_PriceToMA":
        ("Momentum_5", "Price_to_MA10"),
}

INITIAL_TRAIN_SIZE = 1000
TEST_SIZE = 252
PURGE_GAP = 5
ALPHA = 10


def make_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=ALPHA)),
    ])


def calculate_metrics(actual, predicted):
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

    required = BASE_FEATURES + [TARGET]
    if df[required].isna().any().any():
        raise ValueError("Missing values detected in required columns.")

    df["Date"] = pd.to_datetime(df["Date"])

    for name, (first, second) in INTERACTIONS.items():
        df[name] = df[first] * df[second]

    experiments = {
        "Full_Ridge": BASE_FEATURES,
        "Ridge_With_Interactions": BASE_FEATURES + list(INTERACTIONS.keys()),
    }

    fold_rows = []
    prediction_rows = []

    n = len(df)
    fold = 0
    test_start = INITIAL_TRAIN_SIZE + PURGE_GAP

    while test_start < n:
        fold += 1

        train_end = test_start - PURGE_GAP
        test_end = min(test_start + TEST_SIZE, n)

        train = df.iloc[:train_end]
        test = df.iloc[test_start:test_end]

        X_train_base = train[BASE_FEATURES]
        y_train = train[TARGET]

        X_test_base = test[BASE_FEATURES]
        y_test = test[TARGET]

        # Benchmark uses the training-period mean only.
        benchmark_prediction = np.full(
            len(test), y_train.mean()
        )

        for experiment, features in experiments.items():
            model = make_model()

            model.fit(train[features], y_train)
            predictions = model.predict(test[features])

            metrics = calculate_metrics(y_test, predictions)

            fold_rows.append({
                "Fold": fold,
                "Experiment": experiment,
                "Train_End": train["Date"].iloc[-1],
                "Test_Start": test["Date"].iloc[0],
                "Test_End": test["Date"].iloc[-1],
                **metrics,
            })

            for date, actual, predicted in zip(
                test["Date"], y_test, predictions
            ):
                prediction_rows.append({
                    "Fold": fold,
                    "Experiment": experiment,
                    "Date": date,
                    "Actual": actual,
                    "Predicted": predicted,
                })

        benchmark_metrics = calculate_metrics(
            y_test, benchmark_prediction
        )

        fold_rows.append({
            "Fold": fold,
            "Experiment": "Mean_Benchmark",
            "Train_End": train["Date"].iloc[-1],
            "Test_Start": test["Date"].iloc[0],
            "Test_End": test["Date"].iloc[-1],
            **benchmark_metrics,
        })

        for date, actual, predicted in zip(
            test["Date"], y_test, benchmark_prediction
        ):
            prediction_rows.append({
                "Fold": fold,
                "Experiment": "Mean_Benchmark",
                "Date": date,
                "Actual": actual,
                "Predicted": predicted,
            })

        test_start += TEST_SIZE

    folds = pd.DataFrame(fold_rows)
    predictions = pd.DataFrame(prediction_rows)

    summary = (
        folds.groupby("Experiment")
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
        OUTPUT_DIR / "feature_interaction_folds.csv", index=False
    )
    predictions.to_csv(
        OUTPUT_DIR / "feature_interaction_predictions.csv", index=False
    )
    summary.to_csv(
        OUTPUT_DIR / "feature_interaction_summary.csv", index=False
    )

    print("\nFEATURE INTERACTION EXPERIMENT")
    print(summary.to_string(index=False))
    print("\nResults saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()