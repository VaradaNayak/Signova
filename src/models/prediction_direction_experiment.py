from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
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

REDUCED_FEATURES = [
    "Daily_Return",
    "Momentum_5",
    "Volatility_10",
    "Price_to_MA10",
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


def direction_metrics(actual, predicted):
    # Positive = return > 0; Non-positive = return <= 0.
    actual_direction = (np.asarray(actual) > 0).astype(int)
    predicted_direction = (np.asarray(predicted) > 0).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual_direction,
        predicted_direction,
        labels=[0, 1],
    ).ravel()

    return {
        "Accuracy": accuracy_score(
            actual_direction, predicted_direction
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            actual_direction, predicted_direction
        ),
        "Positive_Precision": precision_score(
            actual_direction,
            predicted_direction,
            pos_label=1,
            zero_division=0,
        ),
        "Positive_Recall": recall_score(
            actual_direction,
            predicted_direction,
            pos_label=1,
            zero_division=0,
        ),
        "NonPositive_Precision": precision_score(
            actual_direction,
            predicted_direction,
            pos_label=0,
            zero_division=0,
        ),
        "NonPositive_Recall": recall_score(
            actual_direction,
            predicted_direction,
            pos_label=0,
            zero_division=0,
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    if df["Date"].duplicated().any():
        raise ValueError("Duplicate dates detected.")

    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Missing values detected.")

    experiments = {
        "Full_Ridge": FEATURES,
        "Ridge_Without_Volume_Change": REDUCED_FEATURES,
    }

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

        y_train = train[TARGET]
        y_test = test[TARGET]

        benchmark_predictions = np.full(
            len(test), y_train.mean()
        )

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

        predictions_by_model = {
            "Mean_Benchmark": benchmark_predictions,
        }

        for model_name, features in experiments.items():
            model = make_model()
            model.fit(train[features], y_train)
            predictions_by_model[model_name] = model.predict(
                test[features]
            )

        for model_name, predictions in predictions_by_model.items():
            overall = direction_metrics(y_test, predictions)

            fold_rows.append({
                "Fold": fold,
                "Model": model_name,
                "Regime": "All",
                "Observations": len(test),
                **overall,
            })

            for regime in ["Low", "Medium", "High"]:
                mask = regimes == regime

                if mask.sum() == 0:
                    continue

                regime_result = direction_metrics(
                    y_test.to_numpy()[mask],
                    predictions[mask],
                )

                fold_rows.append({
                    "Fold": fold,
                    "Model": model_name,
                    "Regime": regime,
                    "Observations": int(mask.sum()),
                    **regime_result,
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
                    "Actual_Direction": (
                        "Positive" if actual > 0 else "Non_Positive"
                    ),
                    "Predicted_Direction": (
                        "Positive" if predicted > 0 else "Non_Positive"
                    ),
                    "Volatility_Regime": regime,
                })

        test_start += TEST_SIZE

    folds = pd.DataFrame(fold_rows)
    predictions = pd.DataFrame(prediction_rows)

    summary = (
        folds.groupby(["Model", "Regime"])
        .agg(
            Mean_Accuracy=("Accuracy", "mean"),
            Mean_Balanced_Accuracy=("Balanced_Accuracy", "mean"),
            Mean_Positive_Precision=("Positive_Precision", "mean"),
            Mean_Positive_Recall=("Positive_Recall", "mean"),
            Observations=("Observations", "sum"),
            Folds=("Fold", "nunique"),
        )
        .reset_index()
    )

    folds.to_csv(
        OUTPUT_DIR / "prediction_direction_folds.csv", index=False
    )
    predictions.to_csv(
        OUTPUT_DIR / "prediction_direction_predictions.csv",
        index=False,
    )
    summary.to_csv(
        OUTPUT_DIR / "prediction_direction_summary.csv",
        index=False,
    )

    print("\nPREDICTION DIRECTION EXPERIMENT")
    print(summary.to_string(index=False))
    print("\nResults saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()