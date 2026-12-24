from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data" / "expanded_processed" / "AAPL_features.csv"
)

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


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
    }


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["Date"]
    )

    df = df.sort_values("Date").reset_index(drop=True)

    if df["Date"].duplicated().any():
        raise ValueError("Duplicate dates detected.")

    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Missing values detected.")

    fold_results = []
    prediction_results = []
    regime_results = []

    fold = 0

    test_start = INITIAL_TRAIN_SIZE + PURGE_GAP

    while test_start < len(df):

        fold += 1

        train_end = test_start - PURGE_GAP

        test_end = min(
            test_start + TEST_SIZE,
            len(df)
        )

        train = df.iloc[:train_end]
        test = df.iloc[test_start:test_end]

        X_train = train[FEATURES]
        y_train = train[TARGET]

        X_test = test[FEATURES]
        y_test = test[TARGET]

        # Fit Ridge using training data only.
        model = make_model()
        model.fit(X_train, y_train)

        ridge_predictions = model.predict(X_test)

        # Training-period mean benchmark.
        benchmark_predictions = np.full(
            len(test),
            y_train.mean()
        )

        # Determine volatility thresholds from training data only.
        low_threshold = train["Volatility_10"].quantile(0.33)
        high_threshold = train["Volatility_10"].quantile(0.67)

        regimes = np.where(
            test["Volatility_10"] <= low_threshold,
            "Low",
            np.where(
                test["Volatility_10"] <= high_threshold,
                "Medium",
                "High"
            )
        )

        # Switching strategy.
        switch_predictions = np.where(
            regimes == "High",
            benchmark_predictions,
            ridge_predictions
        )

        models = {
            "Full_Ridge": ridge_predictions,
            "Mean_Benchmark": benchmark_predictions,
            "Volatility_Aware_Switch": switch_predictions,
        }

        # Overall fold performance.
        for model_name, predictions in models.items():

            result = calculate_metrics(
                y_test,
                predictions
            )

            fold_results.append({
                "Fold": fold,
                "Model": model_name,
                "Train_End": train["Date"].iloc[-1],
                "Test_Start": test["Date"].iloc[0],
                "Test_End": test["Date"].iloc[-1],
                **result,
            })

            for date, actual, predicted, regime in zip(
                test["Date"],
                y_test,
                predictions,
                regimes
            ):

                prediction_results.append({
                    "Fold": fold,
                    "Model": model_name,
                    "Date": date,
                    "Actual": actual,
                    "Predicted": predicted,
                    "Volatility_Regime": regime,
                })

        # Compare all three approaches inside each volatility regime.
        for regime in ["Low", "Medium", "High"]:

            mask = regimes == regime

            if mask.sum() == 0:
                continue

            actual_regime = y_test.to_numpy()[mask]

            for model_name, predictions in models.items():

                predicted_regime = predictions[mask]

                result = calculate_metrics(
                    actual_regime,
                    predicted_regime
                )

                regime_results.append({
                    "Fold": fold,
                    "Regime": regime,
                    "Model": model_name,
                    "Observations": int(mask.sum()),
                    **result,
                })

        test_start += TEST_SIZE

    folds = pd.DataFrame(fold_results)
    predictions = pd.DataFrame(prediction_results)
    regimes = pd.DataFrame(regime_results)

    # Average performance across folds.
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

    # Compare switching strategy against benchmark in each fold.
    comparison = folds.pivot(
        index="Fold",
        columns="Model",
        values="MAE"
    ).reset_index()

    comparison["Switch_MAE_Improvement"] = (
        comparison["Mean_Benchmark"]
        - comparison["Volatility_Aware_Switch"]
    )

    comparison["Switch_Beats_Benchmark"] = (
        comparison["Switch_MAE_Improvement"] > 0
    )

    # Save outputs separately.
    folds.to_csv(
        OUTPUT_DIR / "volatility_switch_validation_folds.csv",
        index=False
    )

    predictions.to_csv(
        OUTPUT_DIR / "volatility_switch_validation_predictions.csv",
        index=False
    )

    regimes.to_csv(
        OUTPUT_DIR / "volatility_switch_validation_regimes.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "volatility_switch_validation_summary.csv",
        index=False
    )

    comparison.to_csv(
        OUTPUT_DIR / "volatility_switch_fold_comparison.csv",
        index=False
    )

    print("\nVOLATILITY SWITCH VALIDATION")
    print("\nOverall performance:")
    print(summary.to_string(index=False))

    print("\nFold-by-fold benchmark comparison:")
    print(comparison.to_string(index=False))

    wins = comparison["Switch_Beats_Benchmark"].sum()

    print(
        f"\nSwitching strategy beat benchmark "
        f"in {wins}/{len(comparison)} folds."
    )

    print("\nPerformance by volatility regime:")

    regime_summary = (
        regimes.groupby(["Model", "Regime"])
        .agg(
            Mean_MAE=("MAE", "mean"),
            Mean_RMSE=("RMSE", "mean"),
            Observations=("Observations", "sum"),
        )
        .reset_index()
    )

    print(regime_summary.to_string(index=False))

    print("\nAll results saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()