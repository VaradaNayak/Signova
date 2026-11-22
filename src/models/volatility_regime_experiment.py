from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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

REDUCED_FEATURES = [
    f for f in FEATURES if f != "Volume_Change"
]

INITIAL_TRAIN = 1000
TEST_SIZE = 252
PURGE = 5
ALPHA = 10.0

df = pd.read_csv(DATA)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

if df[["Date", TARGET] + FEATURES].isna().any().any():
    raise ValueError("Missing values detected.")

if df["Date"].duplicated().any():
    raise ValueError("Duplicate dates detected.")

results = []
predictions_output = []

test_start = INITIAL_TRAIN + PURGE
fold = 1

while test_start + TEST_SIZE <= len(df):

    train_end = test_start - PURGE
    test_end = test_start + TEST_SIZE

    train = df.iloc[:train_end].copy()
    test = df.iloc[test_start:test_end].copy()

    # Volatility thresholds are estimated from training data only.
    low_threshold = train["Volatility_10"].quantile(0.33)
    high_threshold = train["Volatility_10"].quantile(0.67)

    test["Volatility_Regime"] = np.select(
        [
            test["Volatility_10"] <= low_threshold,
            test["Volatility_10"] <= high_threshold,
        ],
        [
            "Low",
            "Medium",
        ],
        default="High",
    )

    y_train = train[TARGET]
    y_test = test[TARGET]

    benchmark = np.full(len(test), y_train.mean())

    models = {
        "Mean_Benchmark": None,
        "Full_Ridge": FEATURES,
        "Ridge_Without_Volume_Change": REDUCED_FEATURES,
    }

    predictions_by_model = {}

    for model_name, features in models.items():

        if model_name == "Mean_Benchmark":
            predictions = benchmark
        else:
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=ALPHA)),
            ])

            model.fit(train[features], y_train)
            predictions = model.predict(test[features])

        predictions_by_model[model_name] = predictions

        test_errors = np.abs(y_test.to_numpy() - predictions)

        for regime in ["Low", "Medium", "High"]:

            mask = test["Volatility_Regime"].to_numpy() == regime

            if mask.sum() == 0:
                continue

            regime_actual = y_test.to_numpy()[mask]
            regime_predictions = predictions[mask]
            regime_errors = test_errors[mask]

            results.append({
                "Fold": fold,
                "Model": model_name,
                "Volatility_Regime": regime,
                "Observations": int(mask.sum()),
                "Mean_MAE": regime_errors.mean(),
                "Mean_RMSE": np.sqrt(
                    np.mean(
                        (regime_actual - regime_predictions) ** 2
                    )
                ),
            })

        for date, actual, predicted, regime in zip(
            test["Date"],
            y_test,
            predictions,
            test["Volatility_Regime"],
        ):
            predictions_output.append({
                "Fold": fold,
                "Model": model_name,
                "Date": date,
                "Volatility_Regime": regime,
                "Actual": actual,
                "Predicted": predicted,
                "Absolute_Error": abs(actual - predicted),
            })

    print(f"Completed fold {fold}")

    fold += 1
    test_start = test_end

results_df = pd.DataFrame(results)
predictions_df = pd.DataFrame(predictions_output)

summary = (
    results_df.groupby(["Model", "Volatility_Regime"])
    .agg(
        Mean_MAE=("Mean_MAE", "mean"),
        Mean_RMSE=("Mean_RMSE", "mean"),
        Total_Observations=("Observations", "sum"),
        Folds=("Fold", "nunique"),
    )
    .reset_index()
)

results_df.to_csv(
    OUT / "volatility_regime_folds.csv",
    index=False
)

predictions_df.to_csv(
    OUT / "volatility_regime_predictions.csv",
    index=False
)

summary.to_csv(
    OUT / "volatility_regime_summary.csv",
    index=False
)

print("\nVOLATILITY REGIME SUMMARY")
print(summary.to_string(index=False))
print("\nResults saved:", OUT)