import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------
# LOAD FEATURE DATA
# -------------------------------------------------

def load_feature_data(filename):
    """Load the dataset containing engineered features."""

    file_path = PROCESSED_DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)
    df["Date"] = pd.to_datetime(df["Date"])

    # Make absolutely sure the data is chronological
    df = df.sort_values("Date").reset_index(drop=True)

    return df


# -------------------------------------------------
# PREPARE FEATURES AND TARGET
# -------------------------------------------------

def prepare_data(df):
    """Separate predictor variables and prediction target."""

    feature_columns = [
        "Daily_Return",
        "Momentum_5",
        "Volatility_10",
        "Price_to_MA10",
        "Volume_Change"
    ]

    target_column = "Future_Return_5"

    X = df[feature_columns]
    y = df[target_column]

    return X, y, feature_columns


# -------------------------------------------------
# TIME-BASED TRAIN/TEST SPLIT
# -------------------------------------------------

def split_time_series(X, y, test_size=0.20):
    """
    Split data chronologically.

    Earlier observations → training
    Later observations   → testing
    """

    split_index = int(len(X) * (1 - test_size))

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    return X_train, X_test, y_train, y_test


# -------------------------------------------------
# TRAIN MODEL
# -------------------------------------------------

def train_model(X_train, y_train):
    """Train the baseline stock-return prediction model."""

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


# -------------------------------------------------
# EVALUATE MODEL
# -------------------------------------------------

def evaluate_model(model, X_test, y_test):
    """Evaluate model performance on unseen future data."""

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, predictions)

    print("\n" + "=" * 40)
    print("SIGNOVA BASELINE MODEL RESULTS")
    print("=" * 40)

    print(f"MAE  : {mae:.6f}")
    print(f"RMSE : {rmse:.6f}")
    print(f"R²   : {r2:.6f}")

    return predictions


# -------------------------------------------------
# RUN BASELINE MODEL
# -------------------------------------------------

if __name__ == "__main__":

    INPUT_FILE = "AAPL_features.csv"

    # 1. Load data
    df = load_feature_data(INPUT_FILE)

    print("SIGNOVA Baseline ML Model")
    print("=" * 40)
    print(f"Total observations: {len(df)}")

    # 2. Prepare features and target
    X, y, feature_columns = prepare_data(df)

    print(f"\nFeatures used: {feature_columns}")

    # 3. Time-based split
    X_train, X_test, y_train, y_test = split_time_series(X, y)

    print(f"\nTraining observations: {len(X_train)}")
    print(f"Testing observations: {len(X_test)}")

    # 4. Train
    model = train_model(X_train, y_train)

    print("\nBaseline model trained successfully!")

    # 5. Evaluate
    predictions = evaluate_model(model, X_test, y_test)

    print("\nSIGNOVA baseline modelling completed successfully!")