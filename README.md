# SIGNOVA

### Early Detection of Failure in Machine Learning-Based Stock Selection Under Changing Predictor–Return Relationships

SIGNOVA is a research-oriented application designed to study how changes in relationships between financial predictors and future stock returns can affect the reliability of machine learning models.

By combining predictive performance monitoring, relationship analysis and controlled experiments, SIGNOVA explores early-warning mechanisms for identifying potential model degradation. The platform integrates a Python-based backend with an Android application for interactive research and result visualisation.

## Key Features

- **Machine Learning Models:** Ridge Regression, Random Forest and Gradient Boosting.
- **Relationship Monitoring:** Tracks changes in predictor–return relationships.
- **Performance Monitoring:** Evaluates model performance using rolling Mean Absolute Error (MAE).
- **Early Warning System:** Combines relationship and performance alerts to identify potential model degradation.
- **Controlled Experiments:** Evaluates model behaviour across five different scenarios.
- **Model Comparison:** Analyses model performance across datasets and scenarios.
- **False Alarm Analysis:** Studies unnecessary alerts under stable and nuisance conditions.
- **Experiment Management:** Supports experiment execution, result storage and history tracking.
- **Android Dashboard:** Provides an interactive interface for exploring research findings and monitoring results.

## Research Methodology

SIGNOVA investigates three monitoring strategies:

1. **Relationship Monitoring** – Identifies changes in the relationship between predictors and future returns.
2. **Performance Monitoring** – Tracks deterioration in predictive accuracy.
3. **Combined Monitoring** – Integrates both approaches for early-warning detection.

The research uses five controlled scenarios:

| Scenario | Description |
|---|---|
| C0 – Stable | Relationship remains unchanged. |
| C1 – Gradual Weakening | Predictor influence gradually decreases. |
| C2 – Disappearance | Predictor influence disappears. |
| C3 – Reversal | Predictor influence changes direction. |
| C4 – Nuisance Variation | Predictor distribution changes without a structural relationship change. |

The controlled benchmark includes 25 datasets, three machine learning models and five financial predictors, with `Future_Return_5` as the prediction target.

## Technology Stack

| Component | Technologies |
|---|---|
| Backend | Python, FastAPI |
| Android | Kotlin, Jetpack Compose |
| API Communication | Retrofit, Gson |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Database | SQLite |
| Data Sources | Yahoo Finance, Alpha Vantage |

## System Architecture

```mermaid
flowchart TD
    A[Historical Financial Data] --> B[Python Research Pipeline]
    B --> C[Feature Engineering & ML Models]
    C --> D[Relationship & Performance Monitoring]
    D --> E[Controlled Experiments]
    E --> F[Research Results]
    F --> G[FastAPI Backend]
    G --> H[Android Application]
    H --> I[Research Dashboard & Visualisation]
```

## Project Structure

```text
SIGNOVA/
│
├── android/                 # Android application
├── backend/                 # FastAPI backend and API routes
├── src/
│   ├── data/                # Data processing
│   ├── features/            # Feature engineering
│   ├── models/              # Machine learning models
│   ├── monitoring/          # Monitoring algorithms
│   └── controlled_experiments/
│                            # Research experiments
├── data/                    # Financial datasets
├── results/                 # Research and experiment results
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10 or newer
- Android Studio
- Android SDK and emulator

### 1. Clone the Repository

```bash
git clone <repository-url>
cd SIGNOVA
```

### 2. Set Up the Backend

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the Backend

```bash
python -m backend.run
```

The FastAPI backend runs on port `5000`.

### 4. Run the Android Application

Open the `android` folder in Android Studio, configure an emulator and run the application.

The default emulator API address is:

```text
http://10.0.2.2:5000/
```

## Testing

Run backend tests:

```bash
python -m unittest discover -s backend/tests -v
```

Run Android tests from the `android` directory:

```bash
.\gradlew.bat testDebugUnitTest
```

## Project Scope

SIGNOVA focuses on controlled research and historical financial datasets to investigate machine learning model reliability under changing predictor–return relationships.

It is a research and decision-support application, not an automated trading platform or investment recommendation system. Real-time market monitoring and production trading functionality are outside its current scope.

---

**SIGNOVA**