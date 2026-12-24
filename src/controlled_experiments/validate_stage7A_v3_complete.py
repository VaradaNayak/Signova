
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "results" / "controlled_experiments" / "stage7A_v3"
SOURCE = ROOT / "data" / "expanded_processed" / "AAPL_features.csv"

FEATURES = [
    "Daily_Return",
    "Momentum_5",
    "Volatility_10",
    "Price_to_MA10",
    "Volume_Change",
]

TARGET = "Future_Return_5"
PRIMARY = "Momentum_5"

SCENARIOS = [
    "C0_stable",
    "C1_gradual_weakening",
    "C2_disappearance",
    "C3_reversal",
    "C4_nuisance_variation",
]

SEEDS = [42, 43, 44, 45, 46]
BETA = 0.35
BLOCK_SIZE = 20
WEAKENING_LENGTH = 500
TOL = 1e-9

target_scale = pd.read_csv(SOURCE)[TARGET].std()

results = []
errors = []

print("=" * 75)
print("SIGNOVA — STAGE 7A V3 COMPLETE VALIDATION")
print("=" * 75)

for scenario in SCENARIOS:
    for seed in SEEDS:

        filename = f"{scenario}_seed_{seed}.csv"
        path = DATA_DIR / filename

        if not path.exists():
            errors.append(f"MISSING FILE: {filename}")
            continue

        df = pd.read_csv(path)

        required = (
            FEATURES
            + [
                TARGET,
                "Injected_Signal",
                "Injected_Noise",
                "Scenario",
                "Seed",
                "Observation",
                "Ground_Truth_Change",
                "Ground_Truth_Coefficient",
                "Ground_Truth_Change_Point",
            ]
        )

        missing_columns = [
            col for col in required if col not in df.columns
        ]

        if missing_columns:
            errors.append(
                f"{filename}: missing columns {missing_columns}"
            )
            continue

        n = len(df)
        cp = int(df["Ground_Truth_Change_Point"].iloc[0])

        expected_cp = int(n * 0.60)

        # Expected coefficient trajectory
        expected_coefficients = np.full(n, BETA)

        if scenario == "C1_gradual_weakening":
            end = min(cp + WEAKENING_LENGTH, n)
            expected_coefficients[cp:end] = np.linspace(
                BETA, 0.0, end - cp
            )
            expected_coefficients[end:] = 0.0

        elif scenario == "C2_disappearance":
            expected_coefficients[cp:] = 0.0

        elif scenario == "C3_reversal":
            expected_coefficients[cp:] = -BETA

        # C0 has no change point
        if scenario == "C0_stable":
            expected_cp = -1

        coefficient_ok = np.allclose(
            df["Ground_Truth_Coefficient"].to_numpy(),
            expected_coefficients,
            atol=TOL,
            rtol=0,
        )

        change_point_ok = (
            cp == expected_cp
            and df["Ground_Truth_Change_Point"].nunique() == 1
        )

        expected_change = (
            np.arange(n) >= cp
            if scenario != "C0_stable"
            else np.zeros(n, dtype=bool)
        )

        change_flag_ok = np.array_equal(
            df["Ground_Truth_Change"].to_numpy(dtype=bool),
            expected_change,
        )

        signal_expected = (
            expected_coefficients
            * df[PRIMARY].to_numpy()
            * target_scale
        )

        signal_ok = np.allclose(
            df["Injected_Signal"].to_numpy(),
            signal_expected,
            atol=TOL,
            rtol=1e-8,
        )

        reconstruction = (
            df["Injected_Signal"] + df["Injected_Noise"]
        )

        reconstruction_ok = np.allclose(
            reconstruction.to_numpy(),
            df[TARGET].to_numpy(),
            atol=TOL,
            rtol=1e-8,
        )

        finite_ok = np.isfinite(
            df[FEATURES + [
                TARGET,
                "Injected_Signal",
                "Injected_Noise",
                "Ground_Truth_Coefficient",
            ]].to_numpy()
        ).all()

        rows_ok = n == 2970

        seed_ok = df["Seed"].nunique() == 1 and int(
            df["Seed"].iloc[0]
        ) == seed

        scenario_ok = (
            df["Scenario"].nunique() == 1
            and df["Scenario"].iloc[0] == scenario
        )

        observation_ok = np.array_equal(
            df["Observation"].to_numpy(),
            np.arange(n),
        )

        checks = {
            "rows": rows_ok,
            "coefficient": coefficient_ok,
            "change_point": change_point_ok,
            "change_flags": change_flag_ok,
            "signal": signal_ok,
            "reconstruction": reconstruction_ok,
            "finite_values": finite_ok,
            "seed": seed_ok,
            "scenario": scenario_ok,
            "observation_index": observation_ok,
        }

        passed = all(checks.values())

        if not passed:
            failed = [
                name for name, valid in checks.items() if not valid
            ]
            errors.append(f"{filename}: failed {failed}")

        # Noise correlations: diagnostic, not a pass/fail test.
        cp_for_split = cp if cp >= 0 else n

        before = df.iloc[:cp_for_split] if cp >= 0 else df
        after = df.iloc[cp_for_split:] if cp >= 0 else None

        correlations = []

        for feature in FEATURES:
            before_corr = before[feature].corr(
                before["Injected_Noise"]
            )
            correlations.append(abs(before_corr))

            if after is not None and len(after) > 1:
                after_corr = after[feature].corr(
                    after["Injected_Noise"]
                )
                correlations.append(abs(after_corr))

        max_noise_corr = max(correlations)

        # C4 distribution-shift diagnostic
        c4_mean_before = np.nan
        c4_mean_after = np.nan
        c4_std_before = np.nan
        c4_std_after = np.nan

        if scenario == "C4_nuisance_variation":
            c4_mean_before = before[PRIMARY].mean()
            c4_mean_after = after[PRIMARY].mean()
            c4_std_before = before[PRIMARY].std()
            c4_std_after = after[PRIMARY].std()

        results.append({
            "scenario": scenario,
            "seed": seed,
            "rows": n,
            "passed_checks": sum(checks.values()),
            "total_checks": len(checks),
            "overall_pass": passed,
            "max_abs_noise_correlation": max_noise_corr,
            "C4_mean_before": c4_mean_before,
            "C4_mean_after": c4_mean_after,
            "C4_std_before": c4_std_before,
            "C4_std_after": c4_std_after,
        })

        print(
            f"{filename}: "
            f"{'PASS' if passed else 'FAIL'} "
            f"({sum(checks.values())}/{len(checks)} checks)"
        )


# Save machine-readable validation report
report = pd.DataFrame(results)

report_path = DATA_DIR / "stage7A_v3_validation_report.csv"
report.to_csv(report_path, index=False)

print("\n" + "=" * 75)
print("VALIDATION SUMMARY")
print("=" * 75)

print("Datasets inspected:", len(results))
print("Expected datasets:", len(SCENARIOS) * len(SEEDS))

if len(results) > 0:
    print("Datasets passing all checks:", int(report["overall_pass"].sum()))
    print("Datasets failing checks:", int((~report["overall_pass"]).sum()))

    print("\nScenario-wise results:")
    print(
        report.groupby("scenario")["overall_pass"]
        .agg(["sum", "count"])
    )

    print(
        "\nMaximum absolute predictor-noise correlation:",
        round(report["max_abs_noise_correlation"].max(), 4),
    )

    c4 = report[report["scenario"] == "C4_nuisance_variation"]

    if len(c4) > 0:
        print("\nC4 average predictor distribution:")
        print(
            "Mean:",
            round(c4["C4_mean_before"].mean(), 4),
            "->",
            round(c4["C4_mean_after"].mean(), 4),
        )
        print(
            "Std:",
            round(c4["C4_std_before"].mean(), 4),
            "->",
            round(c4["C4_std_after"].mean(), 4),
        )

print("\nValidation issues:")

if errors:
    for error in errors:
        print("-", error)
else:
    print("No structural validation failures detected.")

print("\nReport saved to:", report_path)
print("=" * 75)
