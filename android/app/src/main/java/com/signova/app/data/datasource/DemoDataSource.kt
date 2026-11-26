package com.signova.app.data.datasource

import com.signova.app.data.models.*

/** Clearly illustrative preview values. Never use these as research results. */
object DemoDataSource {
    private val predictors = listOf(
        PredictorMonitoring("Momentum_5", "Stable", .42, .40, .02, "Illustrative · Nov 21", history = series(.34, .37, .39, .40, .42)),
        PredictorMonitoring("Volatility_10", "Warning", -.31, -.18, -.13, "Illustrative · Nov 21", evidence = "Illustrative change exceeds the configured preview threshold.", history = series(-.09, -.12, -.16, -.18, -.31)),
        PredictorMonitoring("Price_to_MA10", "Stable", .27, .26, .01, "Illustrative · Nov 21", history = series(.23, .24, .25, .26, .27)),
        PredictorMonitoring("Volume_Change", "Critical", -.48, -.22, -.26, "Illustrative · Nov 21", evidence = "Illustrative relationship shift shown for UI preview.", history = series(-.12, -.18, -.22, -.31, -.48))
    )
    private fun series(vararg values: Double) = values.mapIndexed { i, v -> SeriesPoint("Nov ${17 + i}", v) }
    private fun history(vararg values: Double) = values.mapIndexed { i, v -> SeriesPoint("Nov ${3 + i * 2}", v) }
    val dashboard = DashboardResponse("AAPL", "Apple Inc.", "Illustrative daily features · 2024–2025", "SIGNOVA-RF-50 (preview)", "Preview monitoring", 2, .0128, .0184, .0261, .41, predictors,
        listOf(ActivityItem("Relationship warning", "Volume_Change · illustrative", "Nov 21"), ActivityItem("Performance snapshot", "Preview metrics updated", "Nov 20"), ActivityItem("Prediction generated", "Five trading days · illustrative", "Nov 19")), "Illustrative preview")
    val relationships = RelationshipResponse("AAPL", "Last 30 sessions (preview)", predictors, "Illustrative preview")
    val performance = PerformanceResponse(.0184, .0271, .0261, history(.031, .028, .025, .022, .018), history(.045, .041, .036, .032, .027), history(-.02, .01, .04, .03, .026), history(-.012, .008, .015, -.004, .019), history(-.008, .011, .012, .002, .015), "Illustrative evaluation snapshot; connect the backend to see measured results.", "Preview only — no degradation conclusion")
    val predictions = PredictionResponse("AAPL", "SIGNOVA-RF-50 (preview)", "Nov 24, 2025 (illustrative)", "5 trading days (preview)", .0128, "Random Forest · 50 trees (preview)", listOf("Momentum_5", "Volatility_10", "Price_to_MA10", "Volume_Change"), "Future_Return_5", listOf(
        PredictionRecord("Nov 14", .0081, .0062, "Preview"), PredictionRecord("Nov 17", -.0034, -.0011, "Preview"), PredictionRecord("Nov 19", .0128, null, "Pending actual"), PredictionRecord("Nov 20", .0064, null, "Pending actual")
    ), history(-.012, .008, -.004, .019, .012), history(-.008, .011, .002, .015, .013))
    val baseline = BaselineResponse("Illustrative preview window", 120, listOf(
        ModelComparison("Ridge Regression", .021, .031, -.04, "Preview"),
        ModelComparison("Random Forest (50 trees)", .018, .027, .03, "Preview"),
        ModelComparison("Mean benchmark", .024, .034, null, "Preview")
    ))
}
