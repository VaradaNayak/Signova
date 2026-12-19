package com.signova.app.screens

import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
import com.signova.app.components.*
import com.signova.app.data.models.*
import com.signova.app.network.ApiConstants
import com.signova.app.ui.theme.*
import com.signova.app.util.BackendTimestamp
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import java.util.Locale

@Composable internal fun Page(title: String, subtitle: String, onRefresh: () -> Unit, content: @Composable ColumnScope.() -> Unit) {
    Column(Modifier.fillMaxSize().padding(horizontal = 18.dp)) {
        Column(Modifier.padding(top = 12.dp, bottom = 12.dp)) {
            Text("SIGNOVA  /  MODEL RELIABILITY", color = Cyan, fontSize = 9.sp, fontWeight = FontWeight.Bold, letterSpacing = 1.2.sp)
            Spacer(Modifier.height(7.dp)); Text(title, color = TextPrimary, fontSize = 27.sp, fontWeight = FontWeight.Bold)
            Text(subtitle, color = TextMuted, fontSize = 12.sp)
            Spacer(Modifier.height(8.dp))
            OutlinedButton(onClick = onRefresh, contentPadding = PaddingValues(horizontal = 14.dp, vertical = 5.dp)) { Text("↻ Refresh data", fontSize = 12.sp) }
        }
        LazyColumn(verticalArrangement = Arrangement.spacedBy(12.dp), contentPadding = PaddingValues(bottom = 18.dp)) {
            item { Column(verticalArrangement = Arrangement.spacedBy(12.dp), content = content) }
        }
    }
}

private fun fmt(v: Double?, digits: Int = 4): String = v?.let { String.format(Locale.US, "% .${digits}f", it).trim() } ?: "—"
private fun pct(v: Double?): String = v?.let { String.format(Locale.US, "%+.2f%%", it * 100) } ?: "—"

@Composable internal fun RefreshWhileVisible(refresh: () -> Unit) {
    val latestRefresh by rememberUpdatedState(refresh)
    val lifecycleOwner = LocalLifecycleOwner.current
    LaunchedEffect(lifecycleOwner) {
        lifecycleOwner.lifecycle.repeatOnLifecycle(Lifecycle.State.RESUMED) {
            latestRefresh()
            while (isActive) {
                delay(ApiConstants.REFRESH_INTERVAL_MS)
                latestRefresh()
            }
        }
    }
}

@Composable private fun TickerBlock(ticker: String?, company: String?, dataset: String?, model: String?) {
    Panel {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween, modifier = Modifier.fillMaxWidth()) {
            Column(Modifier.weight(1f)) {
                Row(verticalAlignment = Alignment.CenterVertically) { Text(ticker ?: "—", fontSize = 20.sp, fontWeight = FontWeight.Bold, color = TextPrimary); Spacer(Modifier.width(8.dp)); StatusPill("Research dataset") }
                Text(company ?: "Company unavailable", color = TextMuted, fontSize = 12.sp)
            }
            Text(ticker ?: "—", color = Cyan, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
        }
        HorizontalDivider(Modifier.padding(vertical = 11.dp), color = Border)
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Column(Modifier.weight(1f)) { Text("DATASET", color = TextMuted, fontSize = 9.sp); Text(dataset ?: "Unavailable", color = TextPrimary, fontSize = 11.sp, maxLines = 2) }
            Column(Modifier.weight(1f)) { Text("MODEL", color = TextMuted, fontSize = 9.sp); Text(model ?: "Unavailable", color = TextPrimary, fontSize = 11.sp, maxLines = 2) }
        }
    }
}

@Composable private fun MetricGrid(cards: List<Triple<String, String, String>>) {
    Column(verticalArrangement = Arrangement.spacedBy(9.dp)) {
        cards.chunked(2).forEach { row -> Row(horizontalArrangement = Arrangement.spacedBy(9.dp)) { row.forEach { MetricCard(it.first, it.second, it.third, modifier = Modifier.weight(1f)) }; if (row.size == 1) Spacer(Modifier.weight(1f)) } }
    }
}

@Composable private fun PredictorCard(p: PredictorMonitoring, expanded: Boolean, toggle: () -> Unit, tappable: Boolean = true) {
    Panel(if (tappable) Modifier.clickable(onClick = toggle) else Modifier) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) { Text(p.name, fontSize = 14.sp, fontWeight = FontWeight.SemiBold, color = TextPrimary); Text("Relationship predictor", color = TextMuted, fontSize = 10.sp) }
            StatusPill(p.status ?: "Unavailable")
        }
        Spacer(Modifier.height(13.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            ValueCell("CURRENT", fmt(p.currentValue), Modifier.weight(1f))
            ValueCell("PREVIOUS", fmt(p.previousValue), Modifier.weight(1f))
            ValueCell("CHANGE", fmt(p.change), Modifier.weight(1f))
        }
        Spacer(Modifier.height(10.dp))
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text("Detection: ${BackendTimestamp.format(p.detectedAt) ?: "—"}", color = TextMuted, fontSize = 10.sp)
            Text(if (expanded) "Less  −" else "Details  +", color = Cyan, fontSize = 10.sp)
        }
        if (expanded) {
            HorizontalDivider(Modifier.padding(vertical = 10.dp), color = Border)
            Text(p.evidence ?: "No supporting detail supplied.", color = TextMuted, fontSize = 11.sp)
            if (p.history.isNotEmpty()) LineChart("Relationship history", listOf(p.name to p.history), Modifier.padding(top = 10.dp))
        }
    }
}

@Composable private fun ValueCell(label: String, value: String, modifier: Modifier = Modifier) {
    Column(modifier.background(Elevated, RoundedCornerShape(12.dp)).padding(9.dp)) { Text(label, color = TextMuted, fontSize = 8.sp); Spacer(Modifier.height(3.dp)); Text(value, color = TextPrimary, fontSize = 13.sp, fontWeight = FontWeight.SemiBold) }
}

@Composable private fun RowScope.StatusSummaryCard(label: String, status: String) {
    Panel(Modifier.weight(1f)) {
        Text(label, color = TextMuted, fontSize = 9.sp, fontWeight = FontWeight.SemiBold, minLines = 2)
        Spacer(Modifier.height(6.dp))
        StatusPill(status)
    }
}

@Composable fun DashboardScreen(
    state: LoadState<DashboardResponse>,
    relationships: LoadState<RelationshipResponse>,
    performance: LoadState<PerformanceResponse>,
    retry: () -> Unit,
    retryRelationships: () -> Unit,
    retryPerformance: () -> Unit,
    go: (String) -> Unit
) = Page("Overview", "Financial model reliability at a glance", { retry(); retryRelationships(); retryPerformance() }) {
    RefreshWhileVisible { retry(); retryRelationships(); retryPerformance() }
    StateContent(state, retry) { d ->
        TickerBlock(d.ticker, d.companyName, d.dataset, d.modelId)
        Panel {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("MODEL STATUS · BACKEND REPORTED", color = TextMuted, fontSize = 9.sp, fontWeight = FontWeight.Bold, letterSpacing = 1.sp)
                    Text(d.overallStatus ?: "Unavailable", color = TextPrimary, fontSize = 24.sp, fontWeight = FontWeight.Bold, modifier = Modifier.padding(top = 5.dp))
                    Text("${d.warningCount?.toString() ?: "—"} warnings · Updated ${BackendTimestamp.format(d.updatedAt) ?: "time unavailable"}", color = TextMuted, fontSize = 10.sp, modifier = Modifier.padding(top = 4.dp))
                }
                StatusPill(d.overallStatus ?: "Unavailable")
            }
        }
        val relationshipData = when (relationships) {
            is LoadState.Success -> relationships.data
            is LoadState.Error -> relationships.data
            else -> null
        }
        val relationshipStatus = relationshipData?.predictors?.let { predictors ->
            when {
                predictors.isEmpty() -> "Unavailable"
                predictors.any { it.status.equals("Critical", true) } -> "Critical"
                predictors.any { it.status.equals("Warning", true) } -> "Warning"
                predictors.all { it.status.equals("Stable", true) } -> "Stable"
                else -> "Monitoring"
            }
        } ?: "Unavailable"
        val performanceData = when (performance) {
            is LoadState.Success -> performance.data
            is LoadState.Error -> performance.data
            else -> null
        }
        SectionTitle("Model snapshot", "Actual baseline measurements")
        MetricGrid(listOf(
            Triple("MAE", fmt(d.mae), "Mean absolute error"),
            Triple("RMSE", fmt(d.rmse), "Root mean squared error")
        ))
        SectionTitle("Monitoring snapshot", "Current backend status")
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            StatusSummaryCard("RELATIONSHIP", relationshipStatus)
            StatusSummaryCard("PERFORMANCE", performanceData?.degradationIndicator ?: "Unavailable")
        }
        SectionTitle("Relationship trend", "Observed predictor history")
        StateContent(relationships, retryRelationships) { relationData ->
            val predictors = relationData.predictors.filter { it.history.isNotEmpty() }
            if (predictors.isEmpty()) StateMessage("Relationship trend unavailable", "The backend did not provide chart observations for this window.", retryRelationships)
            else {
                var selectedPredictor by remember(predictors) {
                    mutableStateOf(predictors.firstOrNull { it.name == "Momentum_5" }?.name ?: predictors.first().name)
                }
                Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    predictors.forEach { predictor ->
                        FilterChip(selected = selectedPredictor == predictor.name, onClick = { selectedPredictor = predictor.name }, label = { Text(predictor.name, fontSize = 10.sp) })
                    }
                }
                LineChart("${selectedPredictor.replace('_', ' ')} · backend history", listOf(selectedPredictor to predictors.first { it.name == selectedPredictor }.history))
                Text("Controlled relationship experiments primarily evaluate ${"Momentum_5"}; other live predictor histories are separate monitoring outputs.", color = TextMuted, fontSize = 10.sp)
            }
        }
        SectionTitle("Performance trend", "Live performance observations")
        StateContent(performance, retryPerformance) { performanceData ->
            if (performanceData.maeHistory.isNotEmpty()) LineChart("Rolling MAE", listOf("MAE" to performanceData.maeHistory))
            else StateMessage("Performance trend unavailable", "The backend did not provide chart observations for this window.", retryPerformance)
        }
        SectionTitle("Recent activity", "Events supplied by the backend")
        if (d.activity.isEmpty()) StateMessage("No recent events", "The backend has not supplied monitoring events for this view.", retry)
        else Panel {
            d.activity.take(3).forEachIndexed { index, activity ->
                if (index > 0) HorizontalDivider(color = Border)
                Row(Modifier.fillMaxWidth().padding(vertical = 10.dp), verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text(activity.title, color = TextPrimary, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                        Text(activity.detail, color = TextMuted, fontSize = 10.sp)
                    }
                    Text(BackendTimestamp.format(activity.time) ?: "Date unavailable", color = Cyan, fontSize = 9.sp)
                }
            }
        }
        SectionTitle("Continue your research")
        listOf("Open monitoring" to "monitor", "Run a scenario" to "scenarioExperiments").forEach { (label, route) ->
            Panel(Modifier.clickable { go(route) }) { Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) { Text(label, color = TextPrimary, fontWeight = FontWeight.Medium); Text("Open  →", color = Cyan) } }
        }
        TextButton(onClick = { go("research") }) { Text("Advanced research and model comparison →") }
    }
}

@Composable private fun MonitorFilterPanel(data: ResearchMonitorData, onSelect: (MonitorSelection) -> Unit) {
    val current = data.selection
    val seeds = data.datasets.datasets.filter { it.scenario == current.scenario }.map { it.seed }.distinct().sorted()
    Panel {
        SectionTitle("Controlled reference filters", "Results below are precomputed benchmark artifacts")
        Spacer(Modifier.height(10.dp))
        ChoiceRow("MODEL", data.models.models.map { it.id to it.label }, current.model) { onSelect(current.copy(model = it)) }
        Spacer(Modifier.height(8.dp))
        ChoiceRow("SCENARIO", data.scenarios.scenarios.map { it.id to "${it.id} · ${it.label}" }, current.scenario) {
            val nextSeeds = data.datasets.datasets.filter { dataset -> dataset.scenario == it }.map { dataset -> dataset.seed }.distinct().sorted()
            onSelect(current.copy(scenario = it, seed = nextSeeds.firstOrNull() ?: current.seed))
        }
        Spacer(Modifier.height(8.dp))
        ChoiceRow("DATASET SEED", seeds.map { it.toString() to "Seed $it" }, current.seed.toString()) { value -> onSelect(current.copy(seed = value.toIntOrNull() ?: current.seed)) }
        Spacer(Modifier.height(8.dp))
        ChoiceRow("MONITORING VIEW", listOf("Relationship" to "Relationship", "Performance" to "Performance", "Combined" to "Combined"), current.strategy) { onSelect(current.copy(strategy = it)) }
        data.datasets.datasets.firstOrNull { it.scenario == current.scenario && it.seed == current.seed }?.let { dataset ->
            Text("${dataset.file} · ${dataset.rows} observations · controlled benchmark", color = TextMuted, fontSize = 10.sp, modifier = Modifier.padding(top = 8.dp))
        }
    }
}

@Composable private fun ChoiceRow(title: String, options: List<Pair<String, String>>, selected: String, onSelected: (String) -> Unit) {
    Column {
        Text(title, color = TextMuted, fontSize = 10.sp, fontWeight = FontWeight.SemiBold)
        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            options.forEach { (value, label) ->
                FilterChip(selected = selected == value, onClick = { onSelected(value) }, label = { Text(label, fontSize = 10.sp) })
            }
        }
    }
}

@Composable fun RelationshipScreen(state: LoadState<RelationshipResponse>, research: LoadState<ResearchMonitorData>, retry: () -> Unit, select: (MonitorSelection) -> Unit) = Page("Relationship Monitoring", "Predictor–return relationship shifts · historical research", retry) {
    RefreshWhileVisible(retry)
    StateContent(state, retry) { d ->
        Text("Monitoring window · ${BackendTimestamp.formatPeriod(d.period) ?: "—"}     Updated · ${BackendTimestamp.format(d.updatedAt) ?: "—"}", color = TextMuted, fontSize = 10.sp)
        val predictors = d.predictors
        val stable = predictors.count { it.status.equals("Stable", true) }
        val warn = predictors.count { it.status.equals("Warning", true) }
        val critical = predictors.count { it.status.equals("Critical", true) }
        val unavailable = predictors.count { it.status.isNullOrBlank() || it.status.equals("Unavailable", true) }
        MetricGrid(listOf(Triple("MONITORED", predictors.size.toString(), "Available predictors"), Triple("STABLE", stable.toString(), "Current status"), Triple("WARNING", warn.toString(), "Current status"), Triple("CRITICAL", critical.toString(), "Current status"), Triple("UNAVAILABLE", unavailable.toString(), "No status supplied")))
        var selected by remember { mutableStateOf(predictors.firstOrNull()?.name ?: "") }
        var expanded by remember { mutableStateOf("") }
        SectionTitle("Relationship history", "Select a predictor to focus its series")
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState())) {
            predictors.forEach { p -> FilterChip(selected == p.name, onClick = { selected = p.name }, label = { Text(p.name.substringBefore("_"), fontSize = 9.sp) }) }
        }
        val chosen = predictors.filter { it.name == selected }
        LineChart("Relationship value over time", chosen.map { it.name to it.history })
        SectionTitle("Predictor detail", "Tap a card to expand evidence")
        predictors.forEach { p -> PredictorCard(p, expanded == p.name, toggle = { expanded = if (expanded == p.name) "" else p.name }) }
        SectionTitle("Warnings", "Events supplied by the monitoring service")
        val warnings = predictors.filter { it.status.equals("Warning", true) || it.status.equals("Critical", true) }
        if (warnings.isEmpty()) Panel { Text("No warning events supplied", color = TextMuted, fontSize = 12.sp) }
        warnings.forEach { p -> Panel { Row(verticalAlignment = Alignment.CenterVertically) { Column(Modifier.weight(1f)) { Text(p.name, color = TextPrimary, fontWeight = FontWeight.SemiBold); Text(p.evidence ?: "Supporting evidence unavailable.", color = TextMuted, fontSize = 11.sp) }; StatusPill(p.status ?: "Unavailable") }; Spacer(Modifier.height(7.dp)); Text("Detected · ${BackendTimestamp.format(p.detectedAt) ?: "Date unavailable"}", color = TextMuted, fontSize = 10.sp) } }
    }
    StateContent(research, retry) { data ->
        MonitorFilterPanel(data, select)
        SectionTitle("Controlled monitoring trace", "Scenario ${data.selection.scenario} · ${data.selection.model} · seed ${data.selection.seed} · ${data.selection.strategy}")
        val calibration = data.monitoring.monitoring
        Panel {
            InfoLine("Baseline relationship slope", fmt(calibration.baselineRelationshipSlope))
            InfoLine("Calibrated relationship threshold", fmt(calibration.relationshipThreshold))
            InfoLine("Ground-truth benchmark change point", calibration.changePoint?.toString())
            InfoLine("Stored episodes", data.episodes.total.toString())
        }
        LineChart("Relationship slope deviation · observation", listOf("Observed deviation" to data.monitoring.items.mapNotNull { point -> point.relationshipSlopeDeviation?.let { SeriesPoint(point.observation.toString(), it) } }), markers = calibration.changePoint?.let { listOf(ChartMarker(it, "Benchmark change point")) }.orEmpty())
        LineChart("Relationship and combined alerts · observation", listOf(
            "Relationship" to data.monitoring.items.map { point -> SeriesPoint(point.observation.toString(), if (point.relationshipAlert) 1.0 else 0.0) },
            "Combined" to data.monitoring.items.map { point -> SeriesPoint(point.observation.toString(), if (point.combinedAlert) 1.0 else 0.0) }
        ), markers = calibration.changePoint?.let { listOf(ChartMarker(it, "Benchmark change point")) }.orEmpty())
        data.episodes.items.forEach { episode -> Panel { Text("${episode.episodeClass} · observations ${episode.startObservation}–${episode.endObservation} · ${episode.duration} observations", color = TextPrimary, fontSize = 10.sp) } }
    }
}

@Composable fun PerformanceScreen(state: LoadState<PerformanceResponse>, research: LoadState<ResearchMonitorData>, retry: () -> Unit, select: (MonitorSelection) -> Unit, compare: () -> Unit) = Page("Model Performance", "Evaluation metrics and changes over time", retry) {
    RefreshWhileVisible(retry)
    StateContent(state, retry) { d ->
        MetricGrid(listOf(Triple("MAE", fmt(d.mae), "Mean absolute error · lower is better"), Triple("RMSE", fmt(d.rmse), "Root mean squared error · lower is better"), Triple("R²", fmt(d.r2), "Coefficient of determination · higher is better")))
        LineChart("MAE over time", listOf("MAE" to d.maeHistory))
        if (d.rmseHistory.isNotEmpty()) LineChart("RMSE over time", listOf("RMSE" to d.rmseHistory))
        if (d.r2History.isNotEmpty()) LineChart("R² over time", listOf("R²" to d.r2History))
        LineChart("Actual vs predicted returns", listOf("Actual" to d.actual, "Predicted" to d.predicted))
        SectionTitle("Degradation indicators")
        Panel { Text(d.degradationIndicator ?: "No degradation interpretation supplied.", color = TextPrimary, fontSize = 13.sp); Spacer(Modifier.height(5.dp)); Text("This summary reflects only backend-provided measurements.", color = TextMuted, fontSize = 10.sp) }
        SectionTitle("Evaluation summary")
        Panel { Text(BackendTimestamp.formatEmbedded(d.evaluationSummary) ?: "No evaluation summary supplied.", color = TextMuted, fontSize = 12.sp) }
        Button(onClick = compare, modifier = Modifier.fillMaxWidth(), shape = RoundedCornerShape(14.dp)) { Text("Compare Models   →") }
    }
    StateContent(research, retry) { data ->
        MonitorFilterPanel(data, select)
        SectionTitle("Controlled performance trace", "Scenario ${data.selection.scenario} · ${data.selection.model} · seed ${data.selection.seed} · ${data.selection.strategy}")
        val calibration = data.monitoring.monitoring
        Panel {
            InfoLine("Calibrated performance threshold", fmt(calibration.performanceThreshold))
            InfoLine("Ground-truth benchmark change point", calibration.changePoint?.toString())
            InfoLine("Stored performance warning episodes", data.episodes.total.toString())
        }
        LineChart("Rolling MAE · observation", listOf("Rolling MAE" to data.monitoring.items.mapNotNull { point -> point.rollingMae?.let { SeriesPoint(point.observation.toString(), it) } }), markers = calibration.changePoint?.let { listOf(ChartMarker(it, "Benchmark change point")) }.orEmpty())
        LineChart("Performance and combined alerts · observation", listOf(
            "Performance" to data.monitoring.items.map { point -> SeriesPoint(point.observation.toString(), if (point.performanceAlert) 1.0 else 0.0) },
            "Combined" to data.monitoring.items.map { point -> SeriesPoint(point.observation.toString(), if (point.combinedAlert) 1.0 else 0.0) }
        ), markers = calibration.changePoint?.let { listOf(ChartMarker(it, "Benchmark change point")) }.orEmpty())
        data.episodes.items.forEach { episode -> Panel { Text("${episode.episodeClass} · observations ${episode.startObservation}–${episode.endObservation} · ${episode.duration} observations", color = TextPrimary, fontSize = 10.sp) } }
    }
}

@Composable fun PredictionsScreen(state: LoadState<PredictionResponse>, retry: () -> Unit) = Page("Predictions", "Model outputs and realized returns", retry) {
    RefreshWhileVisible(retry)
    StateContent(state, retry) { d ->
        Panel {
            Row(verticalAlignment = Alignment.Top) { Column(Modifier.weight(1f)) { Text(d.ticker ?: "Selected stock", color = TextMuted, fontSize = 11.sp); Text(pct(d.predictedReturn), color = TextPrimary, fontSize = 30.sp, fontWeight = FontWeight.Bold); Text("Most recent historical out-of-sample prediction", color = TextMuted, fontSize = 12.sp) }; StatusPill("Research output") }
            HorizontalDivider(Modifier.padding(vertical = 12.dp), color = Border)
            Text("${d.horizon ?: "Horizon unavailable"}   ·   ${BackendTimestamp.format(d.predictionDate) ?: "Date unavailable"}", color = Cyan, fontSize = 11.sp)
            Text("Model ${d.modelId ?: "—"}", color = TextMuted, fontSize = 10.sp)
        }
        LineChart("Returns and prediction history", listOf("Actual" to d.actual, "Predicted" to d.predicted))
        SectionTitle("Prediction history")
        DataTable(listOf("DATE", "PREDICTED", "ACTUAL", "STATUS"), d.history.map {
            listOf(BackendTimestamp.format(it.date) ?: it.date, pct(it.predictedReturn), it.actualReturn?.let { actual -> pct(actual) } ?: "Actual unavailable", if (it.actualReturn == null) "Unmatured / unavailable" else it.status ?: "—")
        })
        Text("These are historical evaluation outputs, not guaranteed investment outcomes. Actual returns are shown only when supplied by the backend.", color = TextMuted, fontSize = 10.sp, lineHeight = 15.sp)
        SectionTitle("Model information")
        Panel {
            InfoLine("Algorithm", d.algorithm); InfoLine("Prediction target", d.target); InfoLine("Prediction horizon", d.horizon); InfoLine("Evaluation", if (d.history.isEmpty()) null else "${d.history.size} records supplied")
            Spacer(Modifier.height(8.dp)); Text("Input features", color = TextMuted, fontSize = 10.sp)
            if (d.features.isEmpty()) Text("Unavailable", color = TextPrimary, fontSize = 12.sp) else d.features.forEach { Text("•  $it", color = TextPrimary, fontSize = 12.sp, modifier = Modifier.padding(top = 3.dp)) }
        }
    }
}

@Composable private fun InfoLine(label: String, value: String?) {
    Row(Modifier.fillMaxWidth().padding(vertical = 5.dp), horizontalArrangement = Arrangement.SpaceBetween) { Text(label, color = TextMuted, fontSize = 11.sp); Text(value ?: "Unavailable", color = TextPrimary, fontSize = 11.sp) }
}

@Composable fun ComparisonScreen(state: LoadState<ModelComparisonData>, retry: () -> Unit) = Page("Model Comparison", "Controlled model performance and legacy baseline evaluation", retry) {
    RefreshWhileVisible(retry)
    StateContent(state, retry) { d ->
        val groupedMetrics = d.controlledMetrics.items.groupBy { it.model }
        var selectedMetric by rememberSaveable { mutableStateOf("MAE") }
        var selectedScenario by rememberSaveable { mutableStateOf("All") }
        val scenarios = listOf("All") + d.controlledMetrics.items.map { it.scenario }.distinct().sorted()
        Panel {
            SectionTitle("Explore controlled evaluations", "Change the metric or scenario to compare stored holdout outputs")
            Spacer(Modifier.height(8.dp))
            ChoiceRow("METRIC", listOf("MAE" to "MAE", "RMSE" to "RMSE", "R²" to "R²"), selectedMetric) { selectedMetric = it }
            ChoiceRow("SCENARIO", scenarios.map { it to it }, selectedScenario) { selectedScenario = it }
        }
        val modelRows = groupedMetrics.map { (model, rows) ->
            val maeValues = rows.mapNotNull { it.mae }
            val rmseValues = rows.mapNotNull { it.rmse }
            val r2Values = rows.mapNotNull { it.r2 }
            listOf(model, rows.size.toString(), fmt(maeValues.takeIf { it.isNotEmpty() }?.average()), fmt(rmseValues.takeIf { it.isNotEmpty() }?.average()), fmt(r2Values.takeIf { it.isNotEmpty() }?.average()))
        }.sortedBy { it.first() }
        SectionTitle("Controlled Stage 7D model comparison", "Mean of authentic per-dataset holdout metrics · ${d.controlledMetrics.total} records")
        DataTable(listOf("MODEL", "DATASETS", "MEAN MAE", "MEAN RMSE", "MEAN R²"), modelRows)
        val selectedMetricRows = d.controlledMetrics.items.filter { selectedScenario == "All" || it.scenario == selectedScenario }
            .groupBy { it.scenario to it.model }.mapNotNull { (key, rows) ->
                val values = rows.mapNotNull { row -> when (selectedMetric) { "MAE" -> row.mae; "RMSE" -> row.rmse; else -> row.r2 } }
                values.takeIf { it.isNotEmpty() }?.let { ("${key.first} · ${key.second}" to it.average()) }
            }.sortedBy { it.first }
        MetricComparisonChart("$selectedMetric · scenario and model comparison", selectedMetricRows, lowerIsBetter = selectedMetric != "R²")
        if (selectedMetric == "R²") Text("Negative R² values indicate performance below the evaluation baseline.", color = Amber, fontSize = 10.sp)
        SectionTitle("Scenario-wise model performance", "Averages of the dataset holdout metrics within each controlled scenario")
        val scenarioRows = d.controlledMetrics.items.groupBy { it.scenario to it.model }.map { (key, rows) ->
            listOf(key.first, key.second, rows.size.toString(), fmt(rows.mapNotNull { it.mae }.takeIf { it.isNotEmpty() }?.average()), fmt(rows.mapNotNull { it.rmse }.takeIf { it.isNotEmpty() }?.average()), fmt(rows.mapNotNull { it.r2 }.takeIf { it.isNotEmpty() }?.average()))
        }.sortedWith(compareBy({ it[0] }, { it[1] }))
        DataTable(listOf("SCENARIO", "MODEL", "N", "MAE", "RMSE", "R²"), scenarioRows)

        SectionTitle("Legacy baseline comparison", "Preserved comparison from the existing evaluation endpoint")
        d.baseline.models.forEach { m -> Panel { Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) { Column(Modifier.weight(1f)) { Text(m.model, color = TextPrimary, fontSize = 14.sp, fontWeight = FontWeight.SemiBold); Text("MAE ${fmt(m.mae)}   ·   RMSE ${fmt(m.rmse)}   ·   R² ${fmt(m.r2)}", color = TextMuted, fontSize = 10.sp) }; StatusPill(m.evaluationStatus ?: "Unavailable") } } }
        SectionTitle("Metrics table", "Measured values only; unavailable fields are shown as —")
        DataTable(listOf("MODEL", "MAE", "RMSE", "R²"), d.baseline.models.map { listOf(it.model, fmt(it.mae), fmt(it.rmse), fmt(it.r2)) })
        MetricComparisonChart("MAE comparison", d.baseline.models.mapNotNull { m -> m.mae?.let { m.model to it } }, lowerIsBetter = true)
        MetricComparisonChart("RMSE comparison", d.baseline.models.mapNotNull { m -> m.rmse?.let { m.model to it } }, lowerIsBetter = true)
        if (d.baseline.models.any { it.r2 != null }) MetricComparisonChart("R² comparison", d.baseline.models.mapNotNull { m -> m.r2?.let { m.model to it } }, lowerIsBetter = false)
        SectionTitle("Evaluation summary")
        val bestMae = d.baseline.models.filter { it.mae != null }.minByOrNull { it.mae!! }
        val bestRmse = d.baseline.models.filter { it.rmse != null }.minByOrNull { it.rmse!! }
        Panel {
            InfoLine("Lowest MAE", bestMae?.let { "${it.model} · ${fmt(it.mae)}" })
            InfoLine("Lowest RMSE", bestRmse?.let { "${it.model} · ${fmt(it.rmse)}" })
            InfoLine("Evaluation period", d.baseline.evaluationPeriod)
            InfoLine("Evaluation samples", d.baseline.sampleCount?.toString())
            HorizontalDivider(Modifier.padding(vertical = 8.dp), color = Border)
            Text("MAE is the average absolute prediction error. RMSE penalizes larger errors more strongly. R² describes explained variance; negative values can occur.", color = TextMuted, fontSize = 10.sp)
        }
    }
}

@Composable private fun DataTable(headers: List<String>, rows: List<List<String>>) {
    Panel {
        Row(Modifier.fillMaxWidth()) { headers.forEachIndexed { i, h -> Text(h, color = Cyan, fontSize = 8.sp, fontWeight = FontWeight.Bold, modifier = Modifier.weight(if (i == 0) 1.5f else 1f)) } }
        HorizontalDivider(Modifier.padding(vertical = 8.dp), color = Border)
        if (rows.isEmpty()) Text("No records supplied.", color = TextMuted, fontSize = 11.sp)
        rows.forEach { row ->
            Row(Modifier.fillMaxWidth().padding(vertical = 7.dp)) { row.forEachIndexed { i, cell -> Text(cell, color = if (i == 0) TextPrimary else TextMuted, fontSize = 9.sp, modifier = Modifier.weight(if (i == 0) 1.5f else 1f), maxLines = 2) } }
            HorizontalDivider(color = Border.copy(alpha = .6f))
        }
    }
}
