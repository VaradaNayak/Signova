package com.signova.app.screens

import androidx.compose.foundation.clickable
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.signova.app.components.*
import com.signova.app.data.models.*
import com.signova.app.ui.theme.*
import com.signova.app.data.repository.DataMode
import java.util.Locale

@Composable private fun Page(title: String, subtitle: String, content: @Composable ColumnScope.() -> Unit) {
    Column(Modifier.fillMaxSize().padding(horizontal = 18.dp)) {
        Column(Modifier.padding(top = 12.dp, bottom = 12.dp)) {
            Text("SIGNOVA  /  RESEARCH CONSOLE", color = Cyan, fontSize = 9.sp, fontWeight = FontWeight.Bold, letterSpacing = 1.2.sp)
            Spacer(Modifier.height(7.dp)); Text(title, color = TextPrimary, fontSize = 27.sp, fontWeight = FontWeight.Bold)
            Text(subtitle, color = TextMuted, fontSize = 12.sp)
        }
        LazyColumn(verticalArrangement = Arrangement.spacedBy(12.dp), contentPadding = PaddingValues(bottom = 18.dp)) {
            if (DataMode.DEMO_MODE) item { DemoBanner() }
            item { Column(verticalArrangement = Arrangement.spacedBy(12.dp), content = content) }
        }
    }
}

private fun fmt(v: Double?, digits: Int = 4): String = v?.let { String.format(Locale.US, "% .${digits}f", it).trim() } ?: "—"
private fun pct(v: Double?): String = v?.let { String.format(Locale.US, "%+.2f%%", it * 100) } ?: "—"

@Composable private fun TickerBlock(ticker: String?, company: String?, dataset: String?, model: String?) {
    var menuOpen by remember { mutableStateOf(false) }
    Panel {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.SpaceBetween, modifier = Modifier.fillMaxWidth()) {
            Column(Modifier.weight(1f)) {
                Row(verticalAlignment = Alignment.CenterVertically) { Text(ticker ?: "AAPL", fontSize = 20.sp, fontWeight = FontWeight.Bold, color = TextPrimary); Spacer(Modifier.width(8.dp)); StatusPill("Selected") }
                Text(company ?: "Stock selection", color = TextMuted, fontSize = 12.sp)
            }
            Box {
                TextButton(onClick = { menuOpen = true }) { Text("${ticker ?: "AAPL"}  ⌄", color = Cyan) }
                DropdownMenu(expanded = menuOpen, onDismissRequest = { menuOpen = false }) {
                    DropdownMenuItem(text = { Text("AAPL · Apple Inc.") }, onClick = { menuOpen = false })
                    DropdownMenuItem(text = { Text("Add supported stocks in backend config") }, enabled = false, onClick = {})
                }
            }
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

@Composable private fun PredictorCard(p: PredictorMonitoring, expanded: Boolean, toggle: () -> Unit) {
    Panel(Modifier.clickable(onClick = toggle)) {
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
            Text("Detection: ${p.detectedAt ?: "—"}", color = TextMuted, fontSize = 10.sp)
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

@Composable fun DashboardScreen(state: LoadState<DashboardResponse>, retry: () -> Unit, go: (String) -> Unit) = Page("Dashboard", "Intelligent Stock Model Monitoring") {
    StateContent(state, retry) { d ->
        TickerBlock(d.ticker, d.companyName, d.dataset, d.modelId)
        Row(verticalAlignment = Alignment.CenterVertically) { Box(Modifier.size(8.dp).background(if (DataMode.DEMO_MODE) Cyan else Green, RoundedCornerShape(50))); Spacer(Modifier.width(7.dp)); Text(if (DataMode.DEMO_MODE) "Demo environment" else "Backend data connected", color = TextMuted, fontSize = 11.sp); Spacer(Modifier.weight(1f)); Text("Updated ${d.updatedAt ?: "—"}", color = TextMuted, fontSize = 10.sp) }
        MetricGrid(listOf(Triple("MODEL STATUS", d.overallStatus ?: "—", "Monitoring state"), Triple("RELATIONSHIP ALERTS", d.warningCount?.toString() ?: "—", "From available predictors"), Triple("LATEST PREDICTION", pct(d.latestPrediction), "Target return"), Triple("LATEST MAE", fmt(d.mae), "Evaluation measurement")))
        SectionTitle("Predictor monitoring", "Relationship status supplied by the monitoring model")
        d.predictors.forEach { PredictorCard(it, false) {} }
        SectionTitle("Performance snapshot")
        MetricGrid(listOf(Triple("MAE", fmt(d.mae), "Mean absolute error"), Triple("RMSE", fmt(d.rmse), "Root mean squared error"), Triple("R²", fmt(d.r2), "Coefficient of determination")))
        SectionTitle("Recent activity")
        if (d.activity.isEmpty()) StateMessage("No recent activity", "Backend has not supplied monitoring events.", retry) else Panel { d.activity.forEachIndexed { i, a -> if (i > 0) HorizontalDivider(color = Border); Row(Modifier.fillMaxWidth().padding(vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) { Column(Modifier.weight(1f)) { Text(a.title, color = TextPrimary, fontSize = 12.sp, fontWeight = FontWeight.SemiBold); Text(a.detail, color = TextMuted, fontSize = 10.sp) }; Text(a.time, color = TextMuted, fontSize = 10.sp) } } }
        SectionTitle("Explore")
        listOf("Relationships" to "relationships", "Model performance" to "performance", "Predictions" to "predictions", "Compare models" to "comparison").forEach { (label, route) -> Panel(Modifier.clickable { go(route) }) { Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) { Text(label, color = TextPrimary, fontWeight = FontWeight.Medium); Text("Open  →", color = Cyan) } } }
    }
}

@Composable fun RelationshipScreen(state: LoadState<RelationshipResponse>, retry: () -> Unit) = Page("Relationship Monitoring", "Predictor–return relationship shifts · AAPL") {
    StateContent(state, retry) { d ->
        Text("Monitoring window · ${d.period ?: "—"}     Updated · ${d.updatedAt ?: "—"}", color = TextMuted, fontSize = 10.sp)
        val predictors = d.predictors
        val stable = predictors.count { it.status.equals("Stable", true) }
        val warn = predictors.count { it.status.equals("Warning", true) }
        val critical = predictors.count { it.status.equals("Critical", true) }
        val unavailable = predictors.count { it.status.isNullOrBlank() || it.status.equals("Unavailable", true) }
        MetricGrid(listOf(Triple("MONITORED", predictors.size.toString(), "Available predictors"), Triple("STABLE", stable.toString(), "Current status"), Triple("WARNING", warn.toString(), "Current status"), Triple("CRITICAL", critical.toString(), "Current status"), Triple("UNAVAILABLE", unavailable.toString(), "No status supplied")))
        var selected by remember { mutableStateOf(predictors.firstOrNull()?.name ?: "") }
        var expanded by remember { mutableStateOf("") }
        SectionTitle("Relationship history", "Select a predictor to focus its series")
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.fillMaxWidth()) {
            predictors.forEach { p -> FilterChip(selected == p.name, onClick = { selected = p.name }, label = { Text(p.name.substringBefore("_"), fontSize = 9.sp) }) }
        }
        val chosen = predictors.filter { it.name == selected }
        LineChart("Relationship value over time", chosen.map { it.name to it.history })
        SectionTitle("Predictor detail", "Tap a card to expand evidence")
        predictors.forEach { p -> PredictorCard(p, expanded == p.name) { expanded = if (expanded == p.name) "" else p.name } }
        SectionTitle("Warnings", "Events supplied by the monitoring service")
        val warnings = predictors.filter { it.status.equals("Warning", true) || it.status.equals("Critical", true) }
        if (warnings.isEmpty()) Panel { Text("No warning events supplied", color = TextMuted, fontSize = 12.sp) }
        warnings.forEach { p -> Panel { Row(verticalAlignment = Alignment.CenterVertically) { Column(Modifier.weight(1f)) { Text(p.name, color = TextPrimary, fontWeight = FontWeight.SemiBold); Text(p.evidence ?: "Supporting evidence unavailable.", color = TextMuted, fontSize = 11.sp) }; StatusPill(p.status ?: "Unavailable") }; Spacer(Modifier.height(7.dp)); Text("Detected · ${p.detectedAt ?: "Date unavailable"}", color = TextMuted, fontSize = 10.sp) } }
    }
}

@Composable fun PerformanceScreen(state: LoadState<PerformanceResponse>, retry: () -> Unit, compare: () -> Unit) = Page("Model Performance", "Evaluation metrics and changes over time") {
    StateContent(state, retry) { d ->
        MetricGrid(listOf(Triple("MAE", fmt(d.mae), "Mean absolute error · lower is better"), Triple("RMSE", fmt(d.rmse), "Root mean squared error · lower is better"), Triple("R²", fmt(d.r2), "Coefficient of determination · higher is better")))
        LineChart("MAE over time", listOf("MAE" to d.maeHistory))
        LineChart("RMSE over time", listOf("RMSE" to d.rmseHistory))
        if (d.r2History.isNotEmpty()) LineChart("R² over time", listOf("R²" to d.r2History))
        LineChart("Actual vs predicted returns", listOf("Actual" to d.actual, "Predicted" to d.predicted))
        SectionTitle("Degradation indicators")
        Panel { Text(d.degradationIndicator ?: "No degradation interpretation supplied.", color = TextPrimary, fontSize = 13.sp); Spacer(Modifier.height(5.dp)); Text("This summary reflects only backend-provided measurements.", color = TextMuted, fontSize = 10.sp) }
        SectionTitle("Evaluation summary")
        Panel { Text(d.evaluationSummary ?: "No evaluation summary supplied.", color = TextMuted, fontSize = 12.sp) }
        Button(onClick = compare, modifier = Modifier.fillMaxWidth(), shape = RoundedCornerShape(14.dp)) { Text("Compare Models   →") }
    }
}

@Composable fun PredictionsScreen(state: LoadState<PredictionResponse>, retry: () -> Unit) = Page("Predictions", "Model outputs and realized returns") {
    StateContent(state, retry) { d ->
        Panel {
            Row(verticalAlignment = Alignment.Top) { Column(Modifier.weight(1f)) { Text(d.ticker ?: "Selected stock", color = TextMuted, fontSize = 11.sp); Text(pct(d.predictedReturn), color = TextPrimary, fontSize = 30.sp, fontWeight = FontWeight.Bold); Text("Predicted future return", color = TextMuted, fontSize = 12.sp) }; StatusPill("Backend output") }
            HorizontalDivider(Modifier.padding(vertical = 12.dp), color = Border)
            Text("${d.horizon ?: "Horizon unavailable"}   ·   ${d.predictionDate ?: "Date unavailable"}", color = Cyan, fontSize = 11.sp)
            Text("Model ${d.modelId ?: "—"}", color = TextMuted, fontSize = 10.sp)
        }
        LineChart("Returns and prediction history", listOf("Actual" to d.actual, "Predicted" to d.predicted))
        SectionTitle("Prediction history")
        DataTable(listOf("DATE", "PREDICTED", "ACTUAL", "STATUS"), d.history.map { listOf(it.date, pct(it.predictedReturn), pct(it.actualReturn), it.status ?: "—") })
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

@Composable fun ComparisonScreen(state: LoadState<BaselineResponse>, retry: () -> Unit) = Page("Model Comparison", "Baseline evaluation across candidate models") {
    StateContent(state, retry) { d ->
        d.models.forEach { m -> Panel { Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) { Column(Modifier.weight(1f)) { Text(m.model, color = TextPrimary, fontSize = 14.sp, fontWeight = FontWeight.SemiBold); Text("MAE ${fmt(m.mae)}   ·   RMSE ${fmt(m.rmse)}   ·   R² ${fmt(m.r2)}", color = TextMuted, fontSize = 10.sp) }; StatusPill(m.evaluationStatus ?: "Unavailable") } } }
        SectionTitle("Metrics table", "Measured values only; unavailable fields are shown as —")
        DataTable(listOf("MODEL", "MAE", "RMSE", "R²"), d.models.map { listOf(it.model, fmt(it.mae), fmt(it.rmse), fmt(it.r2)) })
        MetricComparisonChart("MAE comparison", d.models.mapNotNull { m -> m.mae?.let { m.model to it } }, lowerIsBetter = true)
        MetricComparisonChart("RMSE comparison", d.models.mapNotNull { m -> m.rmse?.let { m.model to it } }, lowerIsBetter = true)
        if (d.models.any { it.r2 != null }) MetricComparisonChart("R² comparison", d.models.mapNotNull { m -> m.r2?.let { m.model to it } }, lowerIsBetter = false)
        SectionTitle("Evaluation summary")
        val bestMae = d.models.filter { it.mae != null }.minByOrNull { it.mae!! }
        val bestRmse = d.models.filter { it.rmse != null }.minByOrNull { it.rmse!! }
        Panel {
            InfoLine("Lowest MAE", bestMae?.let { "${it.model} · ${fmt(it.mae)}" })
            InfoLine("Lowest RMSE", bestRmse?.let { "${it.model} · ${fmt(it.rmse)}" })
            InfoLine("Evaluation period", d.evaluationPeriod)
            InfoLine("Evaluation samples", d.sampleCount?.toString())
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
