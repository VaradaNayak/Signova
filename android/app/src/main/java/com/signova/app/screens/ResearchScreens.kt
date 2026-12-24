package com.signova.app.screens

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.signova.app.components.*
import com.signova.app.data.models.*
import com.signova.app.ui.theme.*
import com.signova.app.util.BackendTimestamp
import java.util.Locale

@Composable private fun BackToResearch(back: () -> Unit) {
    Panel(Modifier.clickable(onClick = back)) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
            Text("←  Research menu", color = TextPrimary, fontWeight = FontWeight.Medium)
            Text("Back", color = Cyan, fontSize = 11.sp)
        }
    }
}

private fun researchNumber(value: Double?): String = value?.let { String.format(Locale.US, "%.4f", it) } ?: "Not available"

@Composable fun ResearchHubScreen(state: LoadState<ResearchHubData>, retry: () -> Unit, open: (String) -> Unit) = Page(
    "Research", "Controlled datasets, methods, and saved experiment results", retry
) {
    LaunchedEffect(Unit) { retry() }
    StateContent(state, retry) { data ->
        Panel {
            Text("Research catalog", color = TextPrimary, fontWeight = FontWeight.SemiBold, fontSize = 16.sp)
            Spacer(Modifier.height(8.dp))
            Text("${data.models.models.size} models · ${data.scenarios.scenarios.size} scenarios · ${data.datasets.total} controlled datasets", color = Cyan, fontSize = 13.sp)
            Spacer(Modifier.height(8.dp))
            Text("Features: ${data.models.features.joinToString()}", color = TextMuted, fontSize = 11.sp)
            Text("Target: ${data.models.target} · relationship feature: ${data.models.primaryRelationshipFeature}", color = TextMuted, fontSize = 11.sp)
        }
        SectionTitle("Models")
        data.models.models.forEach { model ->
            Panel {
                Text(model.label, color = TextPrimary, fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
                Spacer(Modifier.height(4.dp))
                Text(model.implementation, color = TextMuted, fontSize = 11.sp)
                Text(if (model.hasEvaluationResults) "Evaluation results available" else "Evaluation results not available", color = Cyan, fontSize = 10.sp, modifier = Modifier.padding(top = 5.dp))
            }
        }
        SectionTitle("C0–C4 controlled scenarios")
        data.scenarios.scenarios.forEach { scenario ->
            Panel {
                Text("${scenario.id} · ${scenario.label}", color = TextPrimary, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                Text(scenario.description, color = TextMuted, fontSize = 11.sp, modifier = Modifier.padding(top = 4.dp))
                Text("${scenario.datasetCount} datasets · seeds ${scenario.seeds.joinToString()}", color = Cyan, fontSize = 10.sp, modifier = Modifier.padding(top = 5.dp))
            }
        }
        SectionTitle("Research sections")
        listOf(
            "Scenario Experiments" to "scenarioExperiments",
            "Historical Predictions" to "predictions",
            "Early Warning System" to "earlyWarning",
            "False Alarm Analysis" to "falseAlarms",
            "Research Results" to "researchResults",
            "Experiment History" to "experimentHistory"
        ).forEach { (label, route) ->
            Panel(Modifier.clickable { open(route) }) {
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                    Text(label, color = TextPrimary, fontWeight = FontWeight.Medium)
                    Text("Open  →", color = Cyan)
                }
            }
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

@Composable fun ScenarioExperimentsScreen(
    state: LoadState<ScenarioExperimentCatalog>,
    execution: ExperimentExecutionState,
    retry: () -> Unit,
    run: (String, String, Int, String) -> Unit,
    showResult: (String) -> Unit
) = Page("Scenario Lab", "Explore a controlled model scenario", retry) {
    LaunchedEffect(Unit) { retry() }
    LaunchedEffect(execution.record?.experimentId) {
        execution.record?.experimentId?.let(showResult)
    }
    StateContent(state, retry) { catalog ->
        var model by rememberSaveable(catalog.models.models.map { it.id }) { mutableStateOf(catalog.models.models.firstOrNull()?.id.orEmpty()) }
        var scenario by rememberSaveable(catalog.scenarios.scenarios.map { it.id }) { mutableStateOf(catalog.scenarios.scenarios.firstOrNull()?.id.orEmpty()) }
        var strategy by rememberSaveable { mutableStateOf("Combined") }
        val availableSeeds = catalog.datasets.datasets.filter { it.scenario == scenario }.map { it.seed }.distinct().sorted()
        var seed by rememberSaveable(scenario) { mutableIntStateOf(availableSeeds.firstOrNull() ?: 42) }
        val selectedScenario = catalog.scenarios.scenarios.firstOrNull { it.id == scenario }
        val dataset = catalog.datasets.datasets.firstOrNull { it.scenario == scenario && it.seed == seed }
        SectionTitle("Choose a model")
        ChoiceRow("SUPPORTED MODELS", catalog.models.models.map { it.id to it.label }, model) { model = it }
        SectionTitle("Choose a scenario", "Select from scenarios provided by SIGNOVA")
        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            catalog.scenarios.scenarios.forEach { option ->
                FilterChip(selected = scenario == option.id, onClick = { scenario = option.id }, label = { Text(option.id, fontWeight = FontWeight.SemiBold) })
            }
        }
        selectedScenario?.let { Text(selectedScenario.label, color = TextPrimary, fontSize = 16.sp, fontWeight = FontWeight.SemiBold) }
        selectedScenario?.description?.let { Text(it, color = TextMuted, fontSize = 12.sp, lineHeight = 18.sp) }
        SectionTitle("Detection approach")
        SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
            listOf("Relationship", "Performance", "Combined").forEachIndexed { index, label ->
                SegmentedButton(strategy == label, { strategy = label }, SegmentedButtonDefaults.itemShape(index, 3), label = { Text(label, fontSize = 10.sp) })
            }
        }
        if (availableSeeds.isNotEmpty()) ChoiceRow("DATA VARIANT", availableSeeds.map { it.toString() to "Variant $it" }, seed.toString()) { seed = it.toIntOrNull() ?: seed }
        if (dataset == null) StateMessage("Scenario data unavailable", "No backend dataset matches this selection. Choose another variant or retry.", retry)
        Spacer(Modifier.height(4.dp))
        Button(onClick = { run(model, scenario, seed, strategy) }, enabled = !execution.running && model.isNotBlank() && scenario.isNotBlank() && dataset != null, modifier = Modifier.fillMaxWidth().height(54.dp), shape = RoundedCornerShape(16.dp)) {
            Text(if (execution.running) "Running scenario…" else "Run scenario", fontWeight = FontWeight.SemiBold)
        }
        if (execution.running) {
            Spacer(Modifier.height(10.dp))
            LinearProgressIndicator(Modifier.fillMaxWidth(), color = Cyan)
            Text("SIGNOVA is evaluating this scenario with the selected model.", color = TextMuted, fontSize = 11.sp)
        }
        execution.error?.let { message ->
            Panel {
                Text("Scenario could not be completed", color = Red, fontWeight = FontWeight.SemiBold)
                Text(message, color = TextMuted, fontSize = 11.sp, modifier = Modifier.padding(top = 4.dp))
                OutlinedButton(onClick = { run(model, scenario, seed, strategy) }, enabled = !execution.running, modifier = Modifier.padding(top = 8.dp)) { Text("Try again") }
            }
        }
    }
}

@Composable fun ExperimentConclusionScreen(id: String, state: LoadState<ExperimentRecord>, retry: () -> Unit, back: () -> Unit) = Page(
    "Scenario conclusion", "Evidence from the completed backend run", retry
) {
    StateContent(state, retry) { record ->
        val result = record.result
        if (result == null) {
            StateMessage("Result unavailable", record.error ?: "This saved run does not include a completed result.", retry)
        } else {
            val summary = result.summary
            val metrics = result.predictionMetrics
            Text("SCENARIO TESTED", color = Cyan, fontSize = 10.sp, fontWeight = FontWeight.Bold, letterSpacing = 1.2.sp)
            Text(record.configuration.scenarioName, color = TextPrimary, fontSize = 22.sp, fontWeight = FontWeight.Bold)
            Text("${record.configuration.model} · ${record.configuration.strategy} approach", color = TextMuted, fontSize = 12.sp)
            Panel {
                Text("SIGNOVA conclusion", color = TextMuted, fontSize = 11.sp)
                Text(if (summary.detected) "The selected approach detected a change." else "The selected approach did not detect a change.", color = TextPrimary, fontSize = 18.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.padding(top = 5.dp))
                Text("Based on the backend result for this controlled scenario.", color = TextMuted, fontSize = 11.sp, modifier = Modifier.padding(top = 5.dp))
            }
            SectionTitle("Model performance", "Actual scenario evaluation measurements")
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                MetricCard("MAE", researchNumber(metrics.mae), "Mean absolute error", Blue, Modifier.weight(1f))
                MetricCard("RMSE", researchNumber(metrics.rmse), "Root mean squared error", Cyan, Modifier.weight(1f))
            }
            val errorHistory = result.monitoring.mapNotNull { point -> point.rollingMae?.let { SeriesPoint(point.observation.toString(), it) } }
            if (errorHistory.isNotEmpty()) {
                Text("Shows how prediction error changes through this run.", color = TextMuted, fontSize = 11.sp)
                LineChart("Prediction error", listOf("MAE" to errorHistory), description = "Actual mean absolute error throughout this run.", xAxisLabel = "Observation")
            }
            val relationshipHistory = result.monitoring.mapNotNull { point -> point.relationshipSlopeDeviation?.let { SeriesPoint(point.observation.toString(), it) } }
            if (relationshipHistory.isNotEmpty()) {
                Text("Backend-measured deviation from the baseline relationship.", color = TextMuted, fontSize = 11.sp)
                LineChart("Relationship deviation", listOf("Deviation" to relationshipHistory), description = "Measured change relative to the backend baseline relationship.", xAxisLabel = "Observation")
            }
            var expanded by rememberSaveable(id) { mutableStateOf(false) }
            TextButton(onClick = { expanded = !expanded }) { Text(if (expanded) "Hide technical details" else "Technical details") }
            if (expanded) Panel {
                Text("Run status · ${record.status}", color = TextPrimary, fontSize = 12.sp)
                Text("Completed · ${BackendTimestamp.format(record.completedAt) ?: "Time unavailable"}", color = TextMuted, fontSize = 11.sp)
                Text("Detection delay · ${summary.detectionDelay?.let { researchNumber(it) } ?: "Not available"} observations", color = TextMuted, fontSize = 11.sp)
                Text("Alerts · ${summary.totalAlerts} · Before change · ${summary.falseAlertsBeforeChange}", color = TextMuted, fontSize = 11.sp)
                Text("Change point · ${summary.changePoint} · Detection observation · ${summary.detectionObservation?.toString() ?: "Not available"}", color = TextMuted, fontSize = 11.sp)
                Text("R² · ${researchNumber(metrics.r2)} · Baseline relationship slope · ${researchNumber(summary.baselineRelationshipSlope)}", color = TextMuted, fontSize = 11.sp)
                Text("Relationship threshold · ${researchNumber(summary.relationshipThreshold)} · Performance threshold · ${researchNumber(summary.performanceThreshold)}", color = TextMuted, fontSize = 11.sp)
            }
        }
    }
}

@Composable fun EarlyWarningScreen(state: LoadState<EarlyWarningData>, retry: () -> Unit, back: () -> Unit, select: (MonitorSelection) -> Unit) = Page(
    "Early Warning System", "Relationship, performance, and combined detector results", retry
) {
    RefreshWhileVisible(retry)
    BackToResearch(back)
    StateContent(state, retry) { data ->
        val selection = data.selection
        val availableSeeds = data.datasets.datasets.filter { it.scenario == selection.scenario }.map { it.seed }.distinct().sorted()
        Panel {
            SectionTitle("Benchmark selection", "These are precomputed controlled traces, not live ground-truth inputs")
            Spacer(Modifier.height(8.dp))
            ChoiceRow("MODEL", data.models.models.map { it.id to it.label }, selection.model) { select(selection.copy(model = it)) }
            Spacer(Modifier.height(6.dp))
            ChoiceRow("SCENARIO", data.scenarios.scenarios.map { it.id to "${it.id} · ${it.label}" }, selection.scenario) { scenario ->
                val seeds = data.datasets.datasets.filter { it.scenario == scenario }.map { it.seed }.distinct().sorted()
                select(selection.copy(scenario = scenario, seed = seeds.firstOrNull() ?: selection.seed))
            }
            Spacer(Modifier.height(6.dp))
            ChoiceRow("SEED", availableSeeds.map { it.toString() to "Seed $it" }, selection.seed.toString()) { select(selection.copy(seed = it.toIntOrNull() ?: selection.seed)) }
            data.datasets.datasets.firstOrNull { it.scenario == selection.scenario && it.seed == selection.seed }?.let { dataset ->
                Text("${dataset.file} · ${dataset.rows} observations", color = TextMuted, fontSize = 10.sp, modifier = Modifier.padding(top = 6.dp))
            }
        }
        val relationshipLast = data.relationshipTrace.items.lastOrNull()
        val performanceLast = data.performanceTrace.items.lastOrNull()
        val combinedLast = data.combinedTrace.items.lastOrNull()
        SectionTitle("Three monitoring decisions", "Status at the last available observation in this benchmark trace")
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf(
                "Relationship" to relationshipLast?.relationshipAlert,
                "Performance" to performanceLast?.performanceAlert,
                "Combined" to combinedLast?.combinedAlert
            ).forEach { (label, active) ->
                Panel(Modifier.weight(1f)) {
                    Text(label, color = TextMuted, fontSize = 10.sp)
                    Spacer(Modifier.height(6.dp))
                    StatusPill(when (active) { true -> "Alert"; false -> "No alert"; null -> "Unavailable" })
                }
            }
        }
        Panel {
            Text("Combined strategy rule", color = TextPrimary, fontWeight = FontWeight.SemiBold)
            Text("Combined Alert = Relationship Alert OR Performance Alert. The timeline below uses the stored combined output from the selected trace.", color = TextMuted, fontSize = 11.sp, modifier = Modifier.padding(top = 5.dp))
        }
        val changePoint = data.combinedTrace.monitoring.changePoint
        LineChart("Alert timeline · observation", listOf(
            "Relationship" to data.relationshipTrace.items.map { SeriesPoint(it.observation.toString(), if (it.relationshipAlert) 1.0 else 0.0) },
            "Performance" to data.performanceTrace.items.map { SeriesPoint(it.observation.toString(), if (it.performanceAlert) 1.0 else 0.0) },
            "Combined" to data.combinedTrace.items.map { SeriesPoint(it.observation.toString(), if (it.combinedAlert) 1.0 else 0.0) }
        ), markers = changePoint?.let { listOf(ChartMarker(it, "Benchmark change point")) }.orEmpty())
        SectionTitle("Strict scenario summary", "${selection.scenario} · ${selection.model} · stored cross-seed evaluation")
        val summaries = data.summaries.items.filter { it.scenario.substringBefore('_') == selection.scenario }
        summaries.forEach { row ->
            Panel {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text(row.strategy, color = TextPrimary, fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
                        Text("Detection ${row.detectionRate?.let { researchNumber(it * 100) + "%" } ?: "Unavailable"} · delay ${researchNumber(row.detectionDelay)} observations", color = Cyan, fontSize = 10.sp, modifier = Modifier.padding(top = 4.dp))
                    }
                    StatusPill(if (row.detectionRate == null) "Unavailable" else "Evaluated")
                }
                Text("Pre-change false-alarm episodes ${researchNumber(row.preChangeFalseAlarmEpisodes)} · new post-change episodes ${researchNumber(row.newPostChangeEpisodes)} · nuisance episodes ${researchNumber(row.nuisanceEpisodes)}", color = TextMuted, fontSize = 10.sp, modifier = Modifier.padding(top = 6.dp))
            }
        }
        SectionTitle("Recorded warning episodes", "${data.episodes.returned} of ${data.episodes.total} stored episodes")
        val episodes = data.episodes.items.filter { it.seed == selection.seed }
        if (episodes.isEmpty()) StateMessage("No recorded episodes for this seed", "The backend did not return episodes for seed ${selection.seed} in this scenario and model.", retry)
        episodes.forEach { episode ->
            var expanded by remember(episode.episodeNumber, episode.seed, episode.strategy) { mutableStateOf(false) }
            Panel(Modifier.clickable { expanded = !expanded }) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text("${episode.episodeClass} · ${episode.strategy}", color = TextPrimary, fontWeight = FontWeight.SemiBold, fontSize = 12.sp)
                        Text("Observations ${episode.startObservation}–${episode.endObservation} · ${episode.duration} observations", color = TextMuted, fontSize = 10.sp, modifier = Modifier.padding(top = 4.dp))
                    }
                    Text(if (expanded) "−" else "+", color = Cyan)
                }
                if (expanded) Text("Stored episode ${episode.episodeNumber} · seed ${episode.seed} · benchmark change point ${episode.changePoint}", color = TextMuted, fontSize = 10.sp, modifier = Modifier.padding(top = 8.dp))
            }
        }
    }
}

@Composable fun FalseAlarmScreen(state: LoadState<FalseAlarmData>, retry: () -> Unit, back: () -> Unit) = Page(
    "False Alarm Analysis", "Authentic stable and nuisance-scenario detector outcomes", retry
) {
    RefreshWhileVisible(retry)
    BackToResearch(back)
    StateContent(state, retry) { data ->
        val rows = data.results.items
        var scenario by rememberSaveable { mutableStateOf("All") }
        var model by rememberSaveable { mutableStateOf("All") }
        var strategy by rememberSaveable { mutableStateOf("All") }
        val scenarioOptions = listOf("All") + rows.map { it.scenario.substringBefore('_') }.distinct().sorted()
        val modelOptions = listOf("All") + rows.map { it.model }.distinct().sorted()
        val strategyOptions = listOf("All") + rows.map { it.strategy }.distinct().sorted()
        Panel {
            SectionTitle("Filter the stored evaluation", "Only C0 stable and C4 nuisance rows are supplied by this endpoint")
            Spacer(Modifier.height(8.dp))
            ChoiceRow("SCENARIO", scenarioOptions.map { it to it }, scenario) { scenario = it }
            ChoiceRow("MODEL", modelOptions.map { it to it }, model) { model = it }
            ChoiceRow("STRATEGY", strategyOptions.map { it to it }, strategy) { strategy = it }
        }
        val filtered = rows.filter {
            (scenario == "All" || it.scenario.substringBefore('_') == scenario) &&
                (model == "All" || it.model == model) &&
                (strategy == "All" || it.strategy == strategy)
        }
        SectionTitle("Stable-condition false alarms", "C0 measures alerting when the structural relationship is stable")
        val stableRows = filtered.filter { it.scenario.startsWith("C0") }
        if (stableRows.isEmpty()) StateMessage("No matching C0 rows", "The selected filters returned no stable-condition evaluation rows.", retry)
        else {
            MetricComparisonChart("Pre-change false-alarm episodes", stableRows.mapNotNull { row -> row.preChangeFalseAlarmEpisodes?.let { "${row.model} · ${row.strategy} · seed ${row.seed}" to it } }, lowerIsBetter = true)
            MetricComparisonChart("Pre-change false alarms per 1,000 observations", stableRows.mapNotNull { row -> row.falseAlarmsPer1000?.let { "${row.model} · ${row.strategy} · seed ${row.seed}" to it } }, lowerIsBetter = true)
        }
        SectionTitle("Nuisance variation", "C4 changes predictor distribution while the structural coefficient is retained")
        val nuisanceRows = filtered.filter { it.scenario.startsWith("C4") }
        if (nuisanceRows.isEmpty()) StateMessage("No matching C4 rows", "Select C4 or All to view the stored nuisance-scenario outputs.", retry)
        else {
            MetricComparisonChart("New post-change nuisance episodes", nuisanceRows.mapNotNull { row -> row.nuisanceEpisodes?.let { "${row.model} · ${row.strategy} · seed ${row.seed}" to it } }, lowerIsBetter = true)
            MetricComparisonChart("Preexisting episodes at change", nuisanceRows.mapNotNull { row -> row.preexistingAtChangeEpisodes?.let { "${row.model} · ${row.strategy} · seed ${row.seed}" to it } }, lowerIsBetter = true)
        }
        SectionTitle("Episode records", "Stored episode classifications; categories remain separate")
        val episodeRows = buildList {
            if (scenario == "All" || scenario == "C0") addAll(data.stableEpisodes.items)
            if (scenario == "All" || scenario == "C4") addAll(data.nuisanceEpisodes.items)
        }.filter { (model == "All" || it.model == model) && (strategy == "All" || it.strategy == strategy) }
        if (episodeRows.isEmpty()) Text("No episode records match these filters.", color = TextMuted, fontSize = 11.sp)
        episodeRows.take(100).forEach { episode ->
            var expanded by remember(episode.scenario, episode.seed, episode.strategy, episode.episodeNumber) { mutableStateOf(false) }
            Panel(Modifier.clickable { expanded = !expanded }) {
                Text("${episode.scenario.substringBefore('_')} · ${episode.episodeClass} · ${episode.strategy}", color = TextPrimary, fontWeight = FontWeight.SemiBold, fontSize = 11.sp)
                Text("Model ${episode.model} · seed ${episode.seed} · observations ${episode.startObservation}–${episode.endObservation} · ${episode.duration} observations", color = TextMuted, fontSize = 10.sp, modifier = Modifier.padding(top = 4.dp))
                if (expanded) Text("Stored episode ${episode.episodeNumber} · benchmark change point ${episode.changePoint}", color = Cyan, fontSize = 10.sp, modifier = Modifier.padding(top = 6.dp))
            }
        }
    }
}

@Composable fun ResearchResultsScreen(state: LoadState<ResearchResultsData>, retry: () -> Unit, back: () -> Unit) = Page(
    "Research Results", "Model evaluation and strict scenario-wise detection findings", retry
) {
    RefreshWhileVisible(retry)
    BackToResearch(back)
    StateContent(state, retry) { data ->
        var model by rememberSaveable { mutableStateOf("Ridge") }
        var strategy by rememberSaveable { mutableStateOf("Combined") }
        val models = data.scenarioResults.items.map { it.model }.distinct().sorted()
        val strategies = data.scenarioResults.items.map { it.strategy }.distinct().sorted()
        Panel {
            SectionTitle("Research question", "Can relationship and performance monitors identify reliability changes in controlled predictor–return data?")
            Text("The study compares relationship-only, performance-only, and combined strategies across stable, weakening, disappearing, reversing, and nuisance-variation scenarios.", color = TextMuted, fontSize = 11.sp, lineHeight = 17.sp, modifier = Modifier.padding(top = 6.dp))
            Text("Objectives: evaluate holdout prediction error, compare warning strategies, and measure detection delay, stable false alarms, and nuisance episodes.", color = TextMuted, fontSize = 11.sp, lineHeight = 17.sp, modifier = Modifier.padding(top = 5.dp))
            Spacer(Modifier.height(8.dp))
            ChoiceRow("MODEL", models.map { it to it }, model) { model = it }
            ChoiceRow("STRATEGY", strategies.map { it to it }, strategy) { strategy = it }
        }
        val summaries = data.scenarioResults.items.filter { it.model == model && it.strategy == strategy }.sortedBy { it.scenario }
        SectionTitle("Quantitative scenario results", "Stored backend summaries · ${data.scenarioResults.total} rows available")
        if (summaries.isEmpty()) StateMessage("No matching summaries", "The selected model and strategy have no scenario-summary rows.", retry)
        else {
            MetricComparisonChart("Detection rate by scenario · percent", summaries.mapNotNull { row -> row.detectionRate?.let { "${row.scenario} · ${row.model}" to (it * 100.0) } }, lowerIsBetter = false)
            MetricComparisonChart("Detection delay by scenario · observations", summaries.mapNotNull { row -> row.detectionDelay?.let { "${row.scenario} · ${row.model}" to it } }, lowerIsBetter = true)
            MetricComparisonChart("Pre-change false-alarm episodes", summaries.mapNotNull { row -> row.preChangeFalseAlarmEpisodes?.let { "${row.scenario} · ${row.model}" to it } }, lowerIsBetter = true)
            MetricComparisonChart("New post-change episodes", summaries.mapNotNull { row -> row.newPostChangeEpisodes?.let { "${row.scenario} · ${row.model}" to it } }, lowerIsBetter = false)
            MetricComparisonChart("Nuisance post-change episodes", summaries.filter { it.scenario.startsWith("C4") }.mapNotNull { row -> row.nuisanceEpisodes?.let { "${row.scenario} · ${row.model}" to it } }, lowerIsBetter = true)
            summaries.forEach { row ->
                Panel {
                    Text("${row.scenario} · ${row.model} · ${row.strategy}", color = TextPrimary, fontWeight = FontWeight.SemiBold, fontSize = 11.sp)
                    Text("Detection ${row.detectionRate?.let { researchNumber(it * 100) + "%" } ?: "Unavailable"} · delay ${researchNumber(row.detectionDelay)} observations · pre-change false-alarm episodes ${researchNumber(row.preChangeFalseAlarmEpisodes)}", color = Cyan, fontSize = 10.sp, modifier = Modifier.padding(top = 4.dp))
                    Text("Preexisting at change ${researchNumber(row.preexistingAtChangeEpisodes)} · new post-change ${researchNumber(row.newPostChangeEpisodes)} · nuisance episodes ${researchNumber(row.nuisanceEpisodes)}", color = TextMuted, fontSize = 10.sp, modifier = Modifier.padding(top = 4.dp))
                }
            }
            val evaluated = summaries.filter { it.detectionRate != null }
            val detectionCount = evaluated.count { (it.detectionRate ?: 0.0) > 0.0 }
            Panel {
                Text("Selected benchmark conclusion", color = TextPrimary, fontWeight = FontWeight.SemiBold)
                Text(
                    if (evaluated.isEmpty()) "Detection coverage is unavailable for this selection."
                    else "The stored detection rate is nonzero in $detectionCount of ${evaluated.size} selected scenario summaries. Review the per-scenario delay and false-alarm outputs above; this controlled result does not establish performance across all market regimes.",
                    color = TextMuted,
                    fontSize = 11.sp,
                    lineHeight = 17.sp,
                    modifier = Modifier.padding(top = 5.dp)
                )
            }
        }
        val modelEvaluations = data.modelMetrics.items.filter { it.model == model }
        SectionTitle("Prediction-model evaluation", "Chronological holdout metrics for $model")
        MetricComparisonChart("MAE by scenario and seed", modelEvaluations.mapNotNull { row -> row.mae?.let { "${row.scenario} · ${row.seed}" to it } }, lowerIsBetter = true)
        MetricComparisonChart("RMSE by scenario and seed", modelEvaluations.mapNotNull { row -> row.rmse?.let { "${row.scenario} · ${row.seed}" to it } }, lowerIsBetter = true)
        MetricComparisonChart("R² by scenario and seed", modelEvaluations.mapNotNull { row -> row.r2?.let { "${row.scenario} · ${row.seed}" to it } }, lowerIsBetter = false)
        Panel {
            Text("Evaluation limits", color = TextPrimary, fontWeight = FontWeight.SemiBold)
            Text("These are controlled, precomputed benchmark artifacts. They do not establish performance on every market regime. Negative R² values are retained and indicate performance below the evaluation baseline.", color = TextMuted, fontSize = 11.sp, lineHeight = 17.sp, modifier = Modifier.padding(top = 5.dp))
        }
        Panel {
            Text("CARM-HAC challenger", color = TextPrimary, fontWeight = FontWeight.SemiBold)
            Text("Comparison CSV artifacts exist locally, but the current app API does not expose them. No challenger metrics are shown here.", color = TextMuted, fontSize = 11.sp, lineHeight = 17.sp, modifier = Modifier.padding(top = 5.dp))
        }
    }
}

@Composable fun ExperimentHistoryScreen(
    state: LoadState<ExperimentHistoryResponse>,
    detail: LoadState<ExperimentRecord>,
    retry: () -> Unit,
    open: (String) -> Unit,
    closeDetail: () -> Unit,
    retryDetail: () -> Unit,
    back: () -> Unit
) = Page(
    "Experiment History", "Persisted execution configurations and genuine results", retry
) {
    RefreshWhileVisible(retry)
    StateContent(state, retry) { data ->
        var modelFilter by rememberSaveable { mutableStateOf("All") }
        var scenarioFilter by rememberSaveable { mutableStateOf("All") }
        var statusFilter by rememberSaveable { mutableStateOf("All") }
        var expandedId by rememberSaveable { mutableStateOf("") }
        val models = listOf("All") + data.items.map { it.configuration.model }.distinct().sorted()
        val scenarios = listOf("All") + data.items.map { it.configuration.scenario }.distinct().sorted()
        val statuses = listOf("All") + data.items.map { it.status }.distinct().sorted()
        Panel {
            SectionTitle("Filter saved runs", "${data.total} persisted experiment records")
            ChoiceRow("MODEL", models.map { it to it }, modelFilter) { modelFilter = it }
            ChoiceRow("SCENARIO", scenarios.map { it to it }, scenarioFilter) { scenarioFilter = it }
            ChoiceRow("STATUS", statuses.map { it to it }, statusFilter) { statusFilter = it }
        }
        val filteredRuns = data.items.filter {
            (modelFilter == "All" || it.configuration.model == modelFilter) &&
                (scenarioFilter == "All" || it.configuration.scenario == scenarioFilter) &&
                (statusFilter == "All" || it.status == statusFilter)
        }
        SectionTitle("Saved runs", "Showing ${filteredRuns.size} of ${data.total} records in the current page")
        filteredRuns.forEach { record ->
            val expanded = expandedId == record.experimentId
            Panel(Modifier.clickable { expandedId = if (expanded) "" else record.experimentId }) {
                Text("${record.configuration.model} · ${record.configuration.scenario} · seed ${record.configuration.seed}", color = TextPrimary, fontWeight = FontWeight.SemiBold, fontSize = 12.sp)
                    Text("${record.configuration.strategy} · ${record.status.uppercase()} · ${BackendTimestamp.format(record.createdAt) ?: "Date unavailable"}", color = Cyan, fontSize = 10.sp, modifier = Modifier.padding(top = 4.dp))
                Text("ID ${record.experimentId} · dataset ${record.configuration.dataset}", color = TextMuted, fontSize = 9.sp, modifier = Modifier.padding(top = 4.dp))
                record.error?.let { Text(it, color = Red, fontSize = 10.sp, modifier = Modifier.padding(top = 4.dp)) }
                if (expanded) {
                    HorizontalDivider(Modifier.padding(vertical = 8.dp), color = Border)
                    Text("Runner · ${record.configuration.runner}", color = TextMuted, fontSize = 10.sp)
                    Text("Features · ${record.configuration.features.joinToString()}", color = TextMuted, fontSize = 10.sp, modifier = Modifier.padding(top = 4.dp))
                    Text("Target · ${record.configuration.target} · relationship feature ${record.configuration.primaryRelationshipFeature}", color = TextMuted, fontSize = 10.sp, modifier = Modifier.padding(top = 4.dp))
                    record.result?.let { result ->
                        Text("Detection ${if (result.summary.detected) "observed" else "not observed"} · delay ${researchNumber(result.summary.detectionDelay)} observations · false alerts ${result.summary.falseAlertsBeforeChange}", color = TextPrimary, fontSize = 10.sp, modifier = Modifier.padding(top = 6.dp))
                    }
                    TextButton(onClick = { open(record.experimentId) }) { Text("Open saved result →") }
                } else {
                    Text("Tap to expand configuration", color = TextMuted, fontSize = 9.sp, modifier = Modifier.padding(top = 4.dp))
                }
            }
        }
    }
    if (detail !is LoadState.Empty) {
        SectionTitle("Reopened experiment")
        StateContent(detail, retryDetail) { record ->
            Panel {
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                    Text("${record.configuration.model} · ${record.configuration.scenario} · seed ${record.configuration.seed} · ${record.configuration.strategy}", color = TextPrimary, fontWeight = FontWeight.SemiBold, fontSize = 11.sp, modifier = Modifier.weight(1f))
                    TextButton(onClick = closeDetail) { Text("Close") }
                }
                Text("ID ${record.experimentId} · ${record.status.uppercase()} · completed ${BackendTimestamp.format(record.completedAt) ?: "Not available"}", color = TextMuted, fontSize = 9.sp)
                record.error?.let { Text("Saved error: $it", color = Red, fontSize = 10.sp, modifier = Modifier.padding(top = 6.dp)) }
                record.result?.let { result ->
                    HorizontalDivider(Modifier.padding(vertical = 8.dp), color = Border)
                    Text("Detection ${if (result.summary.detected) "observed" else "not observed"} · delay ${result.summary.detectionDelay?.let { researchNumber(it) } ?: "Not available"} · false alerts ${result.summary.falseAlertsBeforeChange}", color = TextPrimary, fontSize = 10.sp)
                    Text("MAE ${researchNumber(result.predictionMetrics.mae)} · RMSE ${researchNumber(result.predictionMetrics.rmse)} · R² ${researchNumber(result.predictionMetrics.r2)}", color = Cyan, fontSize = 10.sp, modifier = Modifier.padding(top = 4.dp))
                    LineChart("Saved rolling MAE", listOf("MAE" to result.monitoring.mapNotNull { point -> point.rollingMae?.let { SeriesPoint(point.observation.toString(), it) } }), Modifier.padding(top = 8.dp))
                    LineChart("Saved combined alert timeline", listOf("Alert" to result.monitoring.map { point -> SeriesPoint(point.observation.toString(), if (point.selectedAlert == true) 1.0 else 0.0) }))
                }
            }
        }
    }
}
