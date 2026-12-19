package com.signova.app

import android.content.Context
import android.content.pm.PackageManager
import android.animation.ValueAnimator
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.core.tween
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.view.WindowCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.compose.*
import kotlinx.coroutines.launch
import com.signova.app.components.*
import com.signova.app.screens.*
import com.signova.app.ui.theme.*
import com.signova.app.util.AlertActivityFilter
import com.signova.app.util.BackendTimestamp

private enum class ThemePreference { SYSTEM, LIGHT, DARK }
private const val PREFS_NAME = "signova_preferences"
private const val THEME_KEY = "theme_preference"

private data class Destination(val route: String, val label: String, val glyph: String)
private data class DrawerGroup(val title: String, val destinations: List<Destination>)
private val primaryDestinations = listOf(
    Destination("dashboard", "Home", "⌂"),
    Destination("monitor", "Monitor", "◉"),
    Destination("scenarioExperiments", "Scenario Lab", "◇"),
    Destination("experimentHistory", "History", "◷")
)
private val drawerGroups = listOf(
    DrawerGroup("Overview", listOf(Destination("dashboard", "Dashboard", "⌂"))),
    DrawerGroup("Monitoring", listOf(
        Destination("relationships", "Relationship Monitoring", "⌁"),
        Destination("performance", "Performance Monitoring", "▥"),
        Destination("earlyWarning", "Early Warning", "⚑")
    )),
    DrawerGroup("Research", listOf(
        Destination("comparison", "Model Comparison", "⇄"),
        Destination("scenarioExperiments", "Scenario Experiments", "◇"),
        Destination("predictions", "Historical Predictions", "◷"),
        Destination("falseAlarms", "False Alarm Analysis", "!"),
        Destination("researchResults", "Research Results", "▤"),
        Destination("research", "Research Catalog", "⌕")
    )),
    DrawerGroup("Experiment Management", listOf(Destination("experimentHistory", "Experiment History", "◷"))),
    DrawerGroup("App", listOf(Destination("settings", "Settings", "⚙"), Destination("about", "About SIGNOVA", "ⓘ")))
)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            val context = androidx.compose.ui.platform.LocalContext.current
            var preference by remember {
                mutableStateOf(runCatching {
                    ThemePreference.valueOf(context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).getString(THEME_KEY, ThemePreference.SYSTEM.name)!!)
                }.getOrDefault(ThemePreference.SYSTEM))
            }
            val dark = when (preference) {
                ThemePreference.SYSTEM -> androidx.compose.foundation.isSystemInDarkTheme()
                ThemePreference.LIGHT -> false
                ThemePreference.DARK -> true
            }
            SideEffect {
                WindowCompat.getInsetsController(window, window.decorView).apply {
                    isAppearanceLightStatusBars = !dark
                    isAppearanceLightNavigationBars = !dark
                }
            }
            SIGNOVATheme(darkTheme = dark) {
                NetworkPermissionGate { requestNetworkAccess ->
                    SignovaApp(
                        themePreference = preference,
                        requestNetworkAccess = requestNetworkAccess,
                        onThemeChange = { selected ->
                            preference = selected
                            context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).edit().putString(THEME_KEY, selected.name).apply()
                        }
                    )
                }
            }
        }
    }
}

@Composable private fun NetworkPermissionGate(content: @Composable (requestNetworkAccess: ((Boolean) -> Unit) -> Unit) -> Unit) {
    val context = androidx.compose.ui.platform.LocalContext.current
    val required = Build.VERSION.SDK_INT >= 37
    var granted by remember {
        mutableStateOf(!required || context.checkSelfPermission("android.permission.ACCESS_LOCAL_NETWORK") == PackageManager.PERMISSION_GRANTED)
    }
    var pendingResult by remember { mutableStateOf<((Boolean) -> Unit)?>(null) }
    val permissionLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { result ->
        granted = result
        pendingResult?.invoke(result)
        pendingResult = null
    }
    content { onResolved ->
        if (!required || granted) onResolved(true)
        else {
            pendingResult = onResolved
            permissionLauncher.launch("android.permission.ACCESS_LOCAL_NETWORK")
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable private fun SignovaApp(
    themePreference: ThemePreference,
    requestNetworkAccess: ((Boolean) -> Unit) -> Unit,
    onThemeChange: (ThemePreference) -> Unit
) {
    val nav = rememberNavController()
    val hostActivity = androidx.compose.ui.platform.LocalContext.current as ComponentActivity
    val scenarioLabVm: ScenarioExperimentsViewModel = viewModel(viewModelStoreOwner = hostActivity)
    val entry by nav.currentBackStackEntryAsState()
    val current = entry?.destination?.route ?: "landing"
    val drawerState = rememberDrawerState(DrawerValue.Closed)
    val scope = rememberCoroutineScope()
    val inApp = current != "landing"
    val primaryRoutes = primaryDestinations.map { it.route }.toSet()
    val isPrimary = current in primaryRoutes
    val selectedRoute = if (current.startsWith("scenarioResult")) "scenarioExperiments" else current
    fun openDestination(route: String) {
        nav.navigate(route) {
            popUpTo("dashboard") { saveState = true }
            launchSingleTop = true
            restoreState = true
        }
        scope.launch { drawerState.close() }
    }

    ModalNavigationDrawer(
        drawerState = drawerState,
        gesturesEnabled = inApp,
        drawerContent = {
            ModalDrawerSheet(drawerContainerColor = Card) {
                Column(Modifier.fillMaxHeight().padding(horizontal = 14.dp)) {
                    Spacer(Modifier.height(28.dp))
                    BrandLockup()
                    Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) {
                        drawerGroups.forEach { group ->
                            Text(group.title.uppercase(), color = TextMuted, fontSize = 10.sp, fontWeight = FontWeight.Bold, letterSpacing = 1.2.sp, modifier = Modifier.padding(start = 13.dp, top = 20.dp, bottom = 6.dp))
                            group.destinations.forEach { destination ->
                                val selected = selectedRoute == destination.route
                                NavigationDrawerItem(
                                    label = { Text(destination.label, fontSize = 13.sp, fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal) },
                                    icon = { Text(destination.glyph, color = if (selected) Cyan else TextMuted, fontSize = 17.sp) },
                                    selected = selected,
                                    onClick = { openDestination(destination.route) },
                                    modifier = Modifier.padding(vertical = 1.dp),
                                    shape = RoundedCornerShape(14.dp),
                                    colors = NavigationDrawerItemDefaults.colors(selectedContainerColor = Elevated, selectedTextColor = TextPrimary, unselectedTextColor = TextMuted, selectedIconColor = Cyan, unselectedIconColor = TextMuted)
                                )
                            }
                        }
                    }
                    HorizontalDivider(color = Border)
                    Text("Model reliability, made clear.", color = TextMuted, fontSize = 11.sp, modifier = Modifier.padding(horizontal = 12.dp, vertical = 16.dp))
                }
            }
        }
    ) {
        Scaffold(
            containerColor = Ink,
            topBar = {
                if (inApp) {
                    TopAppBar(
                        title = { Text(routeTitle(current), fontWeight = FontWeight.SemiBold) },
                        navigationIcon = {
                            if (isPrimary) IconButton(onClick = { scope.launch { drawerState.open() } }) { Text("☰", color = TextPrimary, fontSize = 20.sp) }
                            else IconButton(onClick = { if (!nav.popBackStack()) openDestination("dashboard") }) { Text("←", color = TextPrimary, fontSize = 24.sp) }
                        },
                        actions = {
                            if (isPrimary) IconButton(onClick = { openDestination("settings") }) { Text("⚙", color = TextMuted, fontSize = 19.sp) }
                        },
                        colors = TopAppBarDefaults.topAppBarColors(containerColor = Ink, titleContentColor = TextPrimary)
                    )
                }
            },
            bottomBar = {
                if (isPrimary) NavigationBar(containerColor = Card, contentColor = TextPrimary) {
                    primaryDestinations.forEach { destination ->
                        val selected = current == destination.route
                        NavigationBarItem(
                            selected = selected,
                            onClick = { openDestination(destination.route) },
                            icon = { Text(destination.glyph, color = if (selected) Cyan else TextMuted, fontSize = 19.sp) },
                            label = { Text(destination.label, fontSize = 10.sp) },
                            colors = NavigationBarItemDefaults.colors(selectedIconColor = Cyan, selectedTextColor = Cyan, indicatorColor = Elevated, unselectedIconColor = TextMuted, unselectedTextColor = TextMuted)
                        )
                    }
                }
            }
        ) { padding ->
            NavHost(
                navController = nav,
                startDestination = "landing",
                modifier = Modifier.padding(padding),
                enterTransition = { fadeIn(tween(220)) + slideInHorizontally(tween(220)) { it / 24 } },
                exitTransition = { fadeOut(tween(160)) + slideOutHorizontally(tween(160)) { -it / 32 } },
                popEnterTransition = { fadeIn(tween(220)) + slideInHorizontally(tween(220)) { -it / 24 } },
                popExitTransition = { fadeOut(tween(160)) + slideOutHorizontally(tween(160)) { it / 32 } }
            ) {
                composable("landing") {
                    LandingScreen(themePreference, onThemeChange) {
                        requestNetworkAccess { granted ->
                            if (granted) nav.navigate("dashboard") {
                                popUpTo("landing") { inclusive = true }
                                launchSingleTop = true
                            }
                        }
                    }
                }
                composable("dashboard") {
                    val vm: DashboardViewModel = viewModel()
                    val relationshipVm: RelationshipViewModel = viewModel()
                    val performanceVm: PerformanceViewModel = viewModel()
                    DashboardScreen(
                        vm.state.collectAsState().value,
                        relationshipVm.state.collectAsState().value,
                        performanceVm.state.collectAsState().value,
                        vm::refresh,
                        relationshipVm::refresh,
                        performanceVm::refresh
                    ) { nav.navigate(it) { launchSingleTop = true } }
                }
                composable("relationships") {
                    val vm: RelationshipViewModel = viewModel()
                    val researchVm: RelationshipResearchViewModel = viewModel()
                    RelationshipScreen(vm.state.collectAsState().value, researchVm.state.collectAsState().value, { vm.refresh(); researchVm.refresh() }, researchVm::select)
                }
                composable("monitor") { MonitorHubScreen { route -> nav.navigate(route) { launchSingleTop = true } } }
                composable("performance") {
                    val vm: PerformanceViewModel = viewModel()
                    val researchVm: PerformanceResearchViewModel = viewModel()
                    PerformanceScreen(vm.state.collectAsState().value, researchVm.state.collectAsState().value, { vm.refresh(); researchVm.refresh() }, researchVm::select) { nav.navigate("comparison") { launchSingleTop = true } }
                }
                composable("predictions") {
                    val vm: PredictionsViewModel = viewModel()
                    PredictionsScreen(vm.state.collectAsState().value, vm::refresh)
                }
                composable("comparison") {
                    val vm: ComparisonViewModel = viewModel()
                    ComparisonScreen(vm.state.collectAsState().value, vm::refresh)
                }
                composable("research") {
                    val vm: ResearchHubViewModel = viewModel()
                    ResearchHubScreen(vm.state.collectAsState().value, vm::refresh) { route -> nav.navigate(route) { launchSingleTop = true } }
                }
                composable("scenarioExperiments") {
                    ScenarioExperimentsScreen(scenarioLabVm.catalog.collectAsState().value, scenarioLabVm.execution.collectAsState().value, scenarioLabVm::refresh, scenarioLabVm::run, { id -> nav.navigate("scenarioResult/$id") })
                }
                composable("scenarioResult/{experimentId}") { resultEntry ->
                    val id = resultEntry.arguments?.getString("experimentId").orEmpty()
                    val vm: ExperimentDetailViewModel = viewModel()
                    val execution = scenarioLabVm.execution.collectAsState().value
                    val preloadedRecord = execution.record?.takeIf { it.experimentId == id }
                    LaunchedEffect(id, preloadedRecord?.experimentId) { if (id.isNotBlank() && preloadedRecord == null) vm.open(id) }
                    val resultState = preloadedRecord?.let { LoadState.Success(it, fetchedAt = it.completedAt ?: it.createdAt) } ?: vm.state.collectAsState().value
                    ExperimentConclusionScreen(id, resultState, vm::retry) { nav.popBackStack() }
                }
                composable("earlyWarning") {
                    val vm: EarlyWarningViewModel = viewModel()
                    EarlyWarningScreen(vm.state.collectAsState().value, vm::refresh, { nav.popBackStack() }, vm::select)
                }
                composable("falseAlarms") {
                    val vm: FalseAlarmViewModel = viewModel()
                    FalseAlarmScreen(vm.state.collectAsState().value, vm::refresh) { nav.popBackStack() }
                }
                composable("researchResults") {
                    val vm: ResearchResultsViewModel = viewModel()
                    ResearchResultsScreen(vm.state.collectAsState().value, vm::refresh) { nav.popBackStack() }
                }
                composable("experimentHistory") {
                    val vm: ExperimentHistoryViewModel = viewModel()
                    val detailVm: ExperimentDetailViewModel = viewModel()
                    ExperimentHistoryScreen(vm.state.collectAsState().value, detailVm.state.collectAsState().value, vm::refresh, detailVm::open, detailVm::close, detailVm::retry) { nav.popBackStack() }
                }
                composable("settings") { SettingsScreen(themePreference, onThemeChange) { nav.navigate("about") } }
                composable("about") { AboutScreen() }
            }
        }
    }
}

private fun routeTitle(route: String): String = when (route) {
    "dashboard" -> "Overview"
    "monitor" -> "Monitor"
    "relationships" -> "Relationship Monitoring"
    "performance" -> "Performance Monitoring"
    "earlyWarning" -> "Early Warning"
    "falseAlarms" -> "False Alarm Analysis"
    "comparison" -> "Model Comparison"
    "predictions" -> "Historical Predictions"
    "scenarioExperiments" -> "Scenario Lab"
    "scenarioResult/{experimentId}" -> "Scenario Conclusion"
    "experimentHistory" -> "Experiment History"
    "researchResults" -> "Research Results"
    "research" -> "Research Catalog"
    "settings" -> "Settings"
    "about" -> "About SIGNOVA"
    else -> "SIGNOVA"
}

@Composable private fun MonitorHubScreen(openResearch: (String) -> Unit) {
    var section by rememberSaveable { mutableStateOf("Relationship") }
    val dashboardVm: DashboardViewModel = viewModel()
    val relationshipVm: RelationshipViewModel = viewModel()
    val performanceVm: PerformanceViewModel = viewModel()
    val dashboard = dashboardVm.state.collectAsState().value
    val relationship = relationshipVm.state.collectAsState().value
    val performance = performanceVm.state.collectAsState().value
    RefreshWhileVisible { dashboardVm.refresh(); relationshipVm.refresh(); performanceVm.refresh() }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 18.dp)) {
        Text("MONITOR", color = Cyan, fontSize = 10.sp, fontWeight = FontWeight.Bold, letterSpacing = 1.7.sp, modifier = Modifier.padding(top = 12.dp))
        Text("Model intelligence", color = TextPrimary, fontSize = 27.sp, fontWeight = FontWeight.Bold)
        Text("A clear view of relationship and performance changes.", color = TextMuted, fontSize = 12.sp)
        Spacer(Modifier.height(12.dp))
        when (dashboard) {
            LoadState.Loading -> LinearProgressIndicator(Modifier.fillMaxWidth(), color = Cyan)
            LoadState.Empty -> StateMessage("Overview unavailable", "The backend has not provided monitoring summary data.", dashboardVm::refresh)
            is LoadState.Error -> StateMessage(if (dashboard.unavailable) "Monitoring service unavailable" else "Couldn’t load overview", dashboard.message, dashboardVm::refresh)
            is LoadState.Success -> Panel {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text(dashboard.data.modelId ?: dashboard.data.ticker ?: "Monitored model", color = TextPrimary, fontSize = 15.sp, fontWeight = FontWeight.SemiBold)
                        Text("${dashboard.data.warningCount?.let { "$it warnings" } ?: "Warnings unavailable"} · ${BackendTimestamp.format(dashboard.data.updatedAt) ?: "Updated time unavailable"}", color = TextMuted, fontSize = 10.sp, modifier = Modifier.padding(top = 3.dp))
                    }
                    dashboard.data.overallStatus?.let { StatusPill(it) }
                }
            }
        }
        SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth().padding(vertical = 8.dp)) {
            listOf("Relationship", "Performance", "Alerts").forEachIndexed { index, label ->
                SegmentedButton(
                    selected = section == label,
                    onClick = { section = label },
                    shape = SegmentedButtonDefaults.itemShape(index, 3),
                    label = { Text(label, fontSize = 11.sp) }
                )
            }
        }
        androidx.compose.animation.AnimatedContent(section, label = "monitor-tab") { activeTab ->
            when (activeTab) {
                "Relationship" -> StateContent(relationship, relationshipVm::refresh) { data ->
                    if (data.predictors.isEmpty()) StateMessage("No relationship data", "The monitoring service returned no predictor history for this view.", relationshipVm::refresh)
                    else {
                        var predictorName by remember(data.predictors) { mutableStateOf(data.predictors.first().name) }
                        val predictor = data.predictors.firstOrNull { it.name == predictorName } ?: data.predictors.first()
                        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            data.predictors.forEach { item ->
                                FilterChip(selected = predictor.name == item.name, onClick = { predictorName = item.name }, label = { Text(item.name.replace('_', ' '), fontSize = 10.sp) })
                            }
                        }
                        Row(Modifier.fillMaxWidth().padding(vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                            Column(Modifier.weight(1f)) {
                                Text("${predictor.name.replace('_', ' ')} relationship", color = TextPrimary, fontSize = 16.sp, fontWeight = FontWeight.SemiBold)
                                Text("${predictor.currentValue?.let { String.format(java.util.Locale.US, "%.4f", it) } ?: "Current value unavailable"}${predictor.change?.let { " · change ${String.format(java.util.Locale.US, "%+.4f", it)}" } ?: ""}", color = TextMuted, fontSize = 11.sp)
                            }
                            predictor.status?.let { StatusPill(it) }
                        }
                        Text("Observed predictor–outcome relationship across the available monitoring period.", color = TextMuted, fontSize = 11.sp)
                        if (predictor.history.isNotEmpty()) LineChart(
                            "Relationship stability", listOf(predictor.name to predictor.history),
                            description = "Observed predictor–outcome relationship across the available period."
                        )
                        else StateMessage("Trend unavailable", "No historical points were returned for this predictor.", relationshipVm::refresh)
                        predictor.detectedAt?.let { Text("Last backend detection · ${BackendTimestamp.format(it) ?: "Date unavailable"}", color = TextMuted, fontSize = 10.sp) }
                        TextButton(onClick = { openResearch("relationships") }) { Text("Detailed relationship analysis →") }
                    }
                }
                "Performance" -> StateContent(performance, performanceVm::refresh) { data ->
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        Column(Modifier.weight(1f)) {
                            Text("Model performance", color = TextPrimary, fontSize = 16.sp, fontWeight = FontWeight.SemiBold)
                            Text(BackendTimestamp.formatEmbedded(data.evaluationSummary) ?: "Actual evaluation measurements from the monitoring service.", color = TextMuted, fontSize = 11.sp)
                        }
                        data.degradationIndicator?.let { StatusPill(it) }
                    }
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        Column(Modifier.weight(1f)) { Text("MAE", color = TextMuted, fontSize = 10.sp); Text(data.mae?.let { String.format(java.util.Locale.US, "%.4f", it) } ?: "—", color = TextPrimary, fontSize = 19.sp, fontWeight = FontWeight.SemiBold) }
                        Column(Modifier.weight(1f)) { Text("RMSE", color = TextMuted, fontSize = 10.sp); Text(data.rmse?.let { String.format(java.util.Locale.US, "%.4f", it) } ?: "—", color = TextPrimary, fontSize = 19.sp, fontWeight = FontWeight.SemiBold) }
                    }
                    if (data.maeHistory.isNotEmpty()) {
                        Text("How prediction error changes over time.", color = TextMuted, fontSize = 11.sp)
                        LineChart("Prediction error", listOf("MAE" to data.maeHistory), description = "Actual mean absolute error over the monitoring period.")
                    } else StateMessage("Performance trend unavailable", "The backend returned no time-series measurements for this period.", performanceVm::refresh)
                    Row {
                        TextButton(onClick = { openResearch("performance") }) { Text("Detailed performance →") }
                        TextButton(onClick = { openResearch("comparison") }) { Text("Compare models →") }
                    }
                }
                else -> {
                    val activities = when (dashboard) {
                        is LoadState.Success -> dashboard.data.activity
                        is LoadState.Error -> dashboard.data?.activity.orEmpty()
                        else -> emptyList()
                    }.filter(AlertActivityFilter::isAlert)
                    if (activities.isEmpty()) StateMessage("No recent alerts", "The backend has not returned any alert events for this period.", dashboardVm::refresh)
                    else activities.take(5).forEach { item ->
                        Column(Modifier.fillMaxWidth().padding(vertical = 9.dp)) {
                            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                                Text(item.title, color = TextPrimary, fontSize = 13.sp, fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f))
                                Text(BackendTimestamp.format(item.time) ?: "Date unavailable", color = TextMuted, fontSize = 10.sp)
                            }
                            Text(item.detail, color = TextMuted, fontSize = 11.sp, modifier = Modifier.padding(top = 3.dp))
                            HorizontalDivider(Modifier.padding(top = 10.dp), color = Border)
                        }
                    }
                    Text("Events and timestamps are supplied by the monitoring service.", color = TextMuted, fontSize = 10.sp)
                }
            }
        }
    }
}

@Composable private fun BrandLockup() {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(38.dp).background(Cyan, CircleShape), contentAlignment = Alignment.Center) {
            Text("S", color = Ink, fontSize = 21.sp, fontWeight = FontWeight.Black)
        }
        Spacer(Modifier.width(10.dp))
        Column {
            Text("SIGNOVA", color = TextPrimary, fontSize = 16.sp, fontWeight = FontWeight.Bold, letterSpacing = 1.3.sp)
            Text("RESEARCH INTELLIGENCE", color = TextMuted, fontSize = 8.sp, letterSpacing = .9.sp)
        }
    }
}

@Composable private fun LandingScreen(theme: ThemePreference, onThemeChange: (ThemePreference) -> Unit, enter: () -> Unit) {
    val motion = androidx.compose.animation.core.rememberInfiniteTransition(label = "landing-motion")
    val reduceMotion = Build.VERSION.SDK_INT >= 26 && !ValueAnimator.areAnimatorsEnabled()
    val phase = if (reduceMotion) 0f else {
        val animatedPhase by motion.animateFloat(
            initialValue = 0f, targetValue = (2f * Math.PI).toFloat(),
            animationSpec = androidx.compose.animation.core.infiniteRepeatable(
                animation = androidx.compose.animation.core.tween(18000, easing = androidx.compose.animation.core.LinearEasing)
            ), label = "orbit-phase"
        )
        animatedPhase
    }
    val drift = if (reduceMotion) 0f else phase
    val blue = Blue
    val cyan = Cyan
    val violet = Violet
    val orange = Magenta
    var showBrand by remember { mutableStateOf(false) }
    LaunchedEffect(Unit) { showBrand = true }
    BoxWithConstraints(Modifier.fillMaxSize().background(Ink)) {
        Canvas(Modifier.fillMaxSize()) {
            val center = Offset(size.width * .5f, size.height * .38f)
            val scale = minOf(size.width, size.height)
            drawCircle(blue.copy(alpha = .10f), scale * .48f, center.copy(y = center.y + scale * .12f))
            drawCircle(cyan.copy(alpha = .055f), scale * .34f, center)
            for (layer in 0..3) {
                val path = Path()
                val offset = layer * .12f
                for (step in 0..60) {
                    val x = size.width * step / 60f
                    val normalized = x / size.width
                    val wave = kotlin.math.sin(normalized * 5.2f + drift + offset).toFloat()
                    val y = center.y + wave * scale * (.12f + layer * .012f) + (layer - 1.5f) * scale * .035f
                    if (step == 0) path.moveTo(x, y) else path.lineTo(x, y)
                }
                val tint = listOf(blue, cyan, violet, orange)[layer]
                drawPath(path, tint.copy(alpha = .30f - layer * .035f), style = androidx.compose.ui.graphics.drawscope.Stroke(width = 1.4.dp.toPx(), cap = StrokeCap.Round))
            }
            for (i in 0..8) {
                val angle = i * .7f + drift * (if (i % 2 == 0) 1f else -.7f)
                val radius = scale * (.12f + (i % 3) * .035f)
                val point = Offset(center.x + kotlin.math.cos(angle) * radius, center.y + kotlin.math.sin(angle) * radius * .58f)
                drawCircle(if (i % 3 == 0) orange.copy(alpha = .7f) else cyan.copy(alpha = .7f), 2.2.dp.toPx(), point)
                drawLine(blue.copy(alpha = .12f), center, point, 1.dp.toPx())
            }
        }
        androidx.compose.animation.AnimatedVisibility(
            visible = showBrand,
            enter = androidx.compose.animation.fadeIn(androidx.compose.animation.core.tween(600)) +
                androidx.compose.animation.slideInVertically(androidx.compose.animation.core.tween(600)) { it / 16 }
        ) {
        Column(Modifier.fillMaxSize().padding(horizontal = 26.dp, vertical = 22.dp), verticalArrangement = Arrangement.SpaceBetween) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                BrandLockup()
                ThemeQuickToggle(theme, onThemeChange)
            }
            Column(Modifier.fillMaxWidth().padding(bottom = 20.dp), verticalArrangement = Arrangement.spacedBy(14.dp), horizontalAlignment = Alignment.Start) {
                Text("FINANCIAL MODEL INTELLIGENCE", color = Cyan, fontSize = 10.sp, fontWeight = FontWeight.Bold, letterSpacing = 1.8.sp)
                Text("Understand change.\nDetect risk. Stay ahead.", color = TextPrimary, fontSize = 32.sp, lineHeight = 39.sp, fontWeight = FontWeight.Bold)
                Text("Early detection of financial model failure under predictor–outcome relationship changes.", color = TextMuted, fontSize = 14.sp, lineHeight = 21.sp)
                Spacer(Modifier.height(8.dp))
                Button(onClick = enter, modifier = Modifier.fillMaxWidth().height(56.dp), shape = RoundedCornerShape(17.dp)) {
                    Text("Get started", fontWeight = FontWeight.SemiBold, fontSize = 15.sp)
                    Spacer(Modifier.width(8.dp)); Text("→", fontSize = 18.sp)
                }
                Text("A research workspace grounded in real backend data", color = TextMuted, fontSize = 10.sp)
            }
        }
        }
    }
}

@Composable private fun ThemeQuickToggle(theme: ThemePreference, onThemeChange: (ThemePreference) -> Unit) {
    TextButton(onClick = {
        onThemeChange(if (theme == ThemePreference.DARK) ThemePreference.LIGHT else ThemePreference.DARK)
    }) {
        Text(if (theme == ThemePreference.DARK) "☼  Light" else "☾  Dark", color = TextPrimary, fontSize = 12.sp)
    }
}

@Composable private fun SettingsScreen(theme: ThemePreference, onThemeChange: (ThemePreference) -> Unit, openAbout: () -> Unit) {
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(18.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
        Text("Appearance", color = TextPrimary, fontSize = 24.sp, fontWeight = FontWeight.Bold)
        Text("Choose how SIGNOVA should look on this device.", color = TextMuted, fontSize = 13.sp)
        Panel {
            ThemePreference.entries.forEach { choice ->
                Row(Modifier.fillMaxWidth().clickable { onThemeChange(choice) }.padding(vertical = 10.dp), verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text(choice.label(), color = TextPrimary, fontWeight = FontWeight.Medium)
                        Text(choice.description(), color = TextMuted, fontSize = 11.sp)
                    }
                    RadioButton(selected = theme == choice, onClick = { onThemeChange(choice) })
                }
            }
        }
        Panel(Modifier.clickable(onClick = openAbout)) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Column {
                    Text("About SIGNOVA", color = TextPrimary, fontWeight = FontWeight.SemiBold)
                    Text("Purpose, data source, and application details", color = TextMuted, fontSize = 11.sp)
                }
                Text("→", color = Cyan)
            }
        }
    }
}

@Composable private fun AboutScreen() {
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(18.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
        BrandLockup()
        Panel {
            Text("SIGNOVA — Early Detection of Failure in Machine Learning-Based Stock Selection Under Changing Predictor–Return Relationships", color = TextPrimary, fontSize = 18.sp, fontWeight = FontWeight.Bold, lineHeight = 24.sp)
            Spacer(Modifier.height(10.dp))
            Text("SIGNOVA is a research-oriented machine-learning model reliability monitoring system for studying predictor–future-return relationship changes, prediction performance, controlled scenarios, and early warning methods.", color = TextMuted, fontSize = 14.sp, lineHeight = 21.sp)
            HorizontalDivider(Modifier.padding(vertical = 12.dp), color = Border)
            Text("Data source", color = TextPrimary, fontWeight = FontWeight.SemiBold)
            Text("Dashboard and research results are requested from the configured FastAPI backend. Scenario runs use the backend experiment runner and saved history.", color = TextMuted, fontSize = 12.sp, lineHeight = 18.sp)
        }
    }
}

private fun ThemePreference.label() = when (this) {
    ThemePreference.SYSTEM -> "System default"
    ThemePreference.LIGHT -> "Light"
    ThemePreference.DARK -> "Dark"
}

private fun ThemePreference.description() = when (this) {
    ThemePreference.SYSTEM -> "Follow the device appearance setting"
    ThemePreference.LIGHT -> "Use a light appearance"
    ThemePreference.DARK -> "Use a dark appearance"
}
