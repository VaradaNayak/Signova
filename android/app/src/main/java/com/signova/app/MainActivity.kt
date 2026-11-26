package com.signova.app

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.compose.*
import com.signova.app.screens.*
import com.signova.app.ui.theme.*

private data class Destination(val route: String, val label: String, val glyph: String)
private val destinations = listOf(
    Destination("dashboard", "Dashboard", "⌂"), Destination("relationships", "Monitor", "◎"),
    Destination("performance", "Performance", "▥"), Destination("predictions", "Predictions", "↗"),
    Destination("comparison", "Comparison", "⇄")
)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        window.statusBarColor = android.graphics.Color.rgb(11, 18, 32)
        window.navigationBarColor = android.graphics.Color.rgb(11, 18, 32)
        window.decorView.systemUiVisibility = 0
        setContent { SIGNOVATheme { SignovaApp() } }
    }
}

@Composable private fun SignovaApp() {
    val nav = rememberNavController()
    val entry by nav.currentBackStackEntryAsState()
    val current = entry?.destination?.route ?: "dashboard"
    Scaffold(
        containerColor = Ink,
        bottomBar = {
            NavigationBar(containerColor = Card, contentColor = TextMuted) {
                destinations.forEach { destination ->
                    val selected = current == destination.route
                    NavigationBarItem(
                        selected = selected,
                        onClick = { nav.navigate(destination.route) {
                            popUpTo(nav.graph.findStartDestination().id) { saveState = true }
                            launchSingleTop = true
                            restoreState = true
                        } },
                        icon = { Text(destination.glyph, color = if (selected) Cyan else TextMuted) },
                        label = { Text(destination.label) },
                        colors = NavigationBarItemDefaults.colors(selectedIconColor = Cyan, selectedTextColor = Cyan, indicatorColor = Elevated, unselectedIconColor = TextMuted, unselectedTextColor = TextMuted)
                    )
                }
            }
        }
    ) { padding ->
        NavHost(navController = nav, startDestination = "dashboard", modifier = Modifier.padding(padding)) {
            composable("dashboard") {
                val vm: DashboardViewModel = viewModel()
                DashboardScreen(vm.state.collectAsState().value, vm::refresh) { nav.navigate(it) { launchSingleTop = true } }
            }
            composable("relationships") {
                val vm: RelationshipViewModel = viewModel()
                RelationshipScreen(vm.state.collectAsState().value, vm::refresh)
            }
            composable("performance") {
                val vm: PerformanceViewModel = viewModel()
                PerformanceScreen(vm.state.collectAsState().value, vm::refresh) { nav.navigate("comparison") { launchSingleTop = true } }
            }
            composable("predictions") {
                val vm: PredictionsViewModel = viewModel()
                PredictionsScreen(vm.state.collectAsState().value, vm::refresh)
            }
            composable("comparison") {
                val vm: ComparisonViewModel = viewModel()
                ComparisonScreen(vm.state.collectAsState().value, vm::refresh)
            }
        }
    }
}
