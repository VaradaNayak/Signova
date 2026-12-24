package com.signova.app.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.signova.app.data.models.SeriesPoint
import com.signova.app.screens.LoadState
import com.signova.app.ui.theme.*
import java.util.Locale

@Composable fun Panel(modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) {
    Column(modifier.fillMaxWidth().border(1.dp, Border, RoundedCornerShape(20.dp)).background(Card, RoundedCornerShape(20.dp)).padding(16.dp), content = content)
}

@Composable fun SectionTitle(title: String, subtitle: String? = null) {
    Text(title, fontSize = 18.sp, fontWeight = FontWeight.SemiBold, color = TextPrimary)
    if (subtitle != null) { Spacer(Modifier.height(4.dp)); Text(subtitle, fontSize = 12.sp, color = TextMuted) }
}

@Composable fun MetricCard(title: String, value: String, detail: String, accent: androidx.compose.ui.graphics.Color = Blue, modifier: Modifier = Modifier) {
    Panel(modifier) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(8.dp).background(accent, CircleShape))
            Spacer(Modifier.width(8.dp)); Text(title, fontSize = 12.sp, color = TextMuted)
        }
        Spacer(Modifier.height(12.dp)); Text(value, fontSize = 22.sp, fontWeight = FontWeight.Bold, color = TextPrimary)
        Spacer(Modifier.height(3.dp)); Text(detail, fontSize = 11.sp, color = TextMuted)
    }
}

@Composable fun StatusPill(status: String) {
    val tint = when {
        status.contains("critical", true) -> Red
        status.contains("warn", true) -> Amber
        status.contains("stable", true) || status.contains("healthy", true) -> Green
        else -> Cyan
    }
    Text(status.uppercase(), color = tint, fontSize = 9.sp, fontWeight = FontWeight.Bold,
        modifier = Modifier.background(tint.copy(alpha = .12f), RoundedCornerShape(50)).padding(horizontal = 9.dp, vertical = 5.dp))
}

@Composable fun LineChart(title: String, series: List<Pair<String, List<SeriesPoint>>>, modifier: Modifier = Modifier) {
    var selected by remember(series) { mutableStateOf<Pair<String, SeriesPoint>?>(null) }
    Panel(modifier) {
        Text(title, fontWeight = FontWeight.SemiBold, color = TextPrimary, fontSize = 14.sp)
        Spacer(Modifier.height(10.dp))
        if (series.all { it.second.isEmpty() }) {
            Box(Modifier.fillMaxWidth().height(112.dp), Alignment.Center) { Text("No chart measurements available", color = TextMuted, fontSize = 12.sp) }
        } else {
            val colors = listOf(Blue, Cyan, Amber, Green)
            Canvas(Modifier.fillMaxWidth().height(112.dp).pointerInput(series) {
                detectTapGestures { tap ->
                    val points = series.firstOrNull()?.second.orEmpty()
                    if (points.isNotEmpty()) {
                        val fraction = ((tap.x - 34f) / (size.width - 42f)).coerceIn(0f, 1f)
                        val index = (fraction * (points.size - 1)).toInt()
                        selected = series.first().first to points[index]
                    }
                }
            }) {
                val left = 34f; val right = size.width - 8f; val top = 8f; val bottom = size.height - 22f
                val values = series.flatMap { it.second }.map { it.value }
                val min = minOf(0.0, values.minOrNull() ?: 0.0); val max = maxOf(0.01, values.maxOrNull() ?: 1.0)
                for (i in 0..3) {
                    val y = top + (bottom - top) * i / 3f
                    drawLine(Border, Offset(left, y), Offset(right, y), 1f)
                    val tick = max - (max - min) * i / 3.0
                    drawContext.canvas.nativeCanvas.drawText(String.format(Locale.US, "%.2f", tick), 0f, y + 4f, android.graphics.Paint().apply { color = android.graphics.Color.GRAY; textSize = 9f })
                }
                series.forEachIndexed { index, (_, points) ->
                    if (points.size > 1) {
                        val path = Path()
                        points.forEachIndexed { i, p ->
                            val x = left + (right - left) * i / (points.size - 1).toFloat()
                            val y = bottom - ((p.value - min) / (max - min)).toFloat() * (bottom - top)
                            if (i == 0) path.moveTo(x, y) else path.lineTo(x, y)
                        }
                        drawPath(path, colors[index % colors.size], style = androidx.compose.ui.graphics.drawscope.Stroke(width = 3f, cap = StrokeCap.Round))
                    }
                }
            }
            selected?.let { (name, point) -> Text("$name · ${point.date}: ${String.format(Locale.US, "%.4f", point.value)}", color = Cyan, fontSize = 10.sp, modifier = Modifier.padding(top = 3.dp)) }
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.padding(top = 6.dp)) {
                series.forEachIndexed { i, line ->
                    Row(verticalAlignment = Alignment.CenterVertically) { Box(Modifier.size(7.dp).background(colorsFor(i), CircleShape)); Spacer(Modifier.width(4.dp)); Text(line.first, color = TextMuted, fontSize = 10.sp) }
                }
            }
            val labels = series.firstOrNull()?.second?.let { listOf(it.firstOrNull()?.date, it.lastOrNull()?.date) } ?: emptyList()
            Row(Modifier.fillMaxWidth().padding(start = 34.dp), horizontalArrangement = Arrangement.SpaceBetween) { labels.filterNotNull().forEach { Text(it, color = TextMuted, fontSize = 9.sp) } }
        }
    }
}
private fun colorsFor(i: Int) = listOf(Blue, Cyan, Amber, Green)[i % 4]

@Composable fun <T> StateContent(state: LoadState<T>, onRetry: () -> Unit, content: @Composable (T) -> Unit) {
    when (state) {
        LoadState.Loading -> Panel { Text("Loading monitoring data…", color = TextMuted); Spacer(Modifier.height(12.dp)); LinearProgressIndicator(Modifier.fillMaxWidth(), color = Cyan) }
        LoadState.Empty -> StateMessage("No data available", "There are no measurements for this selection yet.", onRetry)
        is LoadState.Error -> StateMessage(if (state.unavailable) "Service unavailable" else "Couldn’t load data", state.message, onRetry)
        is LoadState.Success -> content(state.data)
    }
}

@Composable fun StateMessage(title: String, description: String, retry: () -> Unit) {
    Panel {
        Text(title, fontSize = 16.sp, fontWeight = FontWeight.SemiBold, color = TextPrimary)
        Spacer(Modifier.height(5.dp)); Text(description, fontSize = 12.sp, color = TextMuted)
        Spacer(Modifier.height(12.dp)); OutlinedButton(onClick = retry) { Text("Retry") }
    }
}

@Composable fun MetricComparisonChart(title: String, entries: List<Pair<String, Double>>, lowerIsBetter: Boolean) {
    Panel {
        Text(title, fontWeight = FontWeight.SemiBold, color = TextPrimary, fontSize = 14.sp)
        Spacer(Modifier.height(4.dp)); Text(if (lowerIsBetter) "Shorter bar indicates a smaller error" else "Values are shown on a shared scale", color = TextMuted, fontSize = 10.sp)
        Spacer(Modifier.height(12.dp))
        if (entries.isEmpty()) Text("No metric values available", color = TextMuted, fontSize = 11.sp)
        else {
            val max = entries.maxOf { kotlin.math.abs(it.second) }.coerceAtLeast(.000001)
            entries.forEach { (name, value) ->
                Row(Modifier.fillMaxWidth().padding(vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(name, color = TextMuted, fontSize = 9.sp, modifier = Modifier.width(112.dp), maxLines = 1)
                    Box(Modifier.weight(1f).height(8.dp).background(Elevated, RoundedCornerShape(8.dp))) {
                        Box(Modifier.fillMaxWidth((kotlin.math.abs(value) / max).toFloat().coerceIn(.02f, 1f)).fillMaxHeight().background(if (value < 0) Amber else Blue, RoundedCornerShape(8.dp)))
                    }
                    Text(String.format(Locale.US, "%.4f", value), color = TextPrimary, fontSize = 9.sp, modifier = Modifier.width(54.dp).padding(start = 7.dp))
                }
            }
        }
    }
}

@Composable fun DemoBanner() {
    Row(Modifier.fillMaxWidth().background(Blue.copy(alpha = .12f), RoundedCornerShape(12.dp)).padding(11.dp), verticalAlignment = Alignment.CenterVertically) {
        Text("DEMO MODE", color = Cyan, fontSize = 10.sp, fontWeight = FontWeight.Bold)
        Spacer(Modifier.width(8.dp)); Text("Illustrative preview values · not research results", color = TextMuted, fontSize = 10.sp)
    }
}
