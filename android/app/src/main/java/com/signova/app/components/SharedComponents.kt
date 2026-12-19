package com.signova.app.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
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
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.signova.app.data.models.SeriesPoint
import com.signova.app.screens.LoadState
import com.signova.app.ui.theme.*
import com.signova.app.util.BackendTimestamp
import java.util.Locale

@Composable fun Panel(modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) {
    val shape = RoundedCornerShape(20.dp)
    val edge = Brush.linearGradient(listOf(Cyan.copy(alpha = .28f), Violet.copy(alpha = .22f), Magenta.copy(alpha = .20f)))
    val fill = Brush.verticalGradient(listOf(Card, Card.copy(alpha = .94f)))
    Column(modifier.fillMaxWidth().border(1.dp, edge, shape).background(fill, shape).padding(16.dp), content = content)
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

data class ChartMarker(val observation: Int, val label: String)

@Composable fun LineChart(
    title: String,
    series: List<Pair<String, List<SeriesPoint>>>,
    modifier: Modifier = Modifier,
    markers: List<ChartMarker> = emptyList(),
    description: String? = null,
    xAxisLabel: String = "Time",
    yAxisLabel: String = "Value"
) {
    var selected by remember(series) { mutableStateOf<Pair<String, SeriesPoint>?>(null) }
    Panel(modifier) {
        Text(title, fontWeight = FontWeight.SemiBold, color = TextPrimary, fontSize = 14.sp)
        description?.let { Text(it, color = TextMuted, fontSize = 10.sp, modifier = Modifier.padding(top = 3.dp)) }
        Spacer(Modifier.height(10.dp))
        if (series.all { it.second.isEmpty() }) {
            Box(Modifier.fillMaxWidth().height(112.dp), Alignment.Center) { Text("No chart measurements available", color = TextMuted, fontSize = 12.sp) }
        } else {
            val colors = listOf(Cyan, Violet, Magenta, Blue)
            val gridColor = Border
            val axisTextColor = TextMuted.toArgb()
            val markerColor = Amber
            Canvas(Modifier.fillMaxWidth().height(150.dp).pointerInput(series, markers) {
                detectTapGestures { tap ->
                    val left = 40f; val right = size.width - 8f; val top = 10f; val bottom = size.height - 26f
                    val values = series.flatMap { it.second }.map { it.value }
                    val min = minOf(0.0, values.minOrNull() ?: 0.0)
                    val max = maxOf(0.01, values.maxOrNull() ?: 1.0)
                    val nearest = series.flatMap { (name, points) ->
                        points.mapIndexed { index, point ->
                            val x = left + (right - left) * index / (points.size - 1).coerceAtLeast(1).toFloat()
                            val y = bottom - ((point.value - min) / (max - min)).toFloat() * (bottom - top)
                            val dx = x - tap.x; val dy = y - tap.y
                            Triple(dx * dx + dy * dy, name, point)
                        }
                    }.minByOrNull { it.first }
                    if (nearest != null) {
                        selected = nearest.second to nearest.third
                    }
                }
            }) {
                val left = 40f; val right = size.width - 8f; val top = 10f; val bottom = size.height - 26f
                val values = series.flatMap { it.second }.map { it.value }
                val min = minOf(0.0, values.minOrNull() ?: 0.0); val max = maxOf(0.01, values.maxOrNull() ?: 1.0)
                for (i in 0..3) {
                    val y = top + (bottom - top) * i / 3f
                    drawLine(gridColor, Offset(left, y), Offset(right, y), 1f)
                    val tick = max - (max - min) * i / 3.0
                    drawContext.canvas.nativeCanvas.drawText(String.format(Locale.US, "%.2f", tick), 0f, y + 4f, android.graphics.Paint().apply { color = axisTextColor; textSize = 9f })
                }
                markers.forEach { marker ->
                    val points = series.firstOrNull()?.second.orEmpty()
                    val index = points.indexOfFirst { it.date.toIntOrNull() == marker.observation }
                    if (index >= 0 && points.size > 1) {
                        val x = left + (right - left) * index / (points.size - 1).toFloat()
                        drawLine(markerColor, Offset(x, top), Offset(x, bottom), 2f, pathEffect = PathEffect.dashPathEffect(floatArrayOf(6f, 5f)))
                    }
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
            selected?.let { (name, point) -> Text("$name · ${BackendTimestamp.format(point.date) ?: point.date}: ${String.format(Locale.US, "%.4f", point.value)}", color = Cyan, fontSize = 10.sp, modifier = Modifier.padding(top = 3.dp)) }
            markers.forEach { marker -> Text("${marker.label} · observation ${marker.observation}", color = Amber, fontSize = 9.sp, modifier = Modifier.padding(top = 3.dp)) }
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.padding(top = 6.dp)) {
                series.forEachIndexed { i, line ->
                    Row(verticalAlignment = Alignment.CenterVertically) { Box(Modifier.size(7.dp).background(colorsFor(i), CircleShape)); Spacer(Modifier.width(4.dp)); Text(line.first, color = TextMuted, fontSize = 10.sp) }
                }
            }
            val labels = series.firstOrNull()?.second?.let { listOf(it.firstOrNull()?.date, it.lastOrNull()?.date) } ?: emptyList()
            Row(Modifier.fillMaxWidth().padding(start = 34.dp), horizontalArrangement = Arrangement.SpaceBetween) { labels.filterNotNull().forEach { Text(BackendTimestamp.format(it) ?: it, color = TextMuted, fontSize = 9.sp) } }
            Row(Modifier.fillMaxWidth().padding(start = 34.dp, top = 3.dp), horizontalArrangement = Arrangement.SpaceBetween) {
                Text(yAxisLabel, color = TextMuted, fontSize = 8.sp)
                Text(xAxisLabel, color = TextMuted, fontSize = 8.sp)
            }
        }
    }
}
@Composable private fun colorsFor(i: Int) = listOf(Cyan, Violet, Magenta, Blue)[i % 4]

@Composable fun <T> StateContent(state: LoadState<T>, onRetry: () -> Unit, content: @Composable (T) -> Unit) {
    when (state) {
        LoadState.Loading -> Panel { Text("Loading monitoring data…", color = TextMuted); Spacer(Modifier.height(12.dp)); LinearProgressIndicator(Modifier.fillMaxWidth(), color = Cyan) }
        LoadState.Empty -> StateMessage("No data available", "There are no measurements for this selection yet.", onRetry)
        is LoadState.Error -> if (state.data == null) {
            StateMessage(if (state.unavailable) "Service unavailable" else "Couldn’t load data", state.message, onRetry)
        } else {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                StateMessage("Refresh failed · showing last loaded data", state.message, onRetry)
                content(state.data)
            }
        }
        is LoadState.Success -> Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text("Last successful fetch: ${BackendTimestamp.format(state.fetchedAt) ?: "time unavailable"}", color = TextMuted, fontSize = 10.sp)
            state.refreshError?.let { StateMessage("Refresh failed · showing last loaded data", it, onRetry) }
            content(state.data)
        }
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
    var selected by remember(title, entries) { mutableStateOf<Pair<String, Double>?>(null) }
    Panel {
        Text(title, fontWeight = FontWeight.SemiBold, color = TextPrimary, fontSize = 14.sp)
        Spacer(Modifier.height(4.dp)); Text(if (lowerIsBetter) "Shorter bar indicates a smaller error" else "Values are shown on a shared scale", color = TextMuted, fontSize = 10.sp)
        Spacer(Modifier.height(12.dp))
        if (entries.isEmpty()) Text("No metric values available", color = TextMuted, fontSize = 11.sp)
        else {
            val max = entries.maxOf { kotlin.math.abs(it.second) }.coerceAtLeast(.000001)
            entries.forEach { (name, value) ->
                Row(Modifier.fillMaxWidth().clickable { selected = name to value }.padding(vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(name, color = TextMuted, fontSize = 9.sp, modifier = Modifier.width(112.dp), maxLines = 1)
                    Box(Modifier.weight(1f).height(8.dp).background(Elevated, RoundedCornerShape(8.dp))) {
                        Box(Modifier.fillMaxWidth((kotlin.math.abs(value) / max).toFloat().coerceIn(.02f, 1f)).fillMaxHeight().background(if (value < 0) Amber else if (selected?.first == name) Cyan else Blue, RoundedCornerShape(8.dp)))
                    }
                    Text(String.format(Locale.US, "%.4f", value), color = TextPrimary, fontSize = 9.sp, modifier = Modifier.width(54.dp).padding(start = 7.dp))
                }
            }
            selected?.let { (name, value) ->
                Text("$name · ${String.format(Locale.US, "%.5f", value)}", color = Cyan, fontSize = 10.sp, modifier = Modifier.padding(top = 5.dp))
            }
        }
    }
}
