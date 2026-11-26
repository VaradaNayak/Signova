package com.signova.app.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable

private val SignovaColors = darkColorScheme(
    primary = Blue, secondary = Cyan, tertiary = Green,
    background = Ink, surface = Card, surfaceVariant = Elevated,
    onPrimary = TextPrimary, onSecondary = Ink, onBackground = TextPrimary,
    onSurface = TextPrimary, onSurfaceVariant = TextMuted,
    outline = Border, error = Red
)

@Composable
fun SIGNOVATheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = SignovaColors, typography = Typography, content = content)
}
