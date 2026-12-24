package com.signova.app.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val DarkInk = Color(0xFF05060A)
private val DarkCard = Color(0xFF0D1018)
private val DarkElevated = Color(0xFF171B27)
private val DarkBlue = Color(0xFF7862FF)
private val DarkCyan = Color(0xFF27E5F2)
private val DarkViolet = Color(0xFFB35CFF)
private val DarkMagenta = Color(0xFFFF45D4)
private val DarkOrange = Color(0xFFFF45D4)
private val DarkText = Color(0xFFF3F7FF)
private val DarkMuted = Color(0xFF91A2BA)
private val DarkGreen = Color(0xFF25C6A0)
private val DarkAmber = Color(0xFFF5B84B)
private val DarkRed = Color(0xFFF06470)
private val DarkBorder = Color(0xFF28243B)

private val LightInk = Color(0xFFF7F8FC)
private val LightCard = Color(0xFFFFFFFF)
private val LightElevated = Color(0xFFEAF0F7)
private val LightBlue = Color(0xFF6952E8)
private val LightCyan = Color(0xFF008FA3)
private val LightViolet = Color(0xFF8246C9)
private val LightMagenta = Color(0xFFC02691)
private val LightOrange = Color(0xFFC02691)
private val LightText = Color(0xFF142033)
private val LightMuted = Color(0xFF526178)
private val LightGreen = Color(0xFF15803D)
private val LightAmber = Color(0xFFB45309)
private val LightRed = Color(0xFFB91C1C)
private val LightBorder = Color(0xFFD5DFEB)

// Semantic values are read from the active Material theme so existing screens and charts
// switch palettes together when the user changes appearance.
val Ink: Color @Composable get() = MaterialTheme.colorScheme.background
val Card: Color @Composable get() = MaterialTheme.colorScheme.surface
val Elevated: Color @Composable get() = MaterialTheme.colorScheme.surfaceVariant
val Blue: Color @Composable get() = MaterialTheme.colorScheme.primary
val Cyan: Color @Composable get() = MaterialTheme.colorScheme.secondary
val Violet: Color @Composable get() = if (MaterialTheme.colorScheme.background == DarkInk) DarkViolet else LightViolet
val Magenta: Color @Composable get() = if (MaterialTheme.colorScheme.background == DarkInk) DarkMagenta else LightMagenta
val OrangeAccent: Color @Composable get() = if (MaterialTheme.colorScheme.background == DarkInk) DarkOrange else LightOrange
val TextPrimary: Color @Composable get() = MaterialTheme.colorScheme.onSurface
val TextMuted: Color @Composable get() = MaterialTheme.colorScheme.onSurfaceVariant
val Green: Color @Composable get() = MaterialTheme.colorScheme.tertiary
val Amber: Color @Composable get() = if (MaterialTheme.colorScheme.background == DarkInk) DarkAmber else LightAmber
val Red: Color @Composable get() = MaterialTheme.colorScheme.error
val Border: Color @Composable get() = MaterialTheme.colorScheme.outlineVariant

internal val SignovaDarkColors = androidx.compose.material3.darkColorScheme(
    primary = DarkBlue, secondary = DarkCyan, tertiary = DarkGreen,
    background = DarkInk, surface = DarkCard, surfaceVariant = DarkElevated,
    onPrimary = DarkText, onSecondary = DarkInk, onBackground = DarkText,
    onSurface = DarkText, onSurfaceVariant = DarkMuted,
    outline = DarkBorder, outlineVariant = DarkBorder, error = DarkRed
)

internal val SignovaLightColors = androidx.compose.material3.lightColorScheme(
    primary = LightBlue, secondary = LightCyan, tertiary = LightGreen,
    background = LightInk, surface = LightCard, surfaceVariant = LightElevated,
    onPrimary = Color.White, onSecondary = Color.White, onBackground = LightText,
    onSurface = LightText, onSurfaceVariant = LightMuted,
    outline = LightBorder, outlineVariant = LightBorder, error = LightRed
)
