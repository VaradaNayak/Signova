package com.signova.app.util

import java.text.DateFormat
import java.text.ParsePosition
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

/** Formats backend ISO date/time values in the device locale and timezone. */
object BackendTimestamp {
    private val datePatterns = listOf("yyyy-MM-dd")
    private val dateTimePatterns = listOf(
        "yyyy-MM-dd'T'HH:mm:ss.SSSXXX",
        "yyyy-MM-dd'T'HH:mm:ssXXX",
        "yyyy-MM-dd'T'HH:mm:ss.SSSZ",
        "yyyy-MM-dd'T'HH:mm:ssZ",
        "yyyy-MM-dd'T'HH:mm:ss.SSS",
        "yyyy-MM-dd'T'HH:mm:ss"
    )

    fun format(value: String?): String? {
        val raw = value?.trim()?.takeIf { it.isNotEmpty() } ?: return null
        val dateOnly = raw.length == 10 && raw[4] == '-' && raw[7] == '-'
        val patterns = if (dateOnly) datePatterns else dateTimePatterns
        val parsed = patterns.firstNotNullOfOrNull { pattern -> parse(raw, pattern) } ?: return null
        val formatter = if (dateOnly) DateFormat.getDateInstance(DateFormat.MEDIUM, Locale.getDefault())
        else DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT, Locale.getDefault())
        formatter.timeZone = TimeZone.getDefault()
        return formatter.format(parsed)
    }

    fun formatPeriod(value: String?): String? {
        val raw = value?.trim()?.takeIf { it.isNotEmpty() } ?: return null
        val separator = " – "
        if (!raw.contains(separator)) return format(raw) ?: raw
        return raw.split(separator, limit = 2).joinToString(separator) { part -> format(part) ?: part }
    }

    fun formatEmbedded(value: String?): String? {
        val raw = value ?: return null
        val timestampPattern = Regex("\\d{4}-\\d{2}-\\d{2}(?:T\\d{2}:\\d{2}:\\d{2}(?:\\.\\d+)?(?:Z|[+-]\\d{2}:?\\d{2})?)?")
        return timestampPattern.replace(raw) { match -> format(match.value) ?: match.value }
    }

    private fun parse(raw: String, pattern: String): Date? {
        val parser = SimpleDateFormat(pattern, Locale.US).apply {
            isLenient = false
            if (!pattern.endsWith("X") && !pattern.endsWith("Z")) timeZone = TimeZone.getDefault()
        }
        val position = ParsePosition(0)
        val parsed = parser.parse(raw, position)
        return parsed?.takeIf { position.index == raw.length }
    }
}
