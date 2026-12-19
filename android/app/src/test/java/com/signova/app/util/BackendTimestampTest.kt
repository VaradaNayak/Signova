package com.signova.app.util

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test
import java.text.DateFormat
import java.time.Instant
import java.util.Date
import java.util.Locale
import java.util.TimeZone

class BackendTimestampTest {
    @Test
    fun utcTimestampFormatsInDeviceTimezone() {
        val originalZone = TimeZone.getDefault()
        val originalLocale = Locale.getDefault()
        try {
            TimeZone.setDefault(TimeZone.getTimeZone("GMT+05:30"))
            Locale.setDefault(Locale.US)
            val expected = DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT, Locale.US)
                .format(Date.from(Instant.parse("2026-12-10T18:30:00Z")))
            assertEquals(expected, BackendTimestamp.format("2026-12-10T18:30:00Z"))
        } finally {
            TimeZone.setDefault(originalZone)
            Locale.setDefault(originalLocale)
        }
    }

    @Test
    fun dateOnlyAndInvalidValuesAreHandledSafely() {
        assertNotNull(BackendTimestamp.format("2026-12-10"))
        assertNull(BackendTimestamp.format(null))
        assertNull(BackendTimestamp.format("not-a-timestamp"))
    }

    @Test
    fun formatsDatesEmbeddedInBackendSummary() {
        val formattedDate = BackendTimestamp.format("2026-08-06")
        assertEquals("Latest observation available $formattedDate.", BackendTimestamp.formatEmbedded("Latest observation available 2026-08-06."))
    }
}
