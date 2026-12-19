package com.signova.app.network

import android.util.Log
import okhttp3.Interceptor
import okhttp3.OkHttpClient
import okhttp3.Response
import retrofit2.Retrofit
import retrofit2.converter.gson.GsonConverterFactory
import java.net.Proxy
import java.util.concurrent.TimeUnit

/** Shared direct HTTP client for the Android emulator -> host backend connection. */
object RetrofitClient {
    private const val TAG = "SIGNOVA-HTTP"

    private val diagnosticInterceptor = Interceptor { chain ->
        val request = chain.request()
        val started = System.nanoTime()
        Log.i(TAG, "--> ${request.method} ${request.url}")
        try {
            val response = chain.proceed(request)
            val elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - started)
            Log.i(TAG, "<-- ${response.code} ${request.url} (${elapsedMs}ms; ${response.header("content-length") ?: "unknown"} bytes)")
            response
        } catch (e: Exception) {
            val elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - started)
            Log.e(TAG, "<-- FAILED ${request.url} (${elapsedMs}ms): ${e.javaClass.simpleName}: ${e.message}", e)
            throw e
        }
    }

    private val client = OkHttpClient.Builder()
        // Emulator Chrome can honor a configured proxy; this app's local host route must be direct.
        .proxy(Proxy.NO_PROXY)
        .addInterceptor(diagnosticInterceptor)
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(20, TimeUnit.SECONDS)
        .callTimeout(30, TimeUnit.SECONDS)
        .retryOnConnectionFailure(true)
        .build()

    val service: ApiService by lazy {
        Retrofit.Builder()
            .baseUrl(ApiConstants.BASE_URL)
            .client(client)
            .addConverterFactory(GsonConverterFactory.create())
            .build()
            .create(ApiService::class.java)
    }
}
