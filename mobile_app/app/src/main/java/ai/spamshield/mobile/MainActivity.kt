package ai.spamshield.mobile

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.text.DateFormat
import java.util.Date
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private lateinit var status: TextView
    private lateinit var history: TextView
    private lateinit var sampleInput: EditText
    private val worker = Executors.newSingleThreadExecutor()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(28, 32, 28, 32)
            setBackgroundColor(0xFF0B1220.toInt())
        }
        val title = TextView(this).apply {
            text = "SpamShield AI"
            textSize = 28f
            setTextColor(0xFFFFFFFF.toInt())
        }
        status = TextView(this).apply {
            textSize = 15f
            setTextColor(0xFFCBD5E1.toInt())
            setPadding(0, 16, 0, 12)
            text = "Loading the bundled local model…"
        }
        val permissionButton = Button(this).apply {
            text = "Enable SMS monitoring"
            setOnClickListener { requestSmsAccess() }
        }
        val sampleTitle = sectionTitle("On-device model check")
        sampleInput = EditText(this).apply {
            hint = "Enter a sample message to classify"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
            minLines = 2
        }
        val testButton = Button(this).apply {
            text = "Classify sample locally"
            setOnClickListener { classifySample() }
        }
        val historyTitle = sectionTitle("Recent SMS detections")
        history = TextView(this).apply {
            textSize = 14f
            setTextColor(0xFFCBD5E1.toInt())
            text = "No messages recorded yet."
        }

        layout.addView(title)
        layout.addView(status)
        layout.addView(permissionButton)
        layout.addView(sampleTitle)
        layout.addView(sampleInput)
        layout.addView(testButton)
        layout.addView(historyTitle)
        layout.addView(history)
        setContentView(ScrollView(this).apply { addView(layout) })
        refreshStatus()
    }

    private fun sectionTitle(value: String) = TextView(this).apply {
        text = value
        textSize = 19f
        setTextColor(0xFFFFFFFF.toInt())
        setPadding(0, 20, 0, 8)
    }

    private fun requestSmsAccess() {
        val permissions = mutableListOf(Manifest.permission.RECEIVE_SMS)
        if (Build.VERSION.SDK_INT >= 33) permissions.add(Manifest.permission.POST_NOTIFICATIONS)
        requestPermissions(permissions.toTypedArray(), 7)
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, results: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, results)
        refreshStatus()
    }

    override fun onResume() {
        super.onResume()
        if (::history.isInitialized) refreshStatus()
    }

    private fun refreshStatus() {
        val allowed = checkSelfPermission(Manifest.permission.RECEIVE_SMS) == PackageManager.PERMISSION_GRANTED
        status.text = "SMS permission: " + if (allowed) "enabled" else "not granted"
        status.append("\nLocal model: loading and self-testing…")
        worker.execute {
            val classifier = LocalClassifier.get(applicationContext)
            val lines = mutableListOf("SMS permission: " + if (allowed) "enabled" else "not granted")
            if (classifier.available) {
                val probe = classifier.selfTest
                lines += "ML model: ready • load and inference self-test passed"
                if (probe != null) lines += "Self-test: " + probe.label + " • " + (probe.confidence * 100).toInt() + "% confidence"
            } else {
                lines += "ML model: unavailable • " + (classifier.loadError ?: "self-test failed")
            }
            val deepClassifier = TextCnnClassifier.get(applicationContext)
            lines += if (deepClassifier.available) "TextCNN ONNX: ready • load and inference self-test passed"
                else "TextCNN ONNX: unavailable • " + (deepClassifier.loadError ?: "self-test failed")
            lines += if (allowed && classifier.available) {
                "Authorized incoming SMS can be classified on this device. This non-default build can alert and log results; Android limits inbox filtering."
            } else {
                "Grant SMS access and require a successful local model self-test to classify incoming SMS."
            }
            val rows = DetectionStore(applicationContext).recent()
            runOnUiThread {
                status.text = lines.joinToString("\n")
                history.text = if (rows.isEmpty()) "No messages recorded yet." else rows.joinToString("\n\n") {
                    val time = DateFormat.getTimeInstance(DateFormat.SHORT).format(Date(it.detectedAt))
                    time + "  " + it.label.uppercase() + "  •  risk " + (it.risk * 100).toInt() +
                        "%\nML " + it.label + " • TextCNN " + it.deepLabel +
                        " (" + (it.deepConfidence * 100).toInt() + "%)\n" + it.sender + " • " + it.latencyMs.formatMs() + " ms"
                }
            }
        }
    }

    private fun classifySample() {
        val text = sampleInput.text.toString().trim()
        if (text.isEmpty()) return
        worker.execute {
            val classifier = LocalClassifier.get(applicationContext)
            val result = if (classifier.available) classifier.classify(text) else null
            val deepClassifier = TextCnnClassifier.get(applicationContext)
            val deep = if (deepClassifier.available) deepClassifier.classify(text) else null
            runOnUiThread {
                status.text = if (result == null) {
                    "Model unavailable • " + (classifier.loadError ?: "inference failed")
                } else {
                    "Local result: " + result.label.uppercase() + " • " + result.riskLevel + " risk (" +
                        (result.risk * 100).toInt() + "%) • confidence " + (result.confidence * 100).toInt() +
                        "% • " + result.latencyMs.formatMs() + " ms"
                }
                if (deep != null) status.append("\nTextCNN: " + deep.label.uppercase() + " • confidence " +
                    (deep.confidence * 100).toInt() + "% • " + deep.latencyMs.formatMs() + " ms")
            }
        }
    }

    private fun Double.formatMs() = String.format(java.util.Locale.ROOT, "%.2f", this)

    override fun onDestroy() {
        worker.shutdown()
        super.onDestroy()
    }
}
