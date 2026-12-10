package ai.spamshield.mobile

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.provider.Telephony
import java.security.MessageDigest
import java.util.concurrent.Executors

class SmsReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action != Telephony.Sms.Intents.SMS_RECEIVED_ACTION) return
        val parts = Telephony.Sms.Intents.getMessagesFromIntent(intent)
        if (parts.isEmpty()) return
        val sender = parts.first().originatingAddress.orEmpty()
        val body = parts.joinToString("") { it.messageBody.orEmpty() }
        val timestamp = parts.first().timestampMillis
        val keyBytes = MessageDigest.getInstance("SHA-256").digest("$sender|$timestamp|$body".toByteArray(Charsets.UTF_8))
        val dedupeKey = keyBytes.joinToString("") { "%02x".format(it) }
        val pending = goAsync()
        executor.execute {
            try {
                val classifier = LocalClassifier.get(context)
                val result = if (classifier.available) classifier.classify(body) else null
                val deep = TextCnnClassifier.get(context)
                val deepResult = if (deep.available) deep.classify(body) else null
                // Keep the text transient. Detection history stores sender, result, and time only.
                DetectionStore(context).record(sender, result, deepResult, dedupeKey)
                if (result?.label == "spam" || result?.label == "phishing") {
                    try {
                        Notifications.show(context, "Potential ${result.label}", "Risk ${(result.risk * 100).toInt()}% • local model")
                    } catch (_: SecurityException) { }
                }
            } finally {
                pending.finish()
            }
        }
    }

    companion object {
        private val executor = Executors.newSingleThreadExecutor()
    }
}
