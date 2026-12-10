package ai.spamshield.mobile

import android.content.Context
import org.json.JSONObject
import java.util.Locale
import java.util.zip.GZIPInputStream
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

data class Classification(
    val label: String,
    val confidence: Double,
    val probabilities: Map<String, Double>,
    val risk: Double,
    val latencyMs: Double,
    val quarantineThreshold: Double?
) {
    val quarantineCandidate: Boolean get() = quarantineThreshold != null && risk >= quarantineThreshold
    val riskLevel: String get() = when {
        quarantineCandidate -> "HIGH"
        risk >= 0.5 -> "ELEVATED"
        else -> "LOW"
    }
}

/** Local sparse TF-IDF linear model. Readiness requires a load and inference self-test. */
class LocalClassifier(context: Context) {
    private var model: JSONObject? = null
    var loadError: String? = null
        private set
    var selfTest: Classification? = null
        private set
    var quarantineThreshold: Double? = null
        private set
    var available: Boolean = false
        private set

    init {
        try {
            val raw = GZIPInputStream(context.applicationContext.assets.open(MODEL_ASSET))
                .bufferedReader(Charsets.UTF_8).use { it.readText() }
            val parsed = JSONObject(raw)
            require(parsed.getString("format") == "spamshield-tfidf-linear-v1") { "Unsupported model format" }
            require(parsed.getJSONArray("classes").length() == 3) { "Expected three SMS labels" }
            require(parsed.getJSONArray("branches").length() == 2) { "Expected word and character feature branches" }
            val candidateThreshold = parsed.optDouble("quarantine_threshold", Double.NaN)
            quarantineThreshold = if (parsed.optBoolean("quarantine_threshold_calibrated", false) &&
                candidateThreshold.isFinite() && candidateThreshold in 0.0..1.0) candidateThreshold else null
            model = parsed
            val probe = classify("Your package delivery is ready. Verify the address.")
            require(probe != null && probe.label in setOf("legitimate", "spam", "phishing") &&
                probe.confidence.isFinite() && probe.risk.isFinite()) { "Inference self-test returned invalid scores" }
            selfTest = probe
            available = true
        } catch (e: Exception) {
            model = null
            loadError = "${e.javaClass.simpleName}: ${e.message ?: "model asset could not be read"}".take(240)
            available = false
        }
    }

    fun classify(text: String): Classification? {
        val started = System.nanoTime()
        val m = model ?: return null
        val classes = m.getJSONArray("classes")
        val scores = DoubleArray(classes.length()) { m.getJSONArray("intercept").getDouble(it) }
        val branches = m.getJSONArray("branches")
        val lower = text.lowercase(Locale.ROOT)
        for (b in 0 until branches.length()) {
            val branch = branches.getJSONObject(b)
            val vocab = branch.getJSONObject("vocab")
            val idf = branch.getJSONArray("idf")
            val counts = HashMap<Int, Int>()
            if (branch.getString("kind") == "word") {
                val terms = Regex("(?U)\\b\\w\\w+\\b").findAll(lower).map { it.value }.toList()
                for (term in terms) addNgram(term, vocab, counts)
                for (i in 0 until terms.size - 1) addNgram(terms[i] + " " + terms[i + 1], vocab, counts)
            } else {
                for (n in 3..5) for (i in 0..lower.length - n) addNgram(lower.substring(i, i + n), vocab, counts)
            }
            val weighted = HashMap<Int, Double>()
            var norm2 = 0.0
            for ((index, tf) in counts) {
                val value = (1.0 + ln(tf.toDouble())) * idf.getDouble(index)
                weighted[index] = value; norm2 += value * value
            }
            val norm = sqrt(norm2)
            if (norm > 0) {
                val coefficients = branch.getJSONArray("weights")
                for ((index, value) in weighted) {
                    val feature = value / norm
                    for (c in scores.indices) scores[c] += coefficients.getJSONArray(c).getDouble(index) * feature
                }
            }
        }
        // sklearn's multiclass SGDClassifier(loss=log_loss) applies a sigmoid
        // independently to each one-vs-rest score, then normalizes the values.
        // A softmax changes the probability scale and invalidates the calibrated risk threshold.
        val oneVsRest = scores.map { 1.0 / (1.0 + exp(-it.coerceIn(-40.0, 40.0))) }
        val sum = oneVsRest.sum().coerceAtLeast(1e-12)
        val best = scores.indices.maxByOrNull { scores[it] } ?: return null
        val probabilities = classes.let { array ->
            (0 until array.length()).associate { i -> array.getString(i) to (oneVsRest[i] / sum) }
        }
        val risk = (probabilities["spam"] ?: 0.0) + (probabilities["phishing"] ?: 0.0)
        return Classification(classes.getString(best), oneVsRest[best] / sum, probabilities, risk,
            (System.nanoTime() - started) / 1_000_000.0, quarantineThreshold)
    }

    private fun addNgram(token: String, vocab: JSONObject, counts: MutableMap<Int, Int>) {
        if (vocab.has(token)) { val i = vocab.getInt(token); counts[i] = (counts[i] ?: 0) + 1 }
    }

    companion object {
        const val MODEL_ASSET = "sms_model.bin"
        @Volatile private var shared: LocalClassifier? = null
        fun get(context: Context): LocalClassifier = shared ?: synchronized(this) {
            shared ?: LocalClassifier(context.applicationContext).also { shared = it }
        }
    }
}
