package ai.spamshield.mobile

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONObject
import java.nio.LongBuffer
import java.util.Locale
import java.util.zip.GZIPInputStream
import kotlin.math.exp

data class DeepClassification(val label: String, val confidence: Double, val probabilities: Map<String, Double>, val latencyMs: Double)

/** ONNX Runtime wrapper for the already-trained SMS TextCNN research model. */
class TextCnnClassifier(context: Context) {
    private val environment = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private var vocabulary: Map<String, Long> = emptyMap()
    private var classes: List<String> = emptyList()
    var loadError: String? = null
        private set
    var selfTest: DeepClassification? = null
        private set
    var available: Boolean = false
        private set

    init {
        try {
            val metadata = GZIPInputStream(context.applicationContext.assets.open(VOCAB_ASSET))
                .bufferedReader(Charsets.UTF_8).use { JSONObject(it.readText()) }
            val vocabJson = metadata.getJSONObject("vocabulary")
            val vocab = HashMap<String, Long>(vocabJson.length())
            val keys = vocabJson.keys()
            while (keys.hasNext()) {
                val key = keys.next()
                vocab[key] = vocabJson.getInt(key).toLong()
            }
            vocabulary = vocab
            val classArray = metadata.getJSONArray("classes")
            classes = (0 until classArray.length()).map { classArray.getString(it) }
            require(classes == listOf("legitimate", "phishing", "spam")) { "Unexpected TextCNN class order" }
            require(metadata.getInt("max_length") == MAX_LENGTH) { "Unexpected TextCNN input length" }
            val options = OrtSession.SessionOptions()
            options.setIntraOpNumThreads(2)
            session = context.applicationContext.assets.open(ONNX_ASSET).use { environment.createSession(it.readBytes(), options) }
            options.close()
            val result = classify("Please verify your package delivery")
            require(result != null && result.label in classes && result.confidence.isFinite()) { "ONNX inference self-test returned invalid output" }
            selfTest = result
            available = true
        } catch (e: Exception) {
            session?.close()
            session = null
            vocabulary = emptyMap()
            loadError = (e.javaClass.simpleName + ": " + (e.message ?: "model could not be loaded")).take(240)
            available = false
        }
    }

    fun classify(text: String): DeepClassification? {
        val started = System.nanoTime()
        val model = session ?: return null
        val ids = LongArray(MAX_LENGTH)
        val unknown = vocabulary["<unk>"] ?: 1L
        TOKEN.findAll(text.lowercase(Locale.ROOT)).take(MAX_LENGTH).forEachIndexed { index, match ->
            ids[index] = vocabulary[match.value] ?: unknown
        }
        val tensor = OnnxTensor.createTensor(environment, LongBuffer.wrap(ids), longArrayOf(1, MAX_LENGTH.toLong()))
        val result = model.run(mapOf(INPUT_NAME to tensor))
        try {
            val logits = ((result[0].value as Array<*>)[0] as FloatArray).map { it.toDouble() }
            val max = logits.maxOrNull() ?: return null
            val values = logits.map { exp((it - max).coerceIn(-40.0, 0.0)) }
            val total = values.sum().coerceAtLeast(1e-12)
            val probabilities = classes.indices.associate { classes[it] to values[it] / total }
            val best = logits.indices.maxByOrNull { logits[it] } ?: return null
            return DeepClassification(classes[best], values[best] / total, probabilities,
                (System.nanoTime() - started) / 1_000_000.0)
        } finally {
            result.close()
            tensor.close()
        }
    }

    companion object {
        const val ONNX_ASSET = "sms_textcnn.onnx"
        const val VOCAB_ASSET = "sms_textcnn_vocab.bin"
        private const val INPUT_NAME = "input_ids"
        private const val MAX_LENGTH = 160
        private val TOKEN = Regex("(?U)\\b\\w+\\b|[^\\w\\s]")
        @Volatile private var shared: TextCnnClassifier? = null
        fun get(context: Context): TextCnnClassifier = shared ?: synchronized(this) {
            shared ?: TextCnnClassifier(context.applicationContext).also { shared = it }
        }
    }
}
