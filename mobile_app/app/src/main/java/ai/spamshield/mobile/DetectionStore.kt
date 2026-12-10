package ai.spamshield.mobile

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

data class DetectionRow(val sender: String, val label: String, val risk: Double, val confidence: Double, val deepLabel: String, val deepConfidence: Double, val latencyMs: Double, val detectedAt: Long)

class DetectionStore(context: Context) : SQLiteOpenHelper(context, "spamshield.db", null, 3) {
    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("""CREATE TABLE detections(
            id INTEGER PRIMARY KEY,
            sender TEXT NOT NULL,
            label TEXT NOT NULL,
            confidence REAL NOT NULL DEFAULT 0,
            risk REAL NOT NULL DEFAULT 0,
            deep_label TEXT,
            deep_confidence REAL NOT NULL DEFAULT 0,
            latency_ms REAL NOT NULL DEFAULT 0,
            detected_at INTEGER NOT NULL,
            dedupe_key TEXT UNIQUE
        )""")
    }
    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 2) {
            db.execSQL("ALTER TABLE detections ADD COLUMN confidence REAL NOT NULL DEFAULT 0")
            db.execSQL("ALTER TABLE detections ADD COLUMN risk REAL NOT NULL DEFAULT 0")
            db.execSQL("ALTER TABLE detections ADD COLUMN latency_ms REAL NOT NULL DEFAULT 0")
            db.execSQL("ALTER TABLE detections ADD COLUMN dedupe_key TEXT")
            db.execSQL("CREATE UNIQUE INDEX IF NOT EXISTS idx_detections_dedupe ON detections(dedupe_key) WHERE dedupe_key IS NOT NULL")
        }
        if (oldVersion < 3) {
            db.execSQL("ALTER TABLE detections ADD COLUMN deep_label TEXT")
            db.execSQL("ALTER TABLE detections ADD COLUMN deep_confidence REAL NOT NULL DEFAULT 0")
        }
    }
    fun record(sender: String, result: Classification?, deepResult: DeepClassification?, dedupeKey: String) {
        writableDatabase.insertWithOnConflict("detections", null, ContentValues().apply {
            put("sender", sender.take(128))
            put("label", result?.label ?: "unavailable")
            put("confidence", result?.confidence ?: 0.0)
            put("risk", result?.risk ?: 0.0)
            put("deep_label", deepResult?.label)
            put("deep_confidence", deepResult?.confidence ?: 0.0)
            put("latency_ms", result?.latencyMs ?: 0.0)
            put("detected_at", System.currentTimeMillis())
            put("dedupe_key", dedupeKey.take(128))
        }, SQLiteDatabase.CONFLICT_IGNORE)
    }
    fun recent(limit: Int = 12): List<DetectionRow> {
        val out = mutableListOf<DetectionRow>()
        readableDatabase.rawQuery(
            "SELECT sender,label,risk,confidence,deep_label,deep_confidence,latency_ms,detected_at FROM detections ORDER BY detected_at DESC LIMIT ?",
            arrayOf(limit.coerceIn(1, 100).toString())
        ).use { cursor ->
            while (cursor.moveToNext()) out += DetectionRow(
                cursor.getString(0), cursor.getString(1), cursor.getDouble(2), cursor.getDouble(3),
                cursor.getString(4) ?: "unavailable", cursor.getDouble(5), cursor.getDouble(6), cursor.getLong(7)
            )
        }
        return out
    }
}
