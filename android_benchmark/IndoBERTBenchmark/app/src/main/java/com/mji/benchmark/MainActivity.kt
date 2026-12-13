package com.mji.benchmark

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.Activity
import android.os.Bundle
import android.os.Debug
import android.os.SystemClock
import android.util.Log
import android.widget.ScrollView
import android.widget.TextView
import java.io.File
import java.nio.LongBuffer

/**
 * Benchmark on-device IndoBERT (ONNX Runtime) untuk naskah MJI.
 * Semua file .onnx di folder <external-files>/models/ di-benchmark berurutan:
 * load time, latency (warmup 10x + 100 iterasi, seq 128, batch 1), PSS & Java heap.
 * Hasil: Logcat (tag MJI_BENCH), layar, dan file results.txt (ditarik via adb).
 *
 * Push model:
 *   adb push student6_int8.onnx /sdcard/Android/data/com.mji.benchmark/files/models/
 */
class MainActivity : Activity() {

    companion object {
        private const val TAG = "MJI_BENCH"
        private const val SEQ_LEN = 128
        private const val WARMUP = 10
        private const val ITERS = 100
        private const val LOWER_CASE = true
        private const val SAMPLE_TEXT =
            "Dasar orang bego, kalian semua tidak pantas tinggal di negara ini!"
    }

    private lateinit var tv: TextView
    private val report = StringBuilder()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        tv = TextView(this)
        val pad = (16 * resources.displayMetrics.density).toInt()
        tv.setPadding(pad, pad, pad, pad)
        setContentView(ScrollView(this).apply { addView(tv) })
        appendLog("MJI Benchmark - on-device IndoBERT inference\n")
        Thread { runAll() }.start()
    }

    private fun appendLog(s: String) {
        Log.d(TAG, s)
        report.append(s).append('\n')
        runOnUiThread { tv.append(s + "\n") }
    }

    // ---------------- Tokenizer WordPiece (ala BERT) ----------------

    private fun loadVocab(): Map<String, Int> {
        val vocab = HashMap<String, Int>()
        assets.open("vocab.txt").bufferedReader().useLines { lines ->
            lines.forEachIndexed { i, tok -> vocab[tok.trim()] = i }
        }
        return vocab
    }

    private fun loadVocabFromFile(f: File): Map<String, Int> {
        val vocab = HashMap<String, Int>()
        f.bufferedReader().useLines { lines ->
            lines.forEachIndexed { i, tok -> vocab[tok.trim()] = i }
        }
        return vocab
    }

    private fun basicTokenize(text: String): List<String> {
        var t = text.trim()
        if (LOWER_CASE) t = t.lowercase()
        val sb = StringBuilder()
        for (ch in t) {
            sb.append(if (ch.isLetterOrDigit() || ch.isWhitespace()) ch else " $ch ")
        }
        return sb.toString().trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
    }

    private fun tokenize(text: String, vocab: Map<String, Int>): Pair<LongArray, LongArray> {
        val unk = vocab.getValue("[UNK]")
        val ids = ArrayList<Int>(SEQ_LEN)
        ids.add(vocab.getValue("[CLS]"))
        outer@ for (word in basicTokenize(text)) {
            var start = 0
            var firstPiece = true
            while (start < word.length) {
                var end = word.length
                var piece: String? = null
                while (start < end) {
                    val cand = (if (firstPiece) "" else "##") + word.substring(start, end)
                    if (vocab.containsKey(cand)) { piece = cand; break }
                    end--
                }
                if (piece == null) {
                    ids.add(unk)
                    continue@outer
                }
                ids.add(vocab.getValue(piece))
                firstPiece = false
                start = end
            }
            if (ids.size >= SEQ_LEN - 1) break
        }
        ids.add(vocab.getValue("[SEP]"))
        val realLen = ids.size
        while (ids.size < SEQ_LEN) ids.add(0)
        val inIds = LongArray(SEQ_LEN) { ids[it].toLong() }
        val mask = LongArray(SEQ_LEN) { if (it < realLen) 1L else 0L }
        return Pair(inIds, mask)
    }

    // ---------------- Benchmark ----------------

    private fun runAll() {
        try {
            val baseVocab = loadVocab()
            val shape = longArrayOf(1, SEQ_LEN.toLong())
            val dir = File(getExternalFilesDir(null), "models")
            dir.mkdirs() // aplikasi sendiri yang membuat agar kepemilikan benar
            val models = dir.listFiles { f: File -> f.name.endsWith(".onnx") }?.sortedBy { it.name }
            if (models == null || models.isEmpty()) {
                appendLog("Tidak ada model di: ${dir.absolutePath}")
                appendLog("Cek izin folder / push ulang file .onnx, lalu buka ulang aplikasi.")
                return
            }
            appendLog("Device: ${android.os.Build.MODEL} (Android ${android.os.Build.VERSION.RELEASE})")
            appendLog("Model ditemukan: ${models.size}; seq=$SEQ_LEN, warmup=$WARMUP, iterasi=$ITERS")
            var vocab = baseVocab
            var pair = tokenize(SAMPLE_TEXT, vocab)
            for (m in models) {
                // vocab khusus per model: <nama_model>.onnx.vocab (utk model dgn vocab beda)
                val perModelVocab = File(m.parentFile, m.name + ".vocab")
                if (perModelVocab.exists()) {
                    vocab = loadVocabFromFile(perModelVocab)
                    pair = tokenize(SAMPLE_TEXT, vocab)
                    appendLog("(memakai vocab khusus: ${perModelVocab.name})")
                } else {
                    vocab = baseVocab
                    pair = tokenize(SAMPLE_TEXT, vocab)
                }
                benchmarkModel(m, pair.first, pair.second, shape)
            }
            appendLog("==== SELESAI SEMUA MODEL ====")
        } catch (e: Throwable) {
            appendLog("ERROR: ${e.javaClass.simpleName}: ${e.message}")
            Log.e(TAG, "benchmark gagal", e)
        } finally {
            try {
                File(getExternalFilesDir(null), "results.txt").writeText(report.toString())
                appendLog("results.txt tersimpan di ${getExternalFilesDir(null)}")
            } catch (e: Exception) {
                Log.e(TAG, "gagal menulis results.txt", e)
            }
        }
    }

    private fun benchmarkModel(modelFile: File, ids: LongArray, mask: LongArray, shape: LongArray) {
        val env = OrtEnvironment.getEnvironment()
        var session: OrtSession? = null
        try {
            appendLog("---- ${modelFile.name} (%.1f MB) ----".format(modelFile.length() / 1e6))
            val t0 = SystemClock.elapsedRealtime()
            // muat dari PATH (mmap) - tidak membebani RAM seperti readBytes()
            session = env.createSession(modelFile.absolutePath, OrtSession.SessionOptions())
            val loadMs = SystemClock.elapsedRealtime() - t0
            appendLog("load_ms=$loadMs")

            fun runOnce(): Long {
                val tIds = OnnxTensor.createTensor(env, LongBuffer.wrap(ids), shape)
                val tMask = OnnxTensor.createTensor(env, LongBuffer.wrap(mask), shape)
                val inputs = mapOf("input_ids" to tIds, "attention_mask" to tMask)
                val t = SystemClock.elapsedRealtime()
                val result = session.run(inputs)
                val dt = SystemClock.elapsedRealtime() - t
                result.close()
                tIds.close()
                tMask.close()
                return dt
            }

            repeat(WARMUP) { runOnce() }
            val lat = LongArray(ITERS) { runOnce() }
            val sorted = lat.clone().also { it.sort() }

            val rt = Runtime.getRuntime()
            val javaMb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
            val mi = Debug.MemoryInfo()
            Debug.getMemoryInfo(mi)
            val pssMb = mi.totalPss / 1024.0

            // RESULT|model|size_mb|mean_ms|median_ms|min_ms|max_ms|pss_mb|java_mb
            appendLog(String.format(
                "RESULT|%s|%.1f|%.1f|%.1f|%.1f|%.1f|%.1f|%.1f",
                modelFile.name, modelFile.length() / 1e6, lat.average(),
                sorted[ITERS / 2].toDouble(), sorted[0].toDouble(),
                sorted[ITERS - 1].toDouble(), pssMb, javaMb))
        } catch (e: Throwable) {
            appendLog("ERROR model ${modelFile.name}: ${e.javaClass.simpleName}: ${e.message}")
            Log.e(TAG, "gagal: ${modelFile.name}", e)
        } finally {
            session?.close()
        }
    }
}
