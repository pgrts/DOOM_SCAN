package com.doomscan.capture.anchorscan

import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import android.os.Build
import android.os.Environment
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * Writes one scan. Camera images are copied on the GL thread and compressed on a background thread,
 * so recording does not stall tracking.
 *
 * The old v2 files (poses.jsonl, walkable_trace.jsonl, anchors_raw.json, manifest.json) keep their v2 fields,
 * so the existing pipeline can still open a v3 zip.
 */
class ScanWriter(private val context: Context, val label: String) {
    val sessionId: String = "scan_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + "_" + label.lowercase(Locale.US)
    private val dir = File(context.cacheDir, "bundles/$sessionId")
    private val io = Executors.newSingleThreadExecutor()
    private val pending = AtomicInteger(0)

    @Volatile var keyframes = 0
        private set

    init {
        File(dir, "frames").mkdirs()
        File(dir, "depth").mkdirs()
        append("track.csv", "t_ns,mode,segment,anchor,ax,ay,az,aqx,aqy,aqz,aqw,wx,wy,wz,wqx,wqy,wqz,wqw,floor_y\n")
    }

    fun busy(): Boolean = pending.get() > 6

    fun append(name: String, text: String) = run { File(dir, name).appendText(text) }

    private fun run(job: () -> Unit) {
        pending.incrementAndGet()
        io.execute { try { job() } finally { pending.decrementAndGet() } }
    }

    fun nextKeyframeIndex(): Int = keyframes + 1

    fun writeKeyframe(row: JSONObject, nv21: ByteArray, w: Int, h: Int, files: Map<String, ByteArray>) {
        keyframes += 1
        run {
            val out = ByteArrayOutputStream()
            YuvImage(nv21, ImageFormat.NV21, w, h, null).compressToJpeg(Rect(0, 0, w, h), 90, out)
            File(dir, row.getString("rgb_file")).writeBytes(out.toByteArray())
            for ((name, bytes) in files) File(dir, name).writeBytes(bytes)
            File(dir, "poses.jsonl").appendText(row.toString() + "\n")
        }
    }

    /** Waits for queued writes, then zips. Call from a background thread. */
    fun finish(anchors: JSONArray, planes: JSONArray, floorY: Double, extra: JSONObject): File {
        io.shutdown()
        io.awaitTermination(60, TimeUnit.SECONDS)
        File(dir, "anchors_raw.json").writeText(
            JSONObject().put("floor_y_arcore", floorY).put("anchors", anchors).put("planes", planes).toString(2)
        )
        extra.put("schema_version", "doom_capture_v3")
            .put("session_id", sessionId)
            .put("label", label)
            .put("coord_system", "arcore_y_up_right_handed")
            .put("device_model", "${Build.MANUFACTURER} ${Build.MODEL}")
            .put("android_sdk", Build.VERSION.SDK_INT)
            .put("keyframe_count", keyframes)
            .put("anchor_count", anchors.length())
            .put("floor_y_arcore", floorY)
        File(dir, "manifest.json").writeText(extra.toString(2))

        val outDir = context.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS) ?: context.filesDir
        outDir.mkdirs()
        val zip = File(outDir, "$sessionId.zip")
        ZipOutputStream(BufferedOutputStream(FileOutputStream(zip))).use { z ->
            dir.walkTopDown().filter { it.isFile }.forEach { f ->
                z.putNextEntry(ZipEntry(f.relativeTo(dir).path.replace('\\', '/')))
                f.inputStream().use { it.copyTo(z) }
                z.closeEntry()
            }
        }
        dir.deleteRecursively()
        return zip
    }

    companion object {
        /** Sends the zip to viewer.server, which stores it in captures/ without running the old auto-sculpt. */
        fun upload(zip: File, server: String): String {
            val raw = server.trim().trimEnd('/')
            if (raw.isEmpty()) return "No PC address set. The zip is saved on the phone."
            val base = if (raw.startsWith("http")) raw else "http://$raw"
            val id = zip.nameWithoutExtension
            return try {
                val c = URL("$base/api/bundle/upload?session_id=$id&async=1&raw_only=1").openConnection() as HttpURLConnection
                c.requestMethod = "POST"
                c.doOutput = true
                c.connectTimeout = 8000
                c.readTimeout = 120000
                c.setFixedLengthStreamingMode(zip.length())
                c.setRequestProperty("Content-Type", "application/zip")
                c.setRequestProperty("X-Session-Id", id)
                c.setRequestProperty("Connection", "close")
                c.outputStream.use { o -> zip.inputStream().use { it.copyTo(o, 65536) } }
                val code = c.responseCode
                c.disconnect()
                if (code in 200..299) "Uploaded to the PC." else "Upload failed: HTTP $code. Tap EXPORT to retry."
            } catch (e: Exception) {
                "Upload failed: ${e.message}. Tap EXPORT to retry."
            }
        }

        fun tight(image: Image, bytesPerPixel: Int): ByteArray {
            val plane = image.planes[0]
            val buf = plane.buffer.duplicate()
            val row = image.width * bytesPerPixel
            val out = ByteArray(row * image.height)
            for (r in 0 until image.height) {
                buf.position(r * plane.rowStride)
                buf.get(out, r * row, row)
            }
            return out
        }

        fun nv21(image: Image): ByteArray {
            val w = image.width; val h = image.height
            val out = ByteArray(w * h * 3 / 2)
            val y = image.planes[0]
            val yb = y.buffer.duplicate()
            for (r in 0 until h) { yb.position(r * y.rowStride); yb.get(out, r * w, w) }
            val u = image.planes[1]; val v = image.planes[2]
            val ub = u.buffer; val vb = v.buffer
            var p = w * h
            for (r in 0 until h / 2) {
                val ur = r * u.rowStride; val vr = r * v.rowStride
                for (c in 0 until w / 2) {
                    out[p++] = vb.get(vr + c * v.pixelStride)
                    out[p++] = ub.get(ur + c * u.pixelStride)
                }
            }
            return out
        }
    }
}
