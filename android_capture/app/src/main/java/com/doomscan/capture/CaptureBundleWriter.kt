package com.doomscan.capture

import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import android.os.Build
import android.os.Environment
import com.google.ar.core.Anchor
import com.google.ar.core.Frame
import com.google.ar.core.Plane
import com.google.ar.core.Pose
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
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

data class TrackedAnchorEntry(
    val anchorId: String,
    val label: String,
    val anchor: Anchor,
    val createdKeyframe: Int
)

/** Writes clean DOOM_SCAN v2 capture bundles (RGB + intrinsics + 6DoF + 16-bit depth + anchor tracks). */
class CaptureBundleWriter(private val context: Context) {
    val sessionId: String = "scan_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
    val sessionDir: File = File(context.cacheDir, "bundles/$sessionId")
    private val framesDir = File(sessionDir, "frames")
    private val depthDir = File(sessionDir, "depth")
    private val posesFile = File(sessionDir, "poses.jsonl")
    private val walkFile = File(sessionDir, "walkable_trace.jsonl")

    var keyframeCount: Int = 0
        private set

    var phoneTraceCount: Int = 0
        private set

    init {
        framesDir.mkdirs()
        depthDir.mkdirs()
    }

    /** Log a 3D phone position `(tx, ty, tz)` — wherever the phone physically goes is guaranteed 3D EMPTY space. */
    fun logPhoneFreeSpacePoint(pose: Pose, timestampNs: Long) {
        val line = JSONObject()
            .put("timestamp_ns", timestampNs)
            .put("tx", pose.tx().toDouble())
            .put("ty", pose.ty().toDouble())
            .put("tz", pose.tz().toDouble())
            .toString()
        walkFile.appendText(line + "\n")
        phoneTraceCount += 1
    }

    fun captureKeyframe(
        frame: Frame,
        trackedAnchors: List<TrackedAnchorEntry>,
        manualSnap: Boolean = false
    ): Boolean {
        val camera = frame.camera
        val camImage: Image = try {
            frame.acquireCameraImage()
        } catch (_: Exception) {
            return false
        }

        val kfIndex = keyframeCount + 1
        val kfId = String.format(Locale.US, "kf_%04d", kfIndex)
        val rgbRel = "frames/$kfId.jpg"

        val imgWidth = camImage.width
        val imgHeight = camImage.height
        val jpegBytes = try {
            yuv420ToJpeg(camImage, quality = 88)
        } finally {
            camImage.close()
        }
        File(sessionDir, rgbRel).writeBytes(jpegBytes)

        // Acquire 16-bit Raw Depth + 8-bit Confidence (fallback to smoothed 16-bit depth if needed)
        var depthRel: String? = null
        var confRel: String? = null
        var depthW = 0
        var depthH = 0
        var depthMode = "none"

        try {
            val rawDepth = frame.acquireRawDepthImage16Bits()
            try {
                depthW = rawDepth.width
                depthH = rawDepth.height
                depthRel = "depth/${kfId}_depth.bin"
                File(sessionDir, depthRel).writeBytes(extractTightBuffer(rawDepth, bytesPerPixel = 2))
                depthMode = "raw_16bit_mm"
            } finally {
                rawDepth.close()
            }
            try {
                val confImg = frame.acquireRawDepthConfidenceImage()
                try {
                    confRel = "depth/${kfId}_conf.bin"
                    File(sessionDir, confRel).writeBytes(extractTightBuffer(confImg, bytesPerPixel = 1))
                } finally {
                    confImg.close()
                }
            } catch (_: Exception) {
                confRel = null
            }
        } catch (_: Exception) {
            try {
                val smoothDepth = frame.acquireDepthImage16Bits()
                try {
                    depthW = smoothDepth.width
                    depthH = smoothDepth.height
                    depthRel = "depth/${kfId}_depth.bin"
                    File(sessionDir, depthRel).writeBytes(extractTightBuffer(smoothDepth, bytesPerPixel = 2))
                    depthMode = "smoothed_16bit_mm"
                } finally {
                    smoothDepth.close()
                }
            } catch (_: Exception) {
                depthMode = "none"
            }
        }

        val intrinsics = camera.imageIntrinsics
        val focal = intrinsics.focalLength
        val principal = intrinsics.principalPoint
        val dims = intrinsics.imageDimensions

        val pose = camera.pose
        val mat = FloatArray(16)
        pose.toMatrix(mat, 0)

        val anchorArray = JSONArray()
        for (entry in trackedAnchors) {
            val ap = entry.anchor.pose
            anchorArray.put(
                JSONObject()
                    .put("anchor_id", entry.anchorId)
                    .put("label", entry.label)
                    .put("tracking_state", entry.anchor.trackingState.name)
                    .put("tx", ap.tx().toDouble())
                    .put("ty", ap.ty().toDouble())
                    .put("tz", ap.tz().toDouble())
                    .put("qx", ap.qx().toDouble())
                    .put("qy", ap.qy().toDouble())
                    .put("qz", ap.qz().toDouble())
                    .put("qw", ap.qw().toDouble())
            )
        }

        val record = JSONObject()
            .put("kf_id", kfId)
            .put("index", kfIndex)
            .put("timestamp_ns", frame.timestamp)
            .put("manual_snap", manualSnap)
            .put("tracking_state", camera.trackingState.name)
            .put("rgb_file", rgbRel)
            .put("depth_file", depthRel ?: JSONObject.NULL)
            .put("conf_file", confRel ?: JSONObject.NULL)
            .put("depth_width", depthW)
            .put("depth_height", depthH)
            .put("depth_mode", depthMode)
            .put(
                "intrinsics",
                JSONObject()
                    .put("fx", focal[0].toDouble())
                    .put("fy", focal[1].toDouble())
                    .put("cx", principal[0].toDouble())
                    .put("cy", principal[1].toDouble())
                    .put("width", if (dims[0] > 0) dims[0] else imgWidth)
                    .put("height", if (dims[1] > 0) dims[1] else imgHeight)
            )
            .put("camera_pose", poseToJson(pose, mat))
            .put("active_anchors", anchorArray)

        posesFile.appendText(record.toString() + "\n")
        keyframeCount = kfIndex
        return true
    }

    fun finalizeZip(
        trackedAnchors: List<TrackedAnchorEntry>,
        planes: Collection<Plane>
    ): File {
        var floorY: Double? = null
        val planesJson = JSONArray()
        for (p in planes) {
            val cp = p.centerPose
            if (p.type == Plane.Type.HORIZONTAL_UPWARD_FACING) {
                val y = cp.ty().toDouble()
                if (floorY == null || y < floorY) floorY = y
            }
            planesJson.put(
                JSONObject()
                    .put("type", p.type.name)
                    .put("extent_x", p.extentX.toDouble())
                    .put("extent_z", p.extentZ.toDouble())
                    .put("center_xyz", JSONArray(listOf(cp.tx().toDouble(), cp.ty().toDouble(), cp.tz().toDouble())))
            )
        }

        val anchorsSummary = JSONArray()
        for (entry in trackedAnchors) {
            val ap = entry.anchor.pose
            anchorsSummary.put(
                JSONObject()
                    .put("anchor_id", entry.anchorId)
                    .put("label", entry.label)
                    .put("created_keyframe", entry.createdKeyframe)
                    .put("tracking_state", entry.anchor.trackingState.name)
                    .put("tx", ap.tx().toDouble())
                    .put("ty", ap.ty().toDouble())
                    .put("tz", ap.tz().toDouble())
                    .put("qx", ap.qx().toDouble())
                    .put("qy", ap.qy().toDouble())
                    .put("qz", ap.qz().toDouble())
                    .put("qw", ap.qw().toDouble())
            )
        }

        File(sessionDir, "anchors_raw.json").writeText(
            JSONObject()
                .put("floor_y_arcore", floorY ?: 0.0)
                .put("anchors", anchorsSummary)
                .put("planes", planesJson)
                .toString(2)
        )

        File(sessionDir, "manifest.json").writeText(
            JSONObject()
                .put("schema_version", "doom_capture_v2")
                .put("session_id", sessionId)
                .put("coord_system", "arcore_y_up_right_handed")
                .put("device_model", "${Build.MANUFACTURER} ${Build.MODEL}")
                .put("android_sdk", Build.VERSION.SDK_INT)
                .put("keyframe_count", keyframeCount)
                .put("anchor_count", trackedAnchors.size)
                .put("floor_y_arcore", floorY ?: 0.0)
                .toString(2)
        )

        val outDir = context.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS) ?: context.filesDir
        outDir.mkdirs()
        val zipFile = File(outDir, "$sessionId.zip")
        ZipOutputStream(BufferedOutputStream(FileOutputStream(zipFile))).use { zos ->
            sessionDir.walkTopDown().filter { it.isFile }.forEach { file ->
                val rel = file.relativeTo(sessionDir).path.replace('\\', '/')
                zos.putNextEntry(ZipEntry(rel))
                file.inputStream().use { it.copyTo(zos) }
                zos.closeEntry()
            }
        }
        return zipFile
    }

    fun uploadZip(zipFile: File, serverBaseUrl: String): Pair<Boolean, String> {
        val rawBase = serverBaseUrl.trim().trimEnd('/')
        if (rawBase.isEmpty()) return false to "No PC URL configured (saved locally only)."
        val base = if (rawBase.startsWith("http://") || rawBase.startsWith("https://")) rawBase else "http://$rawBase"
        val targetUrl = "$base/api/bundle/upload?session_id=$sessionId&async=1&auto_blender=1"

        var lastErr = "unknown"
        for (attempt in 1..2) {
            try {
                val url = URL(targetUrl)
                val conn = (url.openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    doOutput = true
                    useCaches = false
                    connectTimeout = 8000
                    readTimeout = 60000
                    setFixedLengthStreamingMode(zipFile.length())
                    setRequestProperty("Content-Type", "application/zip")
                    setRequestProperty("X-Session-Id", sessionId)
                    setRequestProperty("Connection", "close")
                }
                zipFile.inputStream().use { input ->
                    conn.outputStream.use { output -> input.copyTo(output, bufferSize = 65536) }
                }
                val code = conn.responseCode
                val stream = if (code in 200..299) conn.inputStream else conn.errorStream
                val body = stream?.bufferedReader()?.readText() ?: ""
                conn.disconnect()
                if (code in 200..299) return true to "Uploaded OK -> Sculpting in Blender!"
                lastErr = "HTTP $code: $body"
            } catch (e: Exception) {
                lastErr = "${e.javaClass.simpleName}: ${e.message}"
                if (attempt == 1) {
                    try { Thread.sleep(300) } catch (_: InterruptedException) {}
                }
            }
        }
        return false to "Upload failed to $base ($lastErr)"
    }

    private fun poseToJson(pose: Pose, mat: FloatArray): JSONObject {
        val arr = JSONArray()
        for (v in mat) arr.put(v.toDouble())
        return JSONObject()
            .put("tx", pose.tx().toDouble())
            .put("ty", pose.ty().toDouble())
            .put("tz", pose.tz().toDouble())
            .put("qx", pose.qx().toDouble())
            .put("qy", pose.qy().toDouble())
            .put("qz", pose.qz().toDouble())
            .put("qw", pose.qw().toDouble())
            .put("matrix_4x4", arr)
    }

    /** Copy row-strided depth/confidence Image plane into a tight packed byte array. */
    private fun extractTightBuffer(image: Image, bytesPerPixel: Int): ByteArray {
        val plane = image.planes[0]
        val buf = plane.buffer.duplicate()
        val rowStride = plane.rowStride
        val w = image.width
        val h = image.height
        val rowBytes = w * bytesPerPixel
        val out = ByteArray(rowBytes * h)
        if (rowStride == rowBytes) {
            buf.get(out)
        } else {
            for (r in 0 until h) {
                buf.position(r * rowStride)
                buf.get(out, r * rowBytes, rowBytes)
            }
        }
        return out
    }

    /** Convert Android YUV_420_888 camera Image to JPEG respecting rowStride & pixelStride. */
    private fun yuv420ToJpeg(image: Image, quality: Int): ByteArray {
        val width = image.width
        val height = image.height
        val ySize = width * height
        val nv21 = ByteArray(ySize + ySize / 2)

        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val yBuf = yPlane.buffer.duplicate()
        val yRowStride = yPlane.rowStride
        val yPixelStride = yPlane.pixelStride
        var pos = 0
        for (row in 0 until height) {
            val rowStart = row * yRowStride
            if (yPixelStride == 1) {
                yBuf.position(rowStart)
                yBuf.get(nv21, pos, width)
                pos += width
            } else {
                for (col in 0 until width) {
                    nv21[pos++] = yBuf.get(rowStart + col * yPixelStride)
                }
            }
        }

        val uBuf = uPlane.buffer.duplicate()
        val vBuf = vPlane.buffer.duplicate()
        val uvRowStride = vPlane.rowStride
        val uvPixelStride = vPlane.pixelStride
        val uvHeight = height / 2
        val uvWidth = width / 2
        for (row in 0 until uvHeight) {
            val rowStart = row * uvRowStride
            for (col in 0 until uvWidth) {
                val offset = rowStart + col * uvPixelStride
                nv21[pos++] = vBuf.get(offset)
                nv21[pos++] = uBuf.get(offset)
            }
        }

        val baos = ByteArrayOutputStream()
        val yuv = YuvImage(nv21, ImageFormat.NV21, width, height, null)
        yuv.compressToJpeg(Rect(0, 0, width, height), quality, baos)
        return baos.toByteArray()
    }
}
