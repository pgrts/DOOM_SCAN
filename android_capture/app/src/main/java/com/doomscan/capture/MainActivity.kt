package com.doomscan.capture

import android.Manifest
import android.content.pm.PackageManager
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.os.Build
import android.os.Bundle
import android.view.Surface
import android.view.TextureView
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Config
import com.google.ar.core.Plane
import com.google.ar.core.Pose
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.acos
import kotlin.math.min
import kotlin.math.sqrt

/**
 * DOOM_SCAN v2 Native ARCore Capture Activity (Pixel 8a / Android 8+).
 *
 * Barebones UI:
 *  - Rear ARCore 6DoF + RGB + 16-bit raw depth + live ARCore Anchor trajectories
 *  - Continuous 3D phone free-space trace (wherever the phone physically goes is 3D EMPTY space)
 *  - Optional experimental concurrent 2-CAM front camera PiP capture
 *  - Live 3D AR wireframe overlay showing ONLY high-confidence (>=0.80) Blender MCP geometry
 */
class MainActivity : AppCompatActivity(), GLSurfaceView.Renderer {

    companion object {
        private const val CAMERA_PERMISSION_CODE = 101
        private const val PREFS_NAME = "doom_scan_capture"
        private const val KEY_SERVER_URL = "server_url"
        private const val MIN_TRANS_M = 0.20f
        private const val MIN_ROT_DEG = 15.0f
        private const val MIN_TRACE_STEP_M = 0.12f
        private const val MIN_KF_INTERVAL_NS = 450_000_000L
    }

    private lateinit var glView: GLSurfaceView
    private lateinit var auxCameraView: TextureView
    private lateinit var txtStatus: TextView
    private lateinit var txtPose: TextView
    private lateinit var txtHint: TextView
    private lateinit var editServerUrl: EditText
    private lateinit var btnRec: Button
    private lateinit var btnAnchor: Button
    private lateinit var btnSnap: Button
    private lateinit var btnDualCam: Button
    private lateinit var btnExport: Button

    private val bgRenderer = CameraBackgroundRenderer()
    private val twinOverlay = TwinOverlayRenderer()
    private var auxCamera: AuxCameraCapture? = null
    private val ioExecutor = Executors.newSingleThreadExecutor()
    private val pollExecutor: ScheduledExecutorService = Executors.newSingleThreadScheduledExecutor()
    private val trackedAnchors = CopyOnWriteArrayList<TrackedAnchorEntry>()

    private val viewMat = FloatArray(16)
    private val projMat = FloatArray(16)

    private var session: Session? = null
    private var writer: CaptureBundleWriter? = null
    private var viewportWidth = 1
    private var viewportHeight = 1
    private var viewportDirty = false

    private val isRecording = AtomicBoolean(false)
    private val pendingSnap = AtomicBoolean(false)
    private val pendingAnchorDrop = AtomicBoolean(false)
    private val isExporting = AtomicBoolean(false)
    private val dualCamEnabled = AtomicBoolean(false)

    private var lastKfPose: Pose? = null
    private var lastTracePose: Pose? = null
    private var lastKfTimeNs: Long = 0L
    private var lastAutoAnchorNs: Long = 0L
    private var lastUiUpdateMs: Long = 0L
    private var depthSupported = false
    private var estFloorYArCore = -1.25f
    private var dualCamStatus = "2-CAM: off"
    @Volatile
    private var pcStatus = "PC:..."
    @Volatile
    private var serverUrlStr = "http://192.168.1.100:8000"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        glView = findViewById(R.id.glSurfaceView)
        auxCameraView = findViewById(R.id.auxCameraView)
        txtStatus = findViewById(R.id.txtStatus)
        txtPose = findViewById(R.id.txtPose)
        txtHint = findViewById(R.id.txtHint)
        editServerUrl = findViewById(R.id.editServerUrl)
        btnRec = findViewById(R.id.btnRec)
        btnAnchor = findViewById(R.id.btnAnchor)
        btnSnap = findViewById(R.id.btnSnap)
        btnDualCam = findViewById(R.id.btnDualCam)
        btnExport = findViewById(R.id.btnExport)

        val prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
        serverUrlStr = prefs.getString(KEY_SERVER_URL, "http://192.168.1.100:8000") ?: "http://192.168.1.100:8000"
        editServerUrl.setText(serverUrlStr)

        glView.preserveEGLContextOnPause = true
        glView.setEGLContextClientVersion(2)
        glView.setEGLConfigChooser(8, 8, 8, 8, 16, 0)
        glView.setRenderer(this)
        glView.renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY

        writer = CaptureBundleWriter(this)
        auxCamera = AuxCameraCapture(this, auxCameraView) { statusMsg ->
            dualCamStatus = statusMsg
            runOnUiThread { txtHint.text = statusMsg }
        }

        btnRec.setOnClickListener {
            val next = !isRecording.get()
            isRecording.set(next)
            btnRec.text = if (next) "PAUSE" else "REC"
            txtHint.text = if (next) {
                "Recording 6DoF + RGB + 3D phone free-space trace..."
            } else {
                "Paused (${writer?.keyframeCount ?: 0} KFs). Tap EXPORT when done."
            }
        }

        btnAnchor.setOnClickListener { pendingAnchorDrop.set(true) }
        btnSnap.setOnClickListener { pendingSnap.set(true) }

        btnDualCam.setOnClickListener {
            val enable = !dualCamEnabled.get()
            dualCamEnabled.set(enable)
            if (enable) {
                auxCameraView.visibility = View.VISIBLE
                btnDualCam.text = "2-CAM ON"
                auxCamera?.start()
            } else {
                auxCamera?.stop()
                auxCameraView.visibility = View.GONE
                btnDualCam.text = "2-CAM"
                dualCamStatus = "2-CAM: off"
                txtHint.text = dualCamStatus
            }
        }

        btnExport.setOnClickListener { exportCurrentSession() }

        // Poll ONLY high-confidence (>= 0.80) Blender MCP geometry every 3s for barebones AR overlay
        pollExecutor.scheduleWithFixedDelay({ pollConfidentTwinOverlay() }, 2, 3, TimeUnit.SECONDS)
    }

    override fun onResume() {
        super.onResume()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), CAMERA_PERMISSION_CODE)
            return
        }
        try {
            if (session == null) {
                if (ArCoreApk.getInstance().requestInstall(this, true) == ArCoreApk.InstallStatus.INSTALL_REQUESTED) {
                    return
                }
                val s = Session(this)
                depthSupported = s.isDepthModeSupported(Config.DepthMode.AUTOMATIC)
                val cfg = Config(s).apply {
                    focusMode = Config.FocusMode.AUTO
                    planeFindingMode = Config.PlaneFindingMode.HORIZONTAL_AND_VERTICAL
                    updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
                    depthMode = if (depthSupported) Config.DepthMode.AUTOMATIC else Config.DepthMode.DISABLED
                }
                s.configure(cfg)
                session = s
            }
            session?.resume()
            glView.onResume()
            if (dualCamEnabled.get()) auxCamera?.start()
        } catch (e: Exception) {
            txtStatus.text = "ARCore error: ${e.message}"
        }
    }

    override fun onPause() {
        super.onPause()
        auxCamera?.stop()
        glView.onPause()
        session?.pause()
    }

    override fun onDestroy() {
        super.onDestroy()
        auxCamera?.stop()
        pollExecutor.shutdownNow()
        ioExecutor.shutdownNow()
        session?.close()
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0.03f, 0.05f, 0.08f, 1.0f)
        bgRenderer.createOnGlThread()
        twinOverlay.createOnGlThread()
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES20.glViewport(0, 0, width, height)
        viewportWidth = width
        viewportHeight = height
        viewportDirty = true
    }

    private fun getCompatDisplayRotation(): Int {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            display?.rotation ?: Surface.ROTATION_0
        } else {
            @Suppress("DEPRECATION")
            windowManager.defaultDisplay.rotation
        }
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        val s = session ?: return
        if (viewportDirty) {
            s.setDisplayGeometry(getCompatDisplayRotation(), viewportWidth, viewportHeight)
            viewportDirty = false
        }
        s.setCameraTextureName(bgRenderer.textureId)

        val frame = try {
            s.update()
        } catch (_: Exception) {
            return
        }
        bgRenderer.draw(frame)

        val camera = frame.camera
        val tracking = camera.trackingState == TrackingState.TRACKING
        val pose = camera.pose

        // Update floor Y estimate from lowest horizontal upward ARCore plane
        for (p in s.getAllTrackables(Plane::class.java)) {
            if (p.trackingState == TrackingState.TRACKING && p.type == Plane.Type.HORIZONTAL_UPWARD_FACING) {
                val py = p.centerPose.ty()
                if (py < estFloorYArCore || estFloorYArCore == -1.25f) {
                    estFloorYArCore = py
                }
            }
        }

        // Draw ONLY high-confidence Blender MCP geometry + gold anchors in live 3D AR
        if (tracking && twinOverlay.boxCount() > 0) {
            camera.getViewMatrix(viewMat, 0)
            camera.getProjectionMatrix(projMat, 0, 0.05f, 30.0f)
            twinOverlay.draw(viewMat, projMat, estFloorYArCore)
        }

        // Log continuous 3D phone free-space positions (wherever phone moves is 3D EMPTY space)
        if (tracking && isRecording.get() && shouldLogTracePoint(pose)) {
            writer?.logPhoneFreeSpacePoint(pose, frame.timestamp)
            lastTracePose = pose
        }

        // Drop static ARCore anchor at center crosshair (manual tap OR silent background auto-anchor on vertical walls)
        if (tracking && pendingAnchorDrop.compareAndSet(true, false)) {
            val hits = frame.hitTest(viewportWidth * 0.5f, viewportHeight * 0.5f)
            val hit = hits.firstOrNull { h -> h.trackable is Plane || h.distance in 0.25f..6.0f }
            if (hit != null) {
                val idx = trackedAnchors.size + 1
                val anchorId = String.format(Locale.US, "anchor_%02d", idx)
                val label = if (idx <= 2) "doorframe_corner_$idx" else "static_landmark_$idx"
                trackedAnchors.add(
                    TrackedAnchorEntry(
                        anchorId = anchorId,
                        label = label,
                        anchor = hit.createAnchor(),
                        createdKeyframe = writer?.keyframeCount ?: 0
                    )
                )
                pendingSnap.set(true)
                runOnUiThread {
                    Toast.makeText(this, "Dropped $anchorId ($label)", Toast.LENGTH_SHORT).show()
                }
            } else {
                runOnUiThread {
                    Toast.makeText(this, "Aim at textured wall/doorframe to drop anchor", Toast.LENGTH_SHORT).show()
                }
            }
        } else if (tracking && isRecording.get() && trackedAnchors.size < 10 && frame.timestamp - lastAutoAnchorNs >= 1_500_000_000L) {
            // Zero-tap auto-anchoring: silently drop ARCore anchors on well-separated vertical wall planes
            val hits = frame.hitTest(viewportWidth * 0.5f, viewportHeight * 0.5f)
            val wallHit = hits.firstOrNull { h ->
                val tr = h.trackable
                tr is Plane &&
                    tr.trackingState == TrackingState.TRACKING &&
                    tr.type == Plane.Type.VERTICAL &&
                    h.distance in 0.45f..4.5f
            }
            if (wallHit != null) {
                val hp = wallHit.hitPose
                val farEnough = trackedAnchors.none { existing ->
                    val ep = existing.anchor.pose
                    val dx = hp.tx() - ep.tx()
                    val dy = hp.ty() - ep.ty()
                    val dz = hp.tz() - ep.tz()
                    sqrt(dx * dx + dy * dy + dz * dz) < 0.75f
                }
                if (farEnough) {
                    val idx = trackedAnchors.size + 1
                    trackedAnchors.add(
                        TrackedAnchorEntry(
                            anchorId = String.format(Locale.US, "auto_%02d", idx),
                            label = "auto_vertical_wall_$idx",
                            anchor = wallHit.createAnchor(),
                            createdKeyframe = writer?.keyframeCount ?: 0
                        )
                    )
                    lastAutoAnchorNs = frame.timestamp
                }
            }
        }

        // Keyframe capture trigger (manual SNAP or >= 0.20m / >= 15 deg motion while recording)
        val forceSnap = pendingSnap.compareAndSet(true, false)
        val shouldAutoCapture = tracking && isRecording.get() && shouldCaptureKeyframe(pose, frame.timestamp)
        if (tracking && (forceSnap || shouldAutoCapture)) {
            val auxBytes = if (dualCamEnabled.get()) auxCamera?.consumeLatestJpeg() else null
            val captured = writer?.captureKeyframe(frame, trackedAnchors, manualSnap = forceSnap, auxJpegBytes = auxBytes) == true
            if (captured) {
                lastKfPose = pose
                lastKfTimeNs = frame.timestamp
            }
        }

        val nowMs = System.currentTimeMillis()
        if (nowMs - lastUiUpdateMs >= 220L) {
            lastUiUpdateMs = nowMs
            val kfs = writer?.keyframeCount ?: 0
            val pts = writer?.phoneTraceCount ?: 0
            val anch = trackedAnchors.size
            val stateStr = if (isRecording.get()) "REC" else "READY"
            val overlayN = twinOverlay.boxCount()
            runOnUiThread {
                serverUrlStr = editServerUrl.text?.toString()?.trim()?.trimEnd('/') ?: ""
                txtStatus.text = "$stateStr • $kfs KFs • $pts 3D-Free • $anch ANCH"
                txtPose.text = String.format(
                    Locale.US,
                    "%s | 6DoF:(%.2f,%.2f,%.2f) | Twin:%d | %s",
                    pcStatus, pose.tx(), pose.ty(), pose.tz(), overlayN, dualCamStatus
                )
            }
        }
    }

    private fun shouldLogTracePoint(pose: Pose): Boolean {
        val prev = lastTracePose ?: return true
        val dx = pose.tx() - prev.tx()
        val dy = pose.ty() - prev.ty()
        val dz = pose.tz() - prev.tz()
        return sqrt(dx * dx + dy * dy + dz * dz) >= MIN_TRACE_STEP_M
    }

    private fun shouldCaptureKeyframe(pose: Pose, timestampNs: Long): Boolean {
        val prev = lastKfPose ?: return true
        if (timestampNs - lastKfTimeNs < MIN_KF_INTERVAL_NS) return false
        val dx = pose.tx() - prev.tx()
        val dy = pose.ty() - prev.ty()
        val dz = pose.tz() - prev.tz()
        if (sqrt(dx * dx + dy * dy + dz * dz) >= MIN_TRANS_M) return true

        val dot = min(
            1.0f,
            kotlin.math.abs(
                pose.qx() * prev.qx() + pose.qy() * prev.qy() + pose.qz() * prev.qz() + pose.qw() * prev.qw()
            )
        )
        return Math.toDegrees((2.0 * acos(dot.toDouble()))).toFloat() >= MIN_ROT_DEG
    }

    private fun pollConfidentTwinOverlay() {
        val rawBase = serverUrlStr.trim().trimEnd('/')
        if (rawBase.isEmpty()) {
            pcStatus = "PC:NO_URL"
            return
        }
        val base = if (rawBase.startsWith("http://") || rawBase.startsWith("https://")) rawBase else "http://$rawBase"
        try {
            val conn = (URL("$base/api/twin/live?min_confidence=0.80").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 1500
                readTimeout = 2000
            }
            if (conn.responseCode in 200..299) {
                pcStatus = "PC:OK"
                val json = JSONObject(conn.inputStream.bufferedReader().readText())
                val out = mutableListOf<OverlayBox>()
                val boxes = json.optJSONArray("boxes")
                if (boxes != null) {
                    for (i in 0 until boxes.length()) {
                        val b = boxes.getJSONObject(i)
                        out.add(
                            OverlayBox(
                                cx = b.optDouble("cx", 0.0).toFloat(),
                                cy = b.optDouble("cy", 0.0).toFloat(),
                                sx = b.optDouble("sx", 0.2).toFloat(),
                                sy = b.optDouble("sy", 0.2).toFloat(),
                                zMin = b.optDouble("z_min", 0.0).toFloat(),
                                zMax = b.optDouble("z_max", 0.5).toFloat(),
                                yawRad = b.optDouble("yaw_rad", 0.0).toFloat(),
                                kind = b.optString("kind", "solid")
                            )
                        )
                    }
                }
                val anchors = json.optJSONArray("gold_anchors")
                if (anchors != null) {
                    for (i in 0 until anchors.length()) {
                        val a = anchors.getJSONObject(i)
                        val xyz = a.optJSONArray("xyz") ?: continue
                        if (xyz.length() < 3) continue
                        val ax = xyz.getDouble(0).toFloat()
                        val ay = xyz.getDouble(1).toFloat()
                        val az = xyz.getDouble(2).toFloat()
                        out.add(OverlayBox(ax, ay, 0.08f, 0.08f, az - 0.04f, az + 0.04f, 0f, "anchor"))
                    }
                }
                twinOverlay.updateBoxes(out)
            } else {
                pcStatus = "PC:HTTP${conn.responseCode}"
            }
            conn.disconnect()
        } catch (_: Exception) {
            pcStatus = "PC:OFFLINE"
        }
    }

    private fun exportCurrentSession() {
        val w = writer ?: return
        if (w.keyframeCount == 0) {
            Toast.makeText(this, "Capture at least 1 keyframe first (REC or SNAP).", Toast.LENGTH_SHORT).show()
            return
        }
        if (!isExporting.compareAndSet(false, true)) return
        isRecording.set(false)
        btnRec.text = "REC"
        val url = editServerUrl.text.toString().trim()
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit().putString(KEY_SERVER_URL, url).apply()
        txtHint.text = "Zipping ${w.keyframeCount} KFs + ${w.phoneTraceCount} 3D free-space pts..."

        val planesSnapshot = session?.getAllTrackables(Plane::class.java) ?: emptyList()
        val anchorsSnapshot = trackedAnchors.toList()

        ioExecutor.execute {
            try {
                val zipFile = w.finalizeZip(anchorsSnapshot, planesSnapshot)
                val (uploaded, msg) = w.uploadZip(zipFile, url)
                val sizeMb = zipFile.length() / (1024.0 * 1024.0)
                runOnUiThread {
                    txtHint.text = String.format(Locale.US, "Saved %s (%.1f MB) • %s", zipFile.name, sizeMb, msg)
                    Toast.makeText(
                        this,
                        if (uploaded) "Bundle uploaded to PC!" else "Saved: ${zipFile.name}",
                        Toast.LENGTH_LONG
                    ).show()
                    writer = CaptureBundleWriter(this)
                    lastKfPose = null
                    lastTracePose = null
                }
            } catch (e: Exception) {
                runOnUiThread { txtHint.text = "Export failed: ${e.message}" }
            } finally {
                isExporting.set(false)
            }
        }
    }
}
