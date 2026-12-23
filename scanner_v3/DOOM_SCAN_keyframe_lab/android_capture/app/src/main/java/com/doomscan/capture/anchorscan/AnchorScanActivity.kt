package com.doomscan.capture.anchorscan

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.media.Image
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.os.Build
import android.os.Bundle
import android.view.MotionEvent
import android.view.Surface
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.doomscan.capture.CameraBackgroundRenderer
import com.doomscan.capture.R
import com.google.ar.core.Anchor
import com.google.ar.core.ArCoreApk
import com.google.ar.core.CameraConfig
import com.google.ar.core.CameraConfigFilter
import com.google.ar.core.Config
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import com.google.ar.core.ImageMetadata
import com.google.ar.core.Plane
import com.google.ar.core.Pose
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.Executors
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/**
 * Records a 2.5D scan with the camera, depth and pose in sync, for choosing and testing localization keyframes on the PC.
 *
 * Every pose is stored relative to a nearby ARCore anchor. When ARCore moves its world mid-scan,
 * the PC tool uses the anchors' final poses to put every frame back in one consistent map.
 */
class AnchorScanActivity : AppCompatActivity(), GLSurfaceView.Renderer {

    private companion object {
        const val PREFS = "doom_scan_capture"
        const val KEY_URL = "server_url"
        const val ANCHOR_SPACING_M = 2.0
        const val MAX_ANCHORS = 60
        const val KF_MOVE_M = 0.15
        const val KF_TURN_DEG = 12.0
        const val KF_MIN_NS = 250_000_000L
        const val KF_FORCE_NS = 1_000_000_000L
        const val GOOD_BLUR_PX = 2.5
        const val POOR_BLUR_PX = 12.0
        const val MIN_WALK_MPS = 0.25
        const val WALK_HEIGHT_BAND_M = 0.30
        const val WALK_STEP_M = 0.08
        val LABELS = listOf("Day", "Night", "Reverse", "Test")
    }

    private class Placed(val anchor: Anchor, val segment: Int, val createdNs: Long)

    private lateinit var gl: GLSurfaceView
    private lateinit var status: TextView
    private lateinit var advice: TextView
    private lateinit var server: EditText
    private lateinit var btnRec: Button
    private lateinit var btnLabel: Button
    private lateinit var mapView: MapView

    private lateinit var btnTwin: Button

    private val background = CameraBackgroundRenderer()
    private val twin = TwinRenderer()
    private val mesher = Executors.newSingleThreadExecutor()
    private val viewM = FloatArray(16)
    private val projM = FloatArray(16)
    private val exporter = Executors.newSingleThreadExecutor()

    private var session: Session? = null
    private var installRequested = false
    private var viewW = 1
    private var viewH = 1
    private var viewDirty = false

    @Volatile private var recording = false
    @Volatile private var inspecting = false
    @Volatile private var exportRequested = false
    @Volatile private var exporting = false
    @Volatile private var showTwin = false
    @Volatile private var meshing = false
    private var labelIndex = 0
    private var savedZip: File? = null

    // Everything below is used only on the GL thread.
    private var writer: ScanWriter? = null
    private var guard = JumpGuard()
    private var liveMap = LiveMap()
    private var coach = PanCoach()
    private val placed = LinkedHashMap<Int, Placed>()
    private var nextAnchorId = 1
    private val poseHistory = ArrayDeque<Pair<Long, Rigid>>()
    private val walkHeights = ArrayDeque<Double>()
    private var floorY = Double.NaN
    private var lastFrameNs = 0L
    private var lastKfNs = 0L
    private var lastKf: Rigid? = null
    private var lastWalk: Rigid? = null
    private var lastDepthNs = 0L
    private var lastUiMs = 0L
    private var lastBlur = 0.0
    private var shifts = 0
    private var breaks = 0
    private var lastMeshMs = 0L
    private var exported = false

    @SuppressLint("ClickableViewAccessibility")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_anchor_scan)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        gl = findViewById(R.id.scanGl)
        status = findViewById(R.id.scanStatus)
        advice = findViewById(R.id.scanAdvice)
        server = findViewById(R.id.scanServer)
        btnRec = findViewById(R.id.scanRec)
        btnLabel = findViewById(R.id.scanLabel)
        mapView = findViewById(R.id.scanMap)
        btnTwin = findViewById(R.id.scanTwin)
        btnTwin.setOnClickListener { setTwin(!showTwin) }
        server.setText(getSharedPreferences(PREFS, MODE_PRIVATE).getString(KEY_URL, ""))

        gl.preserveEGLContextOnPause = true
        gl.setEGLContextClientVersion(2)
        gl.setEGLConfigChooser(8, 8, 8, 8, 16, 0)
        gl.setRenderer(this)
        gl.renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY

        btnRec.setOnClickListener {
            if (exporting) return@setOnClickListener
            recording = !recording
            btnRec.text = if (recording) "Pause" else "Record"
        }
        btnLabel.setOnClickListener {
            if (recording) return@setOnClickListener
            labelIndex = (labelIndex + 1) % LABELS.size
            btnLabel.text = LABELS[labelIndex]
        }
        findViewById<Button>(R.id.scanInspect).setOnTouchListener { v, e ->
            when (e.actionMasked) {
                MotionEvent.ACTION_DOWN -> { inspecting = true; v.isPressed = true }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> { inspecting = false; v.isPressed = false }
            }
            true
        }
        findViewById<Button>(R.id.scanExport).setOnClickListener { onExportTapped() }
    }

    override fun onResume() {
        super.onResume()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 7)
            return
        }
        try {
            if (session == null) {
                val install = ArCoreApk.getInstance().requestInstall(this, !installRequested)
                if (install == ArCoreApk.InstallStatus.INSTALL_REQUESTED) { installRequested = true; return }
                val s = Session(this)
                chooseCamera(s)?.let { s.cameraConfig = it }
                s.configure(Config(s).apply {
                    focusMode = Config.FocusMode.AUTO
                    updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
                    planeFindingMode = Config.PlaneFindingMode.HORIZONTAL_AND_VERTICAL
                    lightEstimationMode = Config.LightEstimationMode.AMBIENT_INTENSITY
                    depthMode = if (s.isDepthModeSupported(Config.DepthMode.AUTOMATIC)) Config.DepthMode.AUTOMATIC else Config.DepthMode.DISABLED
                })
                session = s
            }
            session?.resume()
            gl.onResume()
        } catch (e: Exception) {
            status.text = "ARCore could not start: ${e.message}"
        }
    }

    /** Smallest camera image that is at least 1280 wide; otherwise the largest one offered. */
    private fun chooseCamera(s: Session): CameraConfig? {
        val filter = CameraConfigFilter(s).setFacingDirection(CameraConfig.FacingDirection.BACK)
        val all = s.getSupportedCameraConfigs(filter)
        val big = all.filter { it.imageSize.width >= 1280 }
        return if (big.isNotEmpty()) big.minByOrNull { it.imageSize.width * it.imageSize.height }
        else all.maxByOrNull { it.imageSize.width * it.imageSize.height }
    }

    override fun onPause() {
        super.onPause()
        getSharedPreferences(PREFS, MODE_PRIVATE).edit().putString(KEY_URL, server.text.toString().trim()).apply()
        gl.onPause()
        session?.pause()
    }

    override fun onDestroy() {
        super.onDestroy()
        exporter.shutdown()
        mesher.shutdown()
        session?.close()
        session = null
    }

    override fun onSurfaceCreated(g: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0.03f, 0.05f, 0.08f, 1f)
        background.createOnGlThread()
        twin.createOnGlThread()
        lastMeshMs = 0L
    }

    override fun onSurfaceChanged(g: GL10?, width: Int, height: Int) {
        GLES20.glViewport(0, 0, width, height)
        viewW = width; viewH = height; viewDirty = true
    }

    private fun displayRotation(): Int =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) display?.rotation ?: Surface.ROTATION_0
        else @Suppress("DEPRECATION") windowManager.defaultDisplay.rotation

    override fun onDrawFrame(g: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        val s = session ?: return
        if (viewDirty) { s.setDisplayGeometry(displayRotation(), viewW, viewH); viewDirty = false }
        s.setCameraTextureName(background.textureId)
        val frame = try { s.update() } catch (_: Exception) { return }
        background.draw(frame)
        val t = frame.timestamp
        if (t == 0L || t == lastFrameNs) { if (t != 0L) drawTwin(frame); if (exportRequested) startExport(s); return }
        try { step(s, frame, t) } catch (e: Exception) { showError(e) }
        drawTwin(frame)
        lastFrameNs = t
        if (exportRequested) startExport(s)
    }

    private fun step(s: Session, frame: Frame, t: Long) {
        val camera = frame.camera
        if (camera.trackingState != TrackingState.TRACKING) {
            logEvents(guard.onNotTracking(t))
            updateUi(null, "Tracking lost. Point at something with detail. (${camera.trackingFailureReason})")
            return
        }
        val cam = camera.pose.rigid()
        val anchorsNow = HashMap<Int, Rigid>()
        for ((id, p) in placed) if (p.anchor.trackingState == TrackingState.TRACKING) anchorsNow[id] = p.anchor.pose.rigid()

        val segBefore = guard.segment
        val events = guard.onFrame(t, cam, anchorsNow)
        logEvents(events)
        updateFloor(s, cam)
        if (events.any { it.type == ScanEventType.WORLD_SHIFT }) {
            shifts++
            poseHistory.clear()
            if (!floorY.isNaN()) liveMap.rebuild(anchorsNow, floorY)
        }
        if (guard.segment != segBefore) { breaks++; poseHistory.clear(); lastWalk = null }

        poseHistory.addLast(t to cam)
        while (poseHistory.size > 90) poseHistory.removeFirst()

        if (recording && writer == null && !exporting) {
            if (exported) startFresh()
            writer = ScanWriter(this, LABELS[labelIndex])
        }
        val w = writer
        if (w == null || !recording) { updateUi(cam, if (exported) "This is your scan. Tap Twin to show or hide it, or Record for a new one." else "Tap Record to start"); return }

        val refId = referenceAnchor(s, t, cam, anchorsNow) ?: return
        val ref = anchorsNow.getValue(refId)
        val rel = ref.inverse().compose(cam)

        val previous = if (poseHistory.size > 1) poseHistory[poseHistory.size - 2] else null
        val dt = if (previous != null) (t - previous.first) * 1e-9 else 0.0
        val mps = if (previous != null && dt > 0) cam.distanceTo(previous.second) / dt else 0.0
        val dps = if (previous != null && dt > 0) cam.angleDegTo(previous.second) / dt else 0.0
        val walking = !inspecting && averageSpeed() > MIN_WALK_MPS && atWalkingHeight(cam)
        val mode = if (inspecting) "INSPECT" else if (walking) "WALK" else "STAND"

        w.append("track.csv", String.format(Locale.US,
            "%d,%s,%d,%d,%.5f,%.5f,%.5f,%.6f,%.6f,%.6f,%.6f,%.5f,%.5f,%.5f,%.6f,%.6f,%.6f,%.6f,%.4f\n",
            t, mode, guard.segment, refId, rel.tx, rel.ty, rel.tz, rel.qx, rel.qy, rel.qz, rel.qw,
            cam.tx, cam.ty, cam.tz, cam.qx, cam.qy, cam.qz, cam.qw, if (floorY.isNaN()) 0.0 else floorY))

        if (walking && !floorY.isNaN() && (lastWalk?.distanceTo(cam) ?: 9.0) > WALK_STEP_M) {
            lastWalk = cam
            liveMap.addWalk(refId, ref, floorY, cam)
            w.append("walkable_trace.jsonl", JSONObject().put("timestamp_ns", t).put("tx", cam.tx).put("ty", cam.ty)
                .put("tz", cam.tz).put("anchor", refId).put("pose_in_anchor", rel.json()).toString() + "\n")
        }

        val moved = lastKf?.let { it.distanceTo(cam) > KF_MOVE_M || it.angleDegTo(cam) > KF_TURN_DEG } ?: true
        val waited = t - lastKfNs
        if (moved && waited > KF_MIN_NS && !w.busy()) {
            val exposure = exposureSeconds(frame)
            val blur = blurPixels(dps, mps, exposure, camera.imageIntrinsics.focalLength[0].toDouble())
            // Wait for a sharp moment, accepting a little more blur the longer it takes.
            val patience = ((waited - KF_MIN_NS).toDouble() / (KF_FORCE_NS - KF_MIN_NS)).coerceIn(0.0, 1.0)
            lastBlur = blur
            if (patience >= 1.0 || blur < GOOD_BLUR_PX + (POOR_BLUR_PX - GOOD_BLUR_PX) * patience) {
                if (capture(frame, t, cam, refId, ref, rel, mode, blur, exposure, w)) {
                    lastKf = cam; lastKfNs = t
                    coach.add(cam)
                }
            }
        }
        val hint = when {
            floorY.isNaN() -> "Point at the floor to find it"
            inspecting -> "Peering: heights only, not marked as floor"
            lastBlur > POOR_BLUR_PX -> "Slow down, photos are blurring"
            else -> coach.advice(coach.mask(cam))
        }
        updateUi(cam, hint)
    }

    private fun averageSpeed(): Double {
        if (poseHistory.size < 8) return 0.0
        val a = poseHistory[maxOf(0, poseHistory.size - 20)]
        val b = poseHistory.last()
        val dt = (b.first - a.first) * 1e-9
        return if (dt > 0.1) a.second.distanceTo(b.second) / dt else 0.0
    }

    /** True unless the phone is clearly above or below its usual carrying height. */
    private fun atWalkingHeight(cam: Rigid): Boolean {
        if (floorY.isNaN()) return false
        val h = cam.ty - floorY
        if (h < 0.7 || h > 2.0) return false
        val ok = walkHeights.size < 30 || kotlin.math.abs(h - walkHeights.sorted()[walkHeights.size / 2]) < WALK_HEIGHT_BAND_M
        if (ok) { walkHeights.addLast(h); while (walkHeights.size > 150) walkHeights.removeFirst() }
        return ok
    }

    /** Largest level plane well below the camera. Small stray planes are ignored. */
    private fun updateFloor(s: Session, cam: Rigid) {
        var best = 0.4f; var y = Double.NaN
        for (p in s.getAllTrackables(Plane::class.java)) {
            if (p.trackingState != TrackingState.TRACKING || p.subsumedBy != null) continue
            if (p.type != Plane.Type.HORIZONTAL_UPWARD_FACING) continue
            val area = p.extentX * p.extentZ
            val py = p.centerPose.ty().toDouble()
            if (area > best && cam.ty - py in 0.7..2.2) { best = area; y = py }
        }
        if (!y.isNaN()) {
            if (floorY.isNaN()) { floorY = y }
            else if (kotlin.math.abs(y - floorY) > 0.04) { floorY = y; liveMap.rebuild(currentAnchors(), floorY) }
        }
    }

    private fun currentAnchors(): Map<Int, Rigid> =
        placed.filterValues { it.anchor.trackingState == TrackingState.TRACKING }.mapValues { it.value.anchor.pose.rigid() }

    /** Nearest anchor in this segment, creating one when the phone gets too far from the others. */
    private fun referenceAnchor(s: Session, t: Long, cam: Rigid, now: HashMap<Int, Rigid>): Int? {
        val near = now.filterKeys { placed.getValue(it).segment == guard.segment }.minByOrNull { it.value.distanceTo(cam) }
        if (near != null && (near.value.distanceTo(cam) < ANCHOR_SPACING_M || placed.size >= MAX_ANCHORS)) return near.key
        return try {
            val a = s.createAnchor(Pose.makeTranslation(cam.tx.toFloat(), cam.ty.toFloat(), cam.tz.toFloat()))
            val id = nextAnchorId++
            placed[id] = Placed(a, guard.segment, t)
            now[id] = a.pose.rigid()
            id
        } catch (_: Exception) {
            near?.key
        }
    }

    private fun exposureSeconds(frame: Frame): Double = try {
        frame.imageMetadata.getLong(ImageMetadata.SENSOR_EXPOSURE_TIME) * 1e-9
    } catch (_: Exception) { 0.02 }

    private inline fun <T> use(open: () -> Image, block: (Image) -> T): T? {
        val image = try { open() } catch (_: Exception) { return null }
        return try { block(image) } finally { image.close() }
    }

    private fun capture(
        frame: Frame, t: Long, cam: Rigid, refId: Int, ref: Rigid, rel: Rigid,
        mode: String, blur: Double, exposure: Double, w: ScanWriter
    ): Boolean {
        val id = String.format(Locale.US, "kf_%04d", w.nextKeyframeIndex())
        var width = 0; var height = 0; var imageNs = 0L
        val nv21 = use({ frame.acquireCameraImage() }) {
            width = it.width; height = it.height; imageNs = it.timestamp
            ScanWriter.nv21(it)
        } ?: return false

        val files = HashMap<String, ByteArray>()
        val row = JSONObject()
        row.put("kf_id", id).put("index", w.nextKeyframeIndex()).put("timestamp_ns", t).put("image_timestamp_ns", imageNs)
        row.put("manual_snap", false).put("tracking_state", "TRACKING").put("mode", mode).put("segment", guard.segment)
        row.put("rgb_file", "frames/$id.jpg").put("blur_px", blur).put("exposure_s", exposure)
        row.put("light", frame.lightEstimate.pixelIntensity.toDouble())
        row.put("floor_y", if (floorY.isNaN()) JSONObject.NULL else floorY)
        row.put("camera_pose", cam.json()).put("ref_anchor", refId).put("pose_in_anchor", rel.json())

        // Raw depth can be older than this frame, so it is saved with the pose from its own time.
        var dw = 0; var dh = 0; var depthNs = 0L
        val raw = use({ frame.acquireRawDepthImage16Bits() }) {
            dw = it.width; dh = it.height; depthNs = it.timestamp
            ScanWriter.tight(it, 2)
        }
        val fresh = raw != null && depthNs != lastDepthNs
        if (raw != null && fresh) {
            lastDepthNs = depthNs
            files["depth/${id}_depth.bin"] = raw
            use({ frame.acquireRawDepthConfidenceImage() }) { ScanWriter.tight(it, 1) }?.let { files["depth/${id}_conf.bin"] = it }
            val at = poseHistory.minByOrNull { kotlin.math.abs(it.first - depthNs) }
            val gapMs = if (at != null) kotlin.math.abs(at.first - depthNs) / 1e6 else 1e9
            row.put("depth_timestamp_ns", depthNs).put("depth_pose_gap_ms", gapMs)
            row.put("depth_pose_in_anchor", (if (at != null && gapMs < 40) ref.inverse().compose(at.second) else rel).json())
        }
        var sw = 0; var sh = 0
        val smooth = use({ frame.acquireDepthImage16Bits() }) { sw = it.width; sh = it.height; ScanWriter.tight(it, 2) }
        if (smooth != null) files["depth/${id}_smooth.bin"] = smooth
        row.put("depth_file", if (files.containsKey("depth/${id}_depth.bin")) "depth/${id}_depth.bin" else JSONObject.NULL)
        row.put("conf_file", if (files.containsKey("depth/${id}_conf.bin")) "depth/${id}_conf.bin" else JSONObject.NULL)
        row.put("depth_width", if (fresh) dw else 0).put("depth_height", if (fresh) dh else 0)
        row.put("depth_mode", if (fresh) "raw_16bit_mm" else "none")
        row.put("smooth_file", if (smooth != null) "depth/${id}_smooth.bin" else JSONObject.NULL)
        row.put("smooth_width", sw).put("smooth_height", sh)

        val k = frame.camera.imageIntrinsics
        row.put("intrinsics", JSONObject()
            .put("fx", k.focalLength[0].toDouble()).put("fy", k.focalLength[1].toDouble())
            .put("cx", k.principalPoint[0].toDouble()).put("cy", k.principalPoint[1].toDouble())
            .put("width", k.imageDimensions[0]).put("height", k.imageDimensions[1]))

        // Where the photo's corners land in the depth image (0..1). Measured by ARCore, so no crop is assumed.
        val corners = floatArrayOf(0f, 0f, width.toFloat(), 0f, 0f, height.toFloat())
        val uv = FloatArray(6)
        frame.transformCoordinates2d(Coordinates2d.IMAGE_PIXELS, corners, Coordinates2d.TEXTURE_NORMALIZED, uv)
        val uvJson = JSONArray()
        for (v in uv) uvJson.put(v.toDouble())
        row.put("image_to_depth_uv", uvJson)
        w.writeKeyframe(row, nv21, width, height, files)

        if (smooth != null && !floorY.isNaN()) {
            liveMap.addDepth(refId, ref, floorY, unproject(smooth, sw, sh, uv, width, height, k.focalLength, k.principalPoint, rel))
        }
        return true
    }

    /** Depth pixels to points in the anchor's frame, using ARCore's own photo-to-depth mapping. */
    private fun unproject(
        depth: ByteArray, dw: Int, dh: Int, uv: FloatArray, iw: Int, ih: Int,
        focal: FloatArray, centre: FloatArray, camInAnchor: Rigid
    ): FloatArray {
        val b = ByteBuffer.wrap(depth).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        val ax = (uv[2] - uv[0]) / iw; val ay = (uv[3] - uv[1]) / iw
        val bx = (uv[4] - uv[0]) / ih; val by = (uv[5] - uv[1]) / ih
        val det = ax * by - bx * ay
        if (kotlin.math.abs(det) < 1e-12f) return FloatArray(0)
        val out = FloatArray(((dw + 3) / 4) * ((dh + 3) / 4) * 3)
        var n = 0
        for (r in 0 until dh step 4) for (c in 0 until dw step 4) {
            val mm = b.get(r * dw + c).toInt() and 0xffff
            if (mm < 300 || mm > 3500) continue
            val du = (c + 0.5f) / dw - uv[0]; val dv = (r + 0.5f) / dh - uv[1]
            val px = (du * by - dv * bx) / det
            val py = (dv * ax - du * ay) / det
            val z = mm / 1000.0
            val p = camInAnchor.apply((px - centre[0]) / focal[0] * z, -(py - centre[1]) / focal[1] * z, -z)
            out[n++] = p[0].toFloat(); out[n++] = p[1].toFloat(); out[n++] = p[2].toFloat()
        }
        return out.copyOf(n)
    }

    private fun logEvents(events: List<ScanEvent>) {
        val w = writer ?: return
        for (e in events) w.append("events.jsonl", JSONObject().put("timestamp_ns", e.timestampNs).put("type", e.type.name)
            .put("metres", e.metres).put("degrees", e.degrees).put("segment", e.segment).toString() + "\n")
    }

    private fun updateUi(cam: Rigid?, hint: String) {
        val now = System.currentTimeMillis()
        if (now - lastUiMs < 250) return
        lastUiMs = now
        if (cam != null) {
            mapView.show(liveMap, liveMap.snapshot(), cam, coach.mask(cam))
        }
        val text = String.format(Locale.US, "%s  %d photos  %d%% of spots done  %d shifts fixed  %d breaks",
            if (recording) "REC" else "Ready", writer?.keyframes ?: 0, (coach.doneFraction() * 100).toInt(), shifts, breaks)
        if (!exporting) runOnUiThread { status.text = text; advice.text = hint }
    }

    private fun showError(e: Exception) = runOnUiThread { advice.text = "Scanner error: ${e.javaClass.simpleName} ${e.message}" }

    private fun onExportTapped() {
        if (exporting) return
        getSharedPreferences(PREFS, MODE_PRIVATE).edit().putString(KEY_URL, server.text.toString().trim()).apply()
        recording = false
        btnRec.text = "Record"
        exportRequested = true
    }

    /** Runs on the GL thread so the anchors' final poses are read safely, then hands off. */
    private fun startExport(s: Session) {
        exportRequested = false
        val w = writer
        val retry = savedZip
        if (w == null || w.keyframes == 0) {
            if (retry == null) { runOnUiThread { advice.text = "Nothing recorded yet." }; return }
            exporting = true
            send(retry)
            return
        }
        exporting = true
        val anchors = JSONArray()
        for ((id, p) in placed) {
            val r = p.anchor.pose.rigid()
            anchors.put(r.json().put("anchor_id", "ref_$id").put("id", id).put("label", "reference").put("segment", p.segment)
                .put("created_ns", p.createdNs).put("created_keyframe", 0).put("tracking_state", p.anchor.trackingState.name))
        }
        val planes = JSONArray()
        for (p in s.getAllTrackables(Plane::class.java)) {
            if (p.subsumedBy != null) continue
            val c = p.centerPose
            planes.put(JSONObject().put("type", p.type.name).put("extent_x", p.extentX.toDouble()).put("extent_z", p.extentZ.toDouble())
                .put("center_xyz", JSONArray().put(c.tx().toDouble()).put(c.ty().toDouble()).put(c.tz().toDouble())))
        }
        val extra = JSONObject().put("world_shifts", shifts).put("segments", guard.segment + 1).put("spots_done", coach.doneFraction())
        val floor = if (floorY.isNaN()) 0.0 else floorY
        // Keep the map and its anchors, so the twin can be shown over the real room.
        writer = null
        exported = true
        lastMeshMs = 0L
        runOnUiThread { setTwin(true); advice.text = "Zipping..." }
        exporter.execute {
            try {
                val zip = w.finish(anchors, planes, floor, extra)
                savedZip = zip
                send(zip)
            } catch (e: Exception) {
                exporting = false
                showError(e)
            }
        }
    }

    private fun startFresh() {
        for (p in placed.values) p.anchor.detach()
        placed.clear(); walkHeights.clear(); poseHistory.clear()
        guard = JumpGuard(); liveMap = LiveMap(); coach = PanCoach()
        lastKf = null; lastWalk = null; lastKfNs = 0L; shifts = 0; breaks = 0
        exported = false
        twin.submit(FloatArray(0))
        runOnUiThread { setTwin(false) }
    }

    private fun setTwin(on: Boolean) {
        showTwin = on
        btnTwin.text = if (on) "Hide twin" else "Twin"
    }

    /** The scanned 2.5D twin over the live picture. The mesh is rebuilt off the GL thread, at most once a second. */
    private fun drawTwin(frame: Frame) {
        val camera = frame.camera
        if (!showTwin || floorY.isNaN() || camera.trackingState != TrackingState.TRACKING) return
        val now = System.currentTimeMillis()
        if (!meshing && now - lastMeshMs > 1000) {
            lastMeshMs = now
            meshing = true
            val map = liveMap
            // Rebuild from the anchors' current poses, so the overlay follows ARCore's own corrections.
            map.rebuild(currentAnchors(), floorY)
            val floor = floorY
            mesher.execute { try { twin.submit(TwinMesh.build(map, map.snapshot(), floor)) } finally { meshing = false } }
        }
        camera.getViewMatrix(viewM, 0)
        camera.getProjectionMatrix(projM, 0, 0.05f, 30f)
        twin.draw(viewM, projM)
    }

    private fun send(zip: File) {
        val url = getSharedPreferences(PREFS, MODE_PRIVATE).getString(KEY_URL, "") ?: ""
        exporter.execute {
            runOnUiThread { advice.text = String.format(Locale.US, "Sending %.0f MB...", zip.length() / 1e6) }
            val message = ScanWriter.upload(zip, url)
            exporting = false
            runOnUiThread { status.text = zip.name; advice.text = message }
        }
    }
}

private fun Pose.rigid() = Rigid(
    qx().toDouble(), qy().toDouble(), qz().toDouble(), qw().toDouble(), tx().toDouble(), ty().toDouble(), tz().toDouble()
)

private fun Rigid.json(): JSONObject = JSONObject()
    .put("tx", tx).put("ty", ty).put("tz", tz).put("qx", qx).put("qy", qy).put("qz", qz).put("qw", qw)
