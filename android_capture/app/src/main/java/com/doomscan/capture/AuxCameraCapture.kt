package com.doomscan.capture

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.view.Surface
import android.view.TextureView
import java.util.concurrent.atomic.AtomicReference

/**
 * Experimental concurrent 2nd-camera (Front/Selfie Camera2) capture alongside ARCore rear camera.
 *
 * On Pixel 8a (Android 14/15), checks `CameraManager.concurrentCameraIds` and opens the front
 * camera into a small PiP TextureView + low-overhead JPEG ImageReader so each keyframe can grab
 * a synchronized secondary view (`frames_aux/kf_XXXX_aux.jpg`). If ARCore holds an exclusive lock
 * on a given build, fails gracefully with a clear status string without ever crashing ARCore.
 */
class AuxCameraCapture(
    private val context: Context,
    private val previewView: TextureView,
    private val onStatusChanged: (String) -> Unit
) {
    private val latestJpeg = AtomicReference<ByteArray?>(null)
    private var thread: HandlerThread? = null
    private var handler: Handler? = null
    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var imageReader: ImageReader? = null
    private var previewSurface: Surface? = null

    @Volatile
    var isRunning: Boolean = false
        private set

    fun consumeLatestJpeg(): ByteArray? = latestJpeg.get()

    @SuppressLint("MissingPermission")
    fun start() {
        if (isRunning) return
        val cm = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val frontId = findConcurrentFrontCameraId(cm)
        if (frontId == null) {
            onStatusChanged("2-CAM: No concurrent front camera reported by HAL")
            return
        }

        val t = HandlerThread("DoomAuxCam").also { it.start() }
        thread = t
        val h = Handler(t.looper)
        handler = h

        val openNow = {
            try {
                cm.openCamera(
                    frontId,
                    object : CameraDevice.StateCallback() {
                        override fun onOpened(camera: CameraDevice) {
                            cameraDevice = camera
                            startSession(camera, h)
                        }

                        override fun onDisconnected(camera: CameraDevice) {
                            stop()
                            onStatusChanged("2-CAM: disconnected (ARCore priority)")
                        }

                        override fun onError(camera: CameraDevice, error: Int) {
                            stop()
                            onStatusChanged("2-CAM: HAL locked (err=$error)")
                        }
                    },
                    h
                )
            } catch (e: Exception) {
                stop()
                onStatusChanged("2-CAM unavailable (${e.javaClass.simpleName})")
            }
        }

        if (previewView.isAvailable) {
            openNow()
        } else {
            previewView.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
                override fun onSurfaceTextureAvailable(st: SurfaceTexture, w: Int, hgt: Int) {
                    openNow()
                }
                override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, w: Int, hgt: Int) {}
                override fun onSurfaceTextureDestroyed(st: SurfaceTexture): Boolean {
                    stop()
                    return true
                }
                override fun onSurfaceTextureUpdated(st: SurfaceTexture) {}
            }
        }
    }

    private fun startSession(camera: CameraDevice, h: Handler) {
        try {
            val st = previewView.surfaceTexture ?: run {
                onStatusChanged("2-CAM: preview surface not ready")
                return
            }
            st.setDefaultBufferSize(640, 480)
            val surf = Surface(st)
            previewSurface = surf

            val reader = ImageReader.newInstance(640, 480, ImageFormat.JPEG, 2)
            reader.setOnImageAvailableListener({ r ->
                val img = r.acquireLatestImage() ?: return@setOnImageAvailableListener
                try {
                    val buf = img.planes[0].buffer
                    val bytes = ByteArray(buf.remaining())
                    buf.get(bytes)
                    latestJpeg.set(bytes)
                } finally {
                    img.close()
                }
            }, h)
            imageReader = reader

            @Suppress("DEPRECATION")
            camera.createCaptureSession(
                listOf(surf, reader.surface),
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(session: CameraCaptureSession) {
                        captureSession = session
                        try {
                            val req = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                                addTarget(surf)
                                addTarget(reader.surface)
                            }.build()
                            session.setRepeatingRequest(req, null, h)
                            isRunning = true
                            onStatusChanged("2-CAM: LIVE (rear ARCore + front 640x480)")
                        } catch (e: Exception) {
                            stop()
                            onStatusChanged("2-CAM session err: ${e.message}")
                        }
                    }

                    override fun onConfigureFailed(session: CameraCaptureSession) {
                        stop()
                        onStatusChanged("2-CAM: concurrent session rejected by HAL")
                    }
                },
                h
            )
        } catch (e: Exception) {
            stop()
            onStatusChanged("2-CAM config err: ${e.message}")
        }
    }

    fun stop() {
        isRunning = false
        try { captureSession?.close() } catch (_: Exception) {}
        try { cameraDevice?.close() } catch (_: Exception) {}
        try { imageReader?.close() } catch (_: Exception) {}
        try { previewSurface?.release() } catch (_: Exception) {}
        captureSession = null
        cameraDevice = null
        imageReader = null
        previewSurface = null
        thread?.quitSafely()
        thread = null
        handler = null
    }

    private fun findConcurrentFrontCameraId(cm: CameraManager): String? {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            for (combo in cm.concurrentCameraIds) {
                var hasBack = false
                var frontCandidate: String? = null
                for (cid in combo) {
                    val facing = cm.getCameraCharacteristics(cid).get(CameraCharacteristics.LENS_FACING)
                    if (facing == CameraCharacteristics.LENS_FACING_BACK) hasBack = true
                    if (facing == CameraCharacteristics.LENS_FACING_FRONT) frontCandidate = cid
                }
                if (hasBack && frontCandidate != null) return frontCandidate
            }
        }
        // Fallback: try first front-facing camera ID directly
        for (cid in cm.cameraIdList) {
            val facing = cm.getCameraCharacteristics(cid).get(CameraCharacteristics.LENS_FACING)
            if (facing == CameraCharacteristics.LENS_FACING_FRONT) return cid
        }
        return null
    }
}
