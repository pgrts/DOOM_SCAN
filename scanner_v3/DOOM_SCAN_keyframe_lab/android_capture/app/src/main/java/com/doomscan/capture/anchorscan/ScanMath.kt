package com.doomscan.capture.anchorscan

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.floor
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Plain-Kotlin logic for the anchor scanner. No Android or ARCore imports, so it can be unit tested on a PC.
 * World convention is ARCore's: metres, right-handed, Y up, camera looks along -Z.
 */
data class Rigid(
    val qx: Double, val qy: Double, val qz: Double, val qw: Double,
    val tx: Double, val ty: Double, val tz: Double
) {
    fun rotate(x: Double, y: Double, z: Double): DoubleArray {
        val ux = 2 * (qy * z - qz * y)
        val uy = 2 * (qz * x - qx * z)
        val uz = 2 * (qx * y - qy * x)
        return doubleArrayOf(
            x + qw * ux + (qy * uz - qz * uy),
            y + qw * uy + (qz * ux - qx * uz),
            z + qw * uz + (qx * uy - qy * ux)
        )
    }

    fun apply(x: Double, y: Double, z: Double): DoubleArray {
        val r = rotate(x, y, z)
        r[0] += tx; r[1] += ty; r[2] += tz
        return r
    }

    /** this * o : first apply o, then this. */
    fun compose(o: Rigid): Rigid {
        val t = apply(o.tx, o.ty, o.tz)
        return Rigid(
            qw * o.qx + qx * o.qw + qy * o.qz - qz * o.qy,
            qw * o.qy - qx * o.qz + qy * o.qw + qz * o.qx,
            qw * o.qz + qx * o.qy - qy * o.qx + qz * o.qw,
            qw * o.qw - qx * o.qx - qy * o.qy - qz * o.qz,
            t[0], t[1], t[2]
        )
    }

    fun inverse(): Rigid {
        val c = Rigid(-qx, -qy, -qz, qw, 0.0, 0.0, 0.0)
        val t = c.rotate(tx, ty, tz)
        return Rigid(-qx, -qy, -qz, qw, -t[0], -t[1], -t[2])
    }

    fun distanceTo(o: Rigid): Double {
        val dx = tx - o.tx; val dy = ty - o.ty; val dz = tz - o.tz
        return sqrt(dx * dx + dy * dy + dz * dz)
    }

    fun angleDegTo(o: Rigid): Double {
        val d = min(1.0, abs(qx * o.qx + qy * o.qy + qz * o.qz + qw * o.qw))
        return Math.toDegrees(2 * acos(d))
    }

    /** Camera viewing direction in world space. */
    fun forward(): DoubleArray = rotate(0.0, 0.0, -1.0)
}

enum class ScanEventType { WORLD_SHIFT, CAMERA_BREAK, TRACKING_LOST, TRACKING_BACK }

data class ScanEvent(
    val timestampNs: Long, val type: ScanEventType, val metres: Double, val degrees: Double, val segment: Int
)

/**
 * Separates two things that look alike in raw world coordinates:
 *  - WORLD_SHIFT: ARCore moved its map (anchors move too). Harmless if poses are stored relative to an anchor.
 *  - CAMERA_BREAK: the camera jumped relative to nearby anchors faster than a person can move.
 *    A new segment starts, and the PC tool has to re-join it using photos.
 */
class JumpGuard(
    private val shiftMetres: Double = 0.03,
    private val maxSpeedMps: Double = 3.0,
    private val slackMetres: Double = 0.10,
    private val maxTurnDegPerSec: Double = 500.0
) {
    var segment: Int = 0
        private set
    private var lastNs = 0L
    private var lastCam: Rigid? = null
    private var lastAnchors: Map<Int, Rigid> = emptyMap()
    private var lost = false

    fun onNotTracking(timestampNs: Long): List<ScanEvent> {
        if (lost || lastCam == null) return emptyList()
        lost = true
        return listOf(ScanEvent(timestampNs, ScanEventType.TRACKING_LOST, 0.0, 0.0, segment))
    }

    fun onFrame(timestampNs: Long, cam: Rigid, anchors: Map<Int, Rigid>): List<ScanEvent> {
        val out = ArrayList<ScanEvent>()
        val prevCam = lastCam
        if (lost) {
            lost = false
            out.add(ScanEvent(timestampNs, ScanEventType.TRACKING_BACK, 0.0, 0.0, segment))
        }
        if (prevCam != null && timestampNs > lastNs) {
            val dt = (timestampNs - lastNs) * 1e-9
            var worst = 0.0; var worstDeg = 0.0
            var nearest: Int? = null; var nearestD = Double.MAX_VALUE
            for ((id, now) in anchors) {
                val before = lastAnchors[id] ?: continue
                val s = now.distanceTo(before)
                if (s > worst) { worst = s; worstDeg = now.angleDegTo(before) }
                val d = before.distanceTo(prevCam)
                if (d < nearestD) { nearestD = d; nearest = id }
            }
            if (worst > shiftMetres) {
                out.add(ScanEvent(timestampNs, ScanEventType.WORLD_SHIFT, worst, worstDeg, segment))
            }
            val moved: Double; val turned: Double
            val id = nearest
            if (id != null) {
                val relBefore = lastAnchors.getValue(id).inverse().compose(prevCam)
                val relNow = anchors.getValue(id).inverse().compose(cam)
                moved = relNow.distanceTo(relBefore); turned = relNow.angleDegTo(relBefore)
            } else {
                moved = cam.distanceTo(prevCam); turned = cam.angleDegTo(prevCam)
            }
            if (moved > slackMetres + maxSpeedMps * dt || turned > 10.0 + maxTurnDegPerSec * dt) {
                segment += 1
                out.add(ScanEvent(timestampNs, ScanEventType.CAMERA_BREAK, moved, turned, segment))
            }
        }
        lastNs = timestampNs
        lastCam = cam
        lastAnchors = HashMap(anchors)
        return out
    }
}

enum class CellKind { UNKNOWN, WALKED, OPEN_FLOOR, OBSTACLE, WALL }

/**
 * Live 2.5D map. Observations are kept relative to anchors, so when ARCore moves its world the map is
 * rebuilt instead of being left torn. Heights are metres above the floor.
 */
class LiveMap(val cell: Double = 0.10) {
    companion object {
        const val BINS = 24
        const val BIN_M = 0.10
        const val MAX_BATCHES = 900
        const val BODY_RADIUS_M = 0.20
        const val PHONE_AHEAD_OF_BODY_M = 0.30
        const val MIN_HITS = 3
    }

    class Cell {
        var walked = 0
        var floorHits = 0
        val bins = ShortArray(BINS)
        fun topMetres(): Double {
            for (b in BINS - 1 downTo 0) if (bins[b] >= MIN_HITS) return (b + 1) * BIN_M
            return 0.0
        }
        /** Lowest solid thing above the floor; 0 when nothing is there. */
        fun undersideMetres(): Double {
            for (b in 0 until BINS) if (bins[b] >= MIN_HITS) return b * BIN_M
            return 0.0
        }
        fun kind(): CellKind {
            val top = topMetres()
            return when {
                walked > 0 -> CellKind.WALKED
                top >= 1.7 -> CellKind.WALL
                top > 0.0 -> CellKind.OBSTACLE
                floorHits >= MIN_HITS -> CellKind.OPEN_FLOOR
                else -> CellKind.UNKNOWN
            }
        }
    }

    /** xyz triples in the anchor's frame. */
    private class Batch(val anchor: Int, val xyz: FloatArray, val walk: Boolean, val hx: Float, val hz: Float)

    private val batches = ArrayList<Batch>()
    private val cells = HashMap<Long, Cell>()

    @Synchronized fun addDepth(anchor: Int, anchorPose: Rigid, floorY: Double, xyzInAnchor: FloatArray) {
        if (batches.size >= MAX_BATCHES) return
        val b = Batch(anchor, xyzInAnchor, false, 0f, 0f)
        batches.add(b); stamp(b, anchorPose, floorY)
    }

    @Synchronized fun addWalk(anchor: Int, anchorPose: Rigid, floorY: Double, camWorld: Rigid) {
        val inv = anchorPose.inverse()
        val p = inv.apply(camWorld.tx, camWorld.ty, camWorld.tz)
        val f = camWorld.forward()
        val n = sqrt(f[0] * f[0] + f[2] * f[2])
        val hx = if (n > 0.2) f[0] / n else 0.0
        val hz = if (n > 0.2) f[2] / n else 0.0
        val h = inv.rotate(hx, 0.0, hz)
        val b = Batch(anchor, floatArrayOf(p[0].toFloat(), p[1].toFloat(), p[2].toFloat()), true, h[0].toFloat(), h[2].toFloat())
        batches.add(b); stamp(b, anchorPose, floorY)
    }

    @Synchronized fun rebuild(anchorPoses: Map<Int, Rigid>, floorY: Double) {
        cells.clear()
        for (b in batches) anchorPoses[b.anchor]?.let { stamp(b, it, floorY) }
    }

    @Synchronized fun snapshot(): Map<Long, Cell> = HashMap(cells)

    private fun stamp(b: Batch, a: Rigid, floorY: Double) {
        if (b.walk) {
            val p = a.apply(b.xyz[0].toDouble(), b.xyz[1].toDouble(), b.xyz[2].toDouble())
            val h = a.rotate(b.hx.toDouble(), 0.0, b.hz.toDouble())
            val x = p[0] - h[0] * PHONE_AHEAD_OF_BODY_M
            val z = p[2] - h[2] * PHONE_AHEAD_OF_BODY_M
            val r = (BODY_RADIUS_M / cell).toInt()
            for (i in -r..r) for (j in -r..r) if (i * i + j * j <= r * r) at(x + i * cell, z + j * cell).walked++
            return
        }
        var i = 0
        while (i + 2 < b.xyz.size) {
            val p = a.apply(b.xyz[i].toDouble(), b.xyz[i + 1].toDouble(), b.xyz[i + 2].toDouble())
            val h = p[1] - floorY
            i += 3
            if (h < -0.25 || h >= BINS * BIN_M) continue
            val c = at(p[0], p[2])
            if (h < 0.10) c.floorHits++ else {
                val k = (h / BIN_M).toInt()
                if (c.bins[k] < Short.MAX_VALUE) c.bins[k]++
            }
        }
    }

    private fun at(x: Double, z: Double): Cell = cells.getOrPut(key(ix(x), ix(z))) { Cell() }
    fun ix(v: Double): Int = floor(v / cell).toInt()
    fun key(i: Int, j: Int): Long = (i.toLong() shl 32) or (j.toLong() and 0xffffffffL)
    fun keyX(k: Long): Int = (k shr 32).toInt()
    fun keyZ(k: Long): Int = k.toInt()
}

/**
 * Tracks which directions have been photographed at each spot, so the user is told where to pan.
 * 8 compass sectors x 3 tilts (down, level, up). A spot is a 1.2 m square.
 */
class PanCoach(private val spot: Double = 1.2) {
    private val seen = HashMap<Long, Int>()

    private fun key(x: Double, z: Double): Long {
        val i = floor(x / spot).toInt(); val j = floor(z / spot).toInt()
        return (i.toLong() shl 32) or (j.toLong() and 0xffffffffL)
    }

    @Synchronized fun add(cam: Rigid) {
        val f = cam.forward()
        val yaw = Math.toDegrees(atan2(f[0], -f[2])).let { if (it < 0) it + 360 else it }
        val pitch = Math.toDegrees(atan2(f[1], sqrt(f[0] * f[0] + f[2] * f[2])))
        val s = (((yaw + 22.5) / 45).toInt()) % 8
        val t = if (pitch < -30) 0 else if (pitch > 12) 2 else 1
        val k = key(cam.tx, cam.tz)
        seen[k] = (seen[k] ?: 0) or (1 shl (t * 8 + s))
    }

    @Synchronized fun mask(cam: Rigid): Int = seen[key(cam.tx, cam.tz)] ?: 0

    fun counts(mask: Int): IntArray = IntArray(3) { Integer.bitCount((mask shr (it * 8)) and 0xff) }

    fun advice(mask: Int): String {
        val c = counts(mask)
        return when {
            c[1] < 6 -> "Turn slowly: ${c[1]}/6 directions"
            c[0] < 4 -> "Tilt down at the floor: ${c[0]}/4"
            c[2] < 2 -> "Tilt up at wall tops: ${c[2]}/2"
            else -> "Spot done. Walk on."
        }
    }

    @Synchronized fun doneFraction(): Double {
        if (seen.isEmpty()) return 0.0
        return seen.values.count { val c = counts(it); c[1] >= 6 && c[0] >= 4 && c[2] >= 2 }.toDouble() / seen.size
    }
}

/** Expected motion blur in pixels, from phone motion and exposure time. */
fun blurPixels(degPerSec: Double, mps: Double, exposureSec: Double, focalPx: Double, sceneMetres: Double = 1.5): Double =
    (Math.toRadians(degPerSec) + mps / sceneMetres) * exposureSec * focalPx

/**
 * Turns the 2.5D map into triangles for the live overlay: green floor where you walked, solid blocks where things are.
 * Each vertex is x, y, z, r, g, b, a in ARCore world space.
 */
object TwinMesh {
    const val FLOATS = 7
    private const val MAX_CELLS = 14000

    fun build(map: LiveMap, cells: Map<Long, LiveMap.Cell>, floorY: Double): FloatArray {
        val out = FloatList()
        val s = map.cell
        val heights = HashMap<Long, Double>()
        for ((k, c) in cells) heights[k] = if (c.kind() == CellKind.OBSTACLE || c.kind() == CellKind.WALL) c.topMetres() else 0.0
        var n = 0
        for ((k, c) in cells) {
            if (n++ > MAX_CELLS) break
            val i = map.keyX(k); val j = map.keyZ(k)
            val x0 = i * s; val z0 = j * s; val x1 = x0 + s; val z1 = z0 + s
            val h = heights.getValue(k)
            when (c.kind()) {
                CellKind.UNKNOWN -> continue
                CellKind.WALKED -> { flat(out, x0, x1, z0, z1, floorY + 0.01, 0.18, 0.80, 0.44, 0.45); continue }
                CellKind.OPEN_FLOOR -> { flat(out, x0, x1, z0, z1, floorY + 0.01, 0.10, 0.45, 0.30, 0.25); continue }
                else -> Unit
            }
            val r: Double; val g: Double; val b: Double
            if (c.kind() == CellKind.WALL) { r = 0.36; g = 0.88; b = 1.0 }
            else if (h <= 0.55) { r = 0.94; g = 0.78; b = 0.27 } else { r = 0.94; g = 0.51; b = 0.20 }
            val y1 = floorY + h
            flat(out, x0, x1, z0, z1, y1, r, g, b, 0.55)
            // Sides only where the neighbour is lower, so blocks merge into clean shapes.
            side(out, x0, z0, x0, z1, floorY + (heights[map.key(i - 1, j)] ?: 0.0), y1, r * 0.75, g * 0.75, b * 0.75)
            side(out, x1, z0, x1, z1, floorY + (heights[map.key(i + 1, j)] ?: 0.0), y1, r * 0.75, g * 0.75, b * 0.75)
            side(out, x0, z0, x1, z0, floorY + (heights[map.key(i, j - 1)] ?: 0.0), y1, r * 0.6, g * 0.6, b * 0.6)
            side(out, x0, z1, x1, z1, floorY + (heights[map.key(i, j + 1)] ?: 0.0), y1, r * 0.6, g * 0.6, b * 0.6)
        }
        return out.toArray()
    }

    private fun flat(o: FloatList, x0: Double, x1: Double, z0: Double, z1: Double, y: Double, r: Double, g: Double, b: Double, a: Double) {
        o.add(x0, y, z0, r, g, b, a); o.add(x1, y, z0, r, g, b, a); o.add(x1, y, z1, r, g, b, a)
        o.add(x0, y, z0, r, g, b, a); o.add(x1, y, z1, r, g, b, a); o.add(x0, y, z1, r, g, b, a)
    }

    private fun side(o: FloatList, xa: Double, za: Double, xb: Double, zb: Double, y0: Double, y1: Double, r: Double, g: Double, b: Double) {
        if (y0 >= y1) return
        val a = 0.55
        o.add(xa, y0, za, r, g, b, a); o.add(xb, y0, zb, r, g, b, a); o.add(xb, y1, zb, r, g, b, a)
        o.add(xa, y0, za, r, g, b, a); o.add(xb, y1, zb, r, g, b, a); o.add(xa, y1, za, r, g, b, a)
    }

    private class FloatList {
        private var a = FloatArray(1 shl 16)
        private var n = 0
        fun add(vararg v: Double) {
            if (n + v.size > a.size) a = a.copyOf(a.size * 2)
            for (x in v) a[n++] = x.toFloat()
        }
        fun toArray(): FloatArray = a.copyOf(n)
    }
}
