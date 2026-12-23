package com.doomscan.capture.anchorscan

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.util.AttributeSet
import android.view.View
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

/** Top-down 2.5D map, centred on the phone, with a ring that shows which directions still need photos. */
class MapView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    private var cells: Map<Long, LiveMap.Cell> = emptyMap()
    private var map: LiveMap? = null
    private var cam: Rigid? = null
    private var mask = 0
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val halfWidthM = 3.0

    fun show(map: LiveMap, cells: Map<Long, LiveMap.Cell>, cam: Rigid, mask: Int) {
        this.map = map; this.cells = cells; this.cam = cam; this.mask = mask
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        canvas.drawColor(Color.argb(205, 8, 13, 20))
        val m = map ?: return
        val c = cam ?: return
        val cx = width / 2f; val cy = height / 2f
        val s = min(width, height) / (2 * halfWidthM).toFloat()
        paint.style = Paint.Style.FILL
        val px = (m.cell * s).toFloat() + 0.6f
        for ((k, cell) in cells) {
            val x = cx + ((m.keyX(k) * m.cell - c.tx) * s).toFloat()
            val y = cy + ((m.keyZ(k) * m.cell - c.tz) * s).toFloat()
            if (x < -px || y < -px || x > width || y > height) continue
            paint.color = when (cell.kind()) {
                CellKind.WALKED -> Color.rgb(46, 204, 113)
                CellKind.OPEN_FLOOR -> Color.rgb(28, 84, 58)
                CellKind.WALL -> Color.rgb(92, 225, 255)
                CellKind.OBSTACLE -> if (cell.topMetres() <= 0.55) Color.rgb(240, 200, 70) else Color.rgb(240, 130, 50)
                CellKind.UNKNOWN -> continue
            }
            canvas.drawRect(x, y, x + px, y + px, paint)
        }
        // Direction ring: outer = level, middle = down, inner = up
        paint.style = Paint.Style.STROKE
        val r0 = min(width, height) * 0.47f
        for (t in 0 until 3) {
            val r = r0 - when (t) { 1 -> 0f; 0 -> 11f; else -> 22f }
            paint.strokeWidth = 7f
            for (i in 0 until 8) {
                val on = mask and (1 shl (t * 8 + i)) != 0
                paint.color = if (on) Color.rgb(46, 204, 113) else Color.argb(110, 200, 200, 200)
                canvas.drawArc(cx - r, cy - r, cx + r, cy + r, i * 45f - 90f - 20f, 40f, false, paint)
            }
        }
        // You are here
        val f = c.forward()
        val a = atan2(f[2], f[0])
        val path = Path()
        path.moveTo(cx + (18 * cos(a)).toFloat(), cy + (18 * sin(a)).toFloat())
        path.lineTo(cx + (12 * cos(a + 2.5)).toFloat(), cy + (12 * sin(a + 2.5)).toFloat())
        path.lineTo(cx + (12 * cos(a - 2.5)).toFloat(), cy + (12 * sin(a - 2.5)).toFloat())
        path.close()
        paint.style = Paint.Style.FILL
        paint.color = Color.WHITE
        canvas.drawPath(path, paint)
    }
}
