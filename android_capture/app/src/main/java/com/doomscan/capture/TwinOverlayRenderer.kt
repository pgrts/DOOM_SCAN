package com.doomscan.capture

import android.opengl.GLES20
import android.opengl.Matrix
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.cos
import kotlin.math.sin

data class OverlayBox(
    val cx: Float,
    val cy: Float,
    val sx: Float,
    val sy: Float,
    val zMin: Float,
    val zMax: Float,
    val yawRad: Float,
    val kind: String // "wall" | "passable" | "solid" | "anchor"
)

/**
 * Barebones GLES 2.0 3D wireframe renderer for ONLY high-confidence Blender MCP geometry
 * (never draws noisy iceblocks). Converts Blender Z-up (x, y, z) -> ARCore Y-up (x, z + floorY, -y).
 */
class TwinOverlayRenderer {
    private var program = 0
    private var posAttrib = 0
    private var mvpUniform = 0
    private var colorUniform = 0
    private val mvp = FloatArray(16)

    @Volatile
    private var boxes: List<OverlayBox> = emptyList()

    fun updateBoxes(newBoxes: List<OverlayBox>) {
        boxes = newBoxes
    }

    fun boxCount(): Int = boxes.size

    fun createOnGlThread() {
        val vs = compile(
            GLES20.GL_VERTEX_SHADER,
            """
            uniform mat4 u_Mvp;
            attribute vec3 a_Pos;
            void main() {
                gl_Position = u_Mvp * vec4(a_Pos, 1.0);
            }
            """.trimIndent()
        )
        val fs = compile(
            GLES20.GL_FRAGMENT_SHADER,
            """
            precision mediump float;
            uniform vec4 u_Color;
            void main() {
                gl_FragColor = u_Color;
            }
            """.trimIndent()
        )
        program = GLES20.glCreateProgram()
        GLES20.glAttachShader(program, vs)
        GLES20.glAttachShader(program, fs)
        GLES20.glLinkProgram(program)
        posAttrib = GLES20.glGetAttribLocation(program, "a_Pos")
        mvpUniform = GLES20.glGetUniformLocation(program, "u_Mvp")
        colorUniform = GLES20.glGetUniformLocation(program, "u_Color")
    }

    fun draw(viewMatrix: FloatArray, projMatrix: FloatArray, floorYArCore: Float) {
        val list = boxes
        if (list.isEmpty() || program == 0) return

        Matrix.multiplyMM(mvp, 0, projMatrix, 0, viewMatrix, 0)
        GLES20.glUseProgram(program)
        GLES20.glUniformMatrix4fv(mvpUniform, 1, false, mvp, 0)
        GLES20.glLineWidth(3.0f)
        GLES20.glEnable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA)

        for (b in list) {
            val rgba = when (b.kind) {
                "wall" -> floatArrayOf(0.36f, 0.88f, 1.0f, 0.85f)
                "passable" -> floatArrayOf(0.18f, 1.0f, 0.55f, 0.92f)
                "anchor" -> floatArrayOf(0.98f, 0.82f, 0.20f, 0.98f)
                else -> floatArrayOf(0.95f, 0.52f, 0.22f, 0.85f)
            }
            GLES20.glUniform4fv(colorUniform, 1, rgba, 0)
            val verts = buildBoxEdgeVerts(b, floorYArCore)
            val fb: FloatBuffer = ByteBuffer.allocateDirect(verts.size * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
                    put(verts)
                    position(0)
                }
            GLES20.glEnableVertexAttribArray(posAttrib)
            GLES20.glVertexAttribPointer(posAttrib, 3, GLES20.GL_FLOAT, false, 0, fb)
            GLES20.glDrawArrays(GLES20.GL_LINES, 0, verts.size / 3)
            GLES20.glDisableVertexAttribArray(posAttrib)
        }
        GLES20.glDisable(GLES20.GL_BLEND)
    }

    private fun buildBoxEdgeVerts(b: OverlayBox, floorY: Float): FloatArray {
        val hx = b.sx * 0.5f
        val hy = b.sy * 0.5f
        val c = cos(b.yawRad)
        val s = sin(b.yawRad)
        val corners = Array(8) { FloatArray(3) }
        val lx = floatArrayOf(-hx, hx, hx, -hx, -hx, hx, hx, -hx)
        val ly = floatArrayOf(-hy, -hy, hy, hy, -hy, -hy, hy, hy)
        val lz = floatArrayOf(b.zMin, b.zMin, b.zMin, b.zMin, b.zMax, b.zMax, b.zMax, b.zMax)
        for (i in 0 until 8) {
            val bx = b.cx + c * lx[i] - s * ly[i]
            val by = b.cy + s * lx[i] + c * ly[i]
            val bz = lz[i]
            // Blender Z-up -> ARCore Y-up: (bx, bz + floorY, -by)
            corners[i][0] = bx
            corners[i][1] = bz + floorY
            corners[i][2] = -by
        }
        val edges = intArrayOf(
            0, 1, 1, 2, 2, 3, 3, 0,
            4, 5, 5, 6, 6, 7, 7, 4,
            0, 4, 1, 5, 2, 6, 3, 7
        )
        val out = FloatArray(edges.size * 3)
        for (i in edges.indices) {
            val pt = corners[edges[i]]
            out[i * 3] = pt[0]
            out[i * 3 + 1] = pt[1]
            out[i * 3 + 2] = pt[2]
        }
        return out
    }

    private fun compile(type: Int, src: String): Int {
        val sh = GLES20.glCreateShader(type)
        GLES20.glShaderSource(sh, src)
        GLES20.glCompileShader(sh)
        return sh
    }
}
