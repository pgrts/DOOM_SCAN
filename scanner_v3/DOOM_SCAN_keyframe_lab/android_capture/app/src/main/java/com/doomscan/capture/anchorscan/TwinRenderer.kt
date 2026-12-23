package com.doomscan.capture.anchorscan

import android.opengl.GLES20
import android.opengl.Matrix
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/** Draws the scanned 2.5D twin over the camera picture. Call everything except [submit] on the GL thread. */
class TwinRenderer {
    private var program = 0
    private var aPos = 0
    private var aColor = 0
    private var uMvp = 0
    private var buffer = 0
    private var vertices = 0
    @Volatile private var pending: FloatArray? = null
    private val mvp = FloatArray(16)

    fun createOnGlThread() {
        val vs = shader(GLES20.GL_VERTEX_SHADER,
            "uniform mat4 u_Mvp; attribute vec3 a_Pos; attribute vec4 a_Color; varying vec4 v_Color;" +
                "void main(){ v_Color = a_Color; gl_Position = u_Mvp * vec4(a_Pos, 1.0); }")
        val fs = shader(GLES20.GL_FRAGMENT_SHADER,
            "precision mediump float; varying vec4 v_Color; void main(){ gl_FragColor = vec4(v_Color.rgb * v_Color.a, v_Color.a); }")
        program = GLES20.glCreateProgram()
        GLES20.glAttachShader(program, vs)
        GLES20.glAttachShader(program, fs)
        GLES20.glLinkProgram(program)
        aPos = GLES20.glGetAttribLocation(program, "a_Pos")
        aColor = GLES20.glGetAttribLocation(program, "a_Color")
        uMvp = GLES20.glGetUniformLocation(program, "u_Mvp")
        val ids = IntArray(1)
        GLES20.glGenBuffers(1, ids, 0)
        buffer = ids[0]
        vertices = 0
    }

    /** Hand over a new mesh from any thread. It is uploaded on the next frame. */
    fun submit(mesh: FloatArray) { pending = mesh }

    fun draw(view: FloatArray, projection: FloatArray) {
        val fresh = pending
        if (fresh != null) {
            pending = null
            val data: FloatBuffer = ByteBuffer.allocateDirect(fresh.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
            data.put(fresh)
            data.position(0)
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffer)
            GLES20.glBufferData(GLES20.GL_ARRAY_BUFFER, fresh.size * 4, data, GLES20.GL_DYNAMIC_DRAW)
            GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
            vertices = fresh.size / TwinMesh.FLOATS
        }
        if (vertices == 0) return
        Matrix.multiplyMM(mvp, 0, projection, 0, view, 0)
        GLES20.glUseProgram(program)
        GLES20.glUniformMatrix4fv(uMvp, 1, false, mvp, 0)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, buffer)
        val stride = TwinMesh.FLOATS * 4
        GLES20.glVertexAttribPointer(aPos, 3, GLES20.GL_FLOAT, false, stride, 0)
        GLES20.glVertexAttribPointer(aColor, 4, GLES20.GL_FLOAT, false, stride, 12)
        GLES20.glEnableVertexAttribArray(aPos)
        GLES20.glEnableVertexAttribArray(aColor)
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
        GLES20.glDepthMask(true)
        // First pass fills only depth, so see-through colour shows the nearest surface and not every wall behind it.
        GLES20.glColorMask(false, false, false, false)
        GLES20.glDepthFunc(GLES20.GL_LESS)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, vertices)
        GLES20.glColorMask(true, true, true, true)
        GLES20.glDepthFunc(GLES20.GL_LEQUAL)
        GLES20.glEnable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_ONE, GLES20.GL_ONE_MINUS_SRC_ALPHA)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, vertices)
        GLES20.glDisable(GLES20.GL_BLEND)
        GLES20.glDepthFunc(GLES20.GL_LESS)
        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        GLES20.glDisableVertexAttribArray(aPos)
        GLES20.glDisableVertexAttribArray(aColor)
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
    }

    private fun shader(type: Int, code: String): Int {
        val s = GLES20.glCreateShader(type)
        GLES20.glShaderSource(s, code)
        GLES20.glCompileShader(s)
        return s
    }
}
