"""Small headless OpenGL 3.3 fragment-shader renderer using EGL and ctypes.

The fragment shader receives gl_FragCoord and optional ``in vec2 vUv`` (0..1).
Images have their origin at the top left. The GL renderer string is exposed in
``renderer.info`` so software rendering is not confused with GPU performance.
"""
from __future__ import annotations

import ctypes as C
import ctypes.util
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

# The only dynamic boundary is ctypes itself: OpenGL entry points are obtained
# from the driver's address table. Every entry point is bound to an explicit
# attribute below; shader controls and image buffers remain statically visible.
CType: TypeAlias = type[C._SimpleCData] | type[C._Pointer]
UniformValue: TypeAlias = (
    int | float | Sequence[float] | Sequence[Sequence[float]]
    | NDArray[np.float32] | NDArray[np.float64]
)
ImageArray: TypeAlias = NDArray[np.uint8] | NDArray[np.float32]


class Renderer:
    """Offscreen shader renderer; one current EGL context per calling thread."""

    def __init__(self, width: int, height: int, fragment_source: str) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("Image dimensions must be positive")
        self.width, self.height = int(width), int(height)
        self.display: int | None = None
        self.surface: int | None = None
        self.context: int | None = None
        self.program = self.vao = 0
        self.targets: dict[bool, tuple[int, int]] = {}
        self.locations: dict[str, int] = {}
        self.closed = False
        os.environ.setdefault("EGL_PLATFORM", "surfaceless")
        self.egl = C.CDLL(ctypes.util.find_library("EGL") or "libEGL.so.1")
        self.gl = C.CDLL(ctypes.util.find_library("GL") or "libGL.so.1")
        self.eglGetDisplay = self._egl_function("eglGetDisplay", C.c_void_p, C.c_void_p)
        self.eglInitialize = self._egl_function("eglInitialize", C.c_uint, C.c_void_p, C.POINTER(C.c_int), C.POINTER(C.c_int))
        self.eglBindAPI = self._egl_function("eglBindAPI", C.c_uint, C.c_uint)
        self.eglChooseConfig = self._egl_function("eglChooseConfig", C.c_uint, C.c_void_p, C.POINTER(C.c_int), C.POINTER(C.c_void_p), C.c_int, C.POINTER(C.c_int))
        self.eglCreatePbufferSurface = self._egl_function("eglCreatePbufferSurface", C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_int))
        self.eglCreateContext = self._egl_function("eglCreateContext", C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_int))
        self.eglMakeCurrent = self._egl_function("eglMakeCurrent", C.c_uint, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p)
        self.eglDestroyContext = self._egl_function("eglDestroyContext", C.c_uint, C.c_void_p, C.c_void_p)
        self.eglDestroySurface = self._egl_function("eglDestroySurface", C.c_uint, C.c_void_p, C.c_void_p)
        self.eglTerminate = self._egl_function("eglTerminate", C.c_uint, C.c_void_p)
        self.eglGetError = self._egl_function("eglGetError", C.c_uint)
        self.eglGetProcAddress = self._egl_function("eglGetProcAddress", C.c_void_p, C.c_char_p)
        try:
            self.display = self.eglGetDisplay(None)
            major, minor = C.c_int(), C.c_int()
            self._check_egl(self.eglInitialize(self.display, C.byref(major), C.byref(minor)), "eglInitialize")
            self._check_egl(self.eglBindAPI(0x30A2), "eglBindAPI(OpenGL)")
            attributes = (C.c_int * 15)(0x3033, 0x0001, 0x3040, 0x0008, 0x3024, 8, 0x3023, 8, 0x3022, 8, 0x3021, 8, 0x3025, 0, 0x3038)
            config, count = C.c_void_p(), C.c_int()
            self._check_egl(self.eglChooseConfig(self.display, attributes, C.byref(config), 1, C.byref(count)), "eglChooseConfig")
            if count.value == 0:
                raise RuntimeError("No EGL OpenGL pbuffer configuration")
            surface_attributes = (C.c_int * 5)(0x3057, self.width, 0x3056, self.height, 0x3038)
            self.surface = self.eglCreatePbufferSurface(self.display, config, surface_attributes)
            self._check_egl(bool(self.surface), "eglCreatePbufferSurface")
            context_attributes = (C.c_int * 7)(0x3098, 3, 0x30FB, 3, 0x30FD, 0x0001, 0x3038)
            self.context = self.eglCreateContext(self.display, config, None, context_attributes)
            self._check_egl(bool(self.context), "eglCreateContext(3.3 core)")
            self._make_current()
            self._load_gl()
            self.info = {
                "egl": f"{major.value}.{minor.value}",
                "vendor": self.glGetString(0x1F00).decode(),
                "renderer": self.glGetString(0x1F01).decode(),
                "version": self.glGetString(0x1F02).decode(),
                "shading_language": self.glGetString(0x8B8C).decode(),
            }
            vertex_source = """#version 330 core
out vec2 vUv;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    vUv = p;
    gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
}
"""
            vert = self._compile(0x8B31, vertex_source)
            try:
                frag = self._compile(0x8B30, fragment_source)
                try:
                    self.program = self.glCreateProgram()
                    self.glAttachShader(self.program, vert)
                    self.glAttachShader(self.program, frag)
                    self.glLinkProgram(self.program)
                    status = C.c_int()
                    self.glGetProgramiv(self.program, 0x8B82, C.byref(status))
                    if not status.value:
                        raise RuntimeError("Program link failed:\n" + self._program_log(self.program))
                finally:
                    self.glDeleteShader(frag)
            finally:
                self.glDeleteShader(vert)
            vao = C.c_uint()
            self.glGenVertexArrays(1, C.byref(vao))
            self.vao = vao.value
            self.glBindVertexArray(self.vao)
            self.glDisable(0x0BD0)  # Dithering.
            self.glPixelStorei(0x0D05, 1)  # PACK_ALIGNMENT.
        except Exception:
            self.close()
            raise

    def _egl_function(self, name: str, result: CType | None, *arguments: CType) -> C._CFuncPtr:
        function = self.egl[name]
        function.restype, function.argtypes = result, list(arguments)
        return function

    def _check_egl(self, success: int | bool, action: str) -> None:
        if not success:
            raise RuntimeError(f"{action} failed: EGL error 0x{self.eglGetError():04x}")

    def _make_current(self) -> None:
        self._check_egl(self.eglMakeCurrent(self.display, self.surface, self.surface, self.context), "eglMakeCurrent")

    def _gl_function(self, name: str, result: CType | None, *arguments: CType) -> C._CFuncPtr:
        address = self.eglGetProcAddress(name.encode())
        if not address:
            raise RuntimeError(f"Missing OpenGL function {name}")
        return C.CFUNCTYPE(result, *arguments)(address)

    def _load_gl(self) -> None:
        u, i, f, p = C.c_uint, C.c_int, C.c_float, C.c_void_p
        ui, ii = C.POINTER(u), C.POINTER(i)
        self.glGetString = self._gl_function("glGetString", C.c_char_p, u)
        self.glGetError = self._gl_function("glGetError", u)
        self.glCreateShader = self._gl_function("glCreateShader", u, u)
        self.glShaderSource = self._gl_function("glShaderSource", None, u, i, C.POINTER(C.c_char_p), ii)
        self.glCompileShader = self._gl_function("glCompileShader", None, u)
        self.glGetShaderiv = self._gl_function("glGetShaderiv", None, u, u, ii)
        self.glGetShaderInfoLog = self._gl_function("glGetShaderInfoLog", None, u, i, ii, p)
        self.glDeleteShader = self._gl_function("glDeleteShader", None, u)
        self.glCreateProgram = self._gl_function("glCreateProgram", u)
        self.glAttachShader = self._gl_function("glAttachShader", None, u, u)
        self.glLinkProgram = self._gl_function("glLinkProgram", None, u)
        self.glGetProgramiv = self._gl_function("glGetProgramiv", None, u, u, ii)
        self.glGetProgramInfoLog = self._gl_function("glGetProgramInfoLog", None, u, i, ii, p)
        self.glDeleteProgram = self._gl_function("glDeleteProgram", None, u)
        self.glUseProgram = self._gl_function("glUseProgram", None, u)
        self.glGetUniformLocation = self._gl_function("glGetUniformLocation", i, u, C.c_char_p)
        self.glUniform1i = self._gl_function("glUniform1i", None, i, i)
        self.glUniform1f = self._gl_function("glUniform1f", None, i, f)
        self.glUniform2f = self._gl_function("glUniform2f", None, i, f, f)
        self.glUniform3f = self._gl_function("glUniform3f", None, i, f, f, f)
        self.glUniform4f = self._gl_function("glUniform4f", None, i, f, f, f, f)
        self.glUniformMatrix3fv = self._gl_function("glUniformMatrix3fv", None, i, i, C.c_ubyte, C.POINTER(f))
        self.glUniformMatrix4fv = self._gl_function("glUniformMatrix4fv", None, i, i, C.c_ubyte, C.POINTER(f))
        self.glGenVertexArrays = self._gl_function("glGenVertexArrays", None, i, ui)
        self.glBindVertexArray = self._gl_function("glBindVertexArray", None, u)
        self.glDeleteVertexArrays = self._gl_function("glDeleteVertexArrays", None, i, ui)
        self.glGenFramebuffers = self._gl_function("glGenFramebuffers", None, i, ui)
        self.glBindFramebuffer = self._gl_function("glBindFramebuffer", None, u, u)
        self.glFramebufferTexture2D = self._gl_function("glFramebufferTexture2D", None, u, u, u, u, i)
        self.glCheckFramebufferStatus = self._gl_function("glCheckFramebufferStatus", u, u)
        self.glDeleteFramebuffers = self._gl_function("glDeleteFramebuffers", None, i, ui)
        self.glGenTextures = self._gl_function("glGenTextures", None, i, ui)
        self.glBindTexture = self._gl_function("glBindTexture", None, u, u)
        self.glTexImage2D = self._gl_function("glTexImage2D", None, u, i, i, i, i, i, u, u, p)
        self.glTexParameteri = self._gl_function("glTexParameteri", None, u, u, i)
        self.glDeleteTextures = self._gl_function("glDeleteTextures", None, i, ui)
        self.glViewport = self._gl_function("glViewport", None, i, i, i, i)
        self.glDrawArrays = self._gl_function("glDrawArrays", None, u, i, i)
        self.glReadPixels = self._gl_function("glReadPixels", None, i, i, i, i, u, u, p)
        self.glFinish = self._gl_function("glFinish", None)
        self.glDisable = self._gl_function("glDisable", None, u)
        self.glPixelStorei = self._gl_function("glPixelStorei", None, u, i)

    def _compile(self, shader_type: int, source: str) -> int:
        shader = self.glCreateShader(shader_type)
        data = source.encode("utf-8")
        text, length = C.c_char_p(data), C.c_int(len(data))
        self.glShaderSource(shader, 1, C.byref(text), C.byref(length))
        self.glCompileShader(shader)
        status = C.c_int()
        self.glGetShaderiv(shader, 0x8B81, C.byref(status))
        if not status.value:
            log_length = C.c_int()
            self.glGetShaderiv(shader, 0x8B84, C.byref(log_length))
            log = C.create_string_buffer(max(log_length.value, 1))
            self.glGetShaderInfoLog(shader, len(log), None, log)
            self.glDeleteShader(shader)
            raise RuntimeError("Shader compilation failed:\n" + log.value.decode(errors="replace"))
        return shader

    def _program_log(self, program: int) -> str:
        length = C.c_int()
        self.glGetProgramiv(program, 0x8B84, C.byref(length))
        log = C.create_string_buffer(max(length.value, 1))
        self.glGetProgramInfoLog(program, len(log), None, log)
        return log.value.decode(errors="replace")

    def _target(self, floating: bool) -> int:
        if floating in self.targets:
            return self.targets[floating][0]
        framebuffer, texture = C.c_uint(), C.c_uint()
        self.glGenFramebuffers(1, C.byref(framebuffer))
        self.glGenTextures(1, C.byref(texture))
        self.glBindTexture(0x0DE1, texture.value)
        self.glTexImage2D(0x0DE1, 0, 0x8814 if floating else 0x8058,
                          self.width, self.height, 0, 0x1908, 0x1406 if floating else 0x1401, None)
        self.glTexParameteri(0x0DE1, 0x2801, 0x2600)
        self.glTexParameteri(0x0DE1, 0x2800, 0x2600)
        self.glBindFramebuffer(0x8D40, framebuffer.value)
        self.glFramebufferTexture2D(0x8D40, 0x8CE0, 0x0DE1, texture.value, 0)
        status = self.glCheckFramebufferStatus(0x8D40)
        if status != 0x8CD5:
            self.glDeleteTextures(1, C.byref(texture))
            self.glDeleteFramebuffers(1, C.byref(framebuffer))
            raise RuntimeError(f"Incomplete framebuffer: 0x{status:x}")
        self.targets[floating] = (framebuffer.value, texture.value)
        return framebuffer.value

    def _uniforms(self, uniforms: Mapping[str, UniformValue]) -> None:
        for name, value in uniforms.items():
            if name not in self.locations:
                self.locations[name] = self.glGetUniformLocation(self.program, name.encode())
            location = self.locations[name]
            if location < 0:
                continue  # GLSL optimizes unused controls away.
            if isinstance(value, (bool, int, np.integer)):
                self.glUniform1i(location, int(value))
            elif isinstance(value, (float, np.floating)):
                self.glUniform1f(location, float(value))
            else:
                array = np.asarray(value, dtype=np.float32)
                if array.shape == (2,):
                    self.glUniform2f(location, *map(float, array))
                elif array.shape == (3,):
                    self.glUniform3f(location, *map(float, array))
                elif array.shape == (4,):
                    self.glUniform4f(location, *map(float, array))
                elif array.shape in ((3, 3), (4, 4)):
                    # Python matrix is row-major; GL receives its transpose flag.
                    array = np.ascontiguousarray(array)
                    pointer = array.ctypes.data_as(C.POINTER(C.c_float))
                    if array.shape == (3, 3):
                        self.glUniformMatrix3fv(location, 1, 1, pointer)
                    else:
                        self.glUniformMatrix4fv(location, 1, 1, pointer)
                else:
                    raise TypeError(f"Unsupported uniform {name}: shape {array.shape}")

    def _render(self, uniforms: Mapping[str, UniformValue], floating: bool) -> ImageArray:
        if self.closed:
            raise RuntimeError("Renderer is closed")
        self._make_current()
        self.glBindFramebuffer(0x8D40, self._target(floating))
        self.glViewport(0, 0, self.width, self.height)
        self.glUseProgram(self.program)
        self.glBindVertexArray(self.vao)
        self._uniforms(uniforms)
        self.glDrawArrays(0x0004, 0, 3)
        channels = 4 if floating else 3
        pixels = np.empty((self.height, self.width, channels), dtype=np.float32 if floating else np.uint8)
        self.glReadPixels(0, 0, self.width, self.height, 0x1908 if floating else 0x1907,
                          0x1406 if floating else 0x1401, pixels.ctypes.data_as(C.c_void_p))
        error = self.glGetError()
        if error:
            raise RuntimeError(f"OpenGL render error 0x{error:04x}")
        return pixels[::-1].copy()

    def render(self, uniforms: Mapping[str, UniformValue] | None = None) -> NDArray[np.uint8]:
        """Render and read an 8-bit RGB image (top-left origin)."""
        return cast(NDArray[np.uint8], self._render(uniforms or {}, floating=False))

    def render_float(self, uniforms: Mapping[str, UniformValue] | None = None) -> NDArray[np.float32]:
        """Render to RGBA32F and return unquantized diagnostics, including negatives."""
        return cast(NDArray[np.float32], self._render(uniforms or {}, floating=True))

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.display and self.context:
            self.eglMakeCurrent(self.display, self.surface, self.surface, self.context)
            if self.program:
                self.glDeleteProgram(self.program)
            if self.vao:
                vao = C.c_uint(self.vao)
                self.glDeleteVertexArrays(1, C.byref(vao))
            for framebuffer, texture in self.targets.values():
                fb, tex = C.c_uint(framebuffer), C.c_uint(texture)
                self.glDeleteFramebuffers(1, C.byref(fb))
                self.glDeleteTextures(1, C.byref(tex))
            self.eglMakeCurrent(self.display, None, None, None)
            self.eglDestroyContext(self.display, self.context)
        if self.display and self.surface:
            self.eglDestroySurface(self.display, self.surface)
        if self.display:
            self.eglTerminate(self.display)

    def __enter__(self) -> Renderer:
        return self

    def __exit__(self, exc_type: type[BaseException] | None,
                 exc_value: BaseException | None, traceback: TracebackType | None) -> None:
        self.close()


def _smoke_test() -> None:
    from PIL import Image
    shader = """#version 330 core
uniform vec2 resolution;
uniform vec3 color;
uniform int mode;
out vec4 fragColor;
void main() {
    vec2 q = (2.0 * gl_FragCoord.xy - resolution) / resolution.y;
    if (mode == 1) {fragColor = vec4(q, -2.0, 4.0); return;}
    vec3 ro = vec3(0.0, 0.0, 3.0), rd = normalize(vec3(q,-2.0));
    float b = dot(ro,rd), c=dot(ro,ro)-1.0, disc=b*b-c;
    vec3 col = vec3(0.025,0.04,0.07);
    if (disc > 0.0) {
      vec3 n=normalize(ro+rd*(-b-sqrt(disc)));
      col=color*(0.15+0.85*max(0.0,dot(n,normalize(vec3(-1.,2.,3.)))));
    }
    fragColor=vec4(pow(col,vec3(1.0/2.2)),1.0);
}
"""
    with Renderer(640, 360, shader) as renderer:
        print(renderer.info)
        uniforms = {"resolution": (640., 360.), "color": (.9, .55, .2), "mode": 0}
        start = time.perf_counter()
        pixels = renderer.render(uniforms)
        first = time.perf_counter() - start
        start = time.perf_counter()
        for _ in range(10):
            renderer.render(uniforms)
        warm = (time.perf_counter() - start) / 10
        output = Path(__file__).with_name("sphere_smoke.png")
        Image.fromarray(pixels).save(output)
        floats = renderer.render_float({**uniforms, "mode": 1})
        assert np.all(np.isfinite(floats))
        assert np.allclose(floats[:, :, 2], -2.0)
        assert np.allclose(floats[:, :, 3], 4.0)
        assert pixels[180, 320, 0] > pixels[0, 0, 0]
        assert floats[0, 0, 1] > floats[-1, 0, 1]
        print({"sphere_image": str(output), "first_seconds": first, "warm_seconds": warm,
               "float_range": [float(floats.min()), float(floats.max())], "checks": "passed"})


if __name__ == "__main__":
    _smoke_test()
