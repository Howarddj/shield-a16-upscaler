"""Runs AMD's FSR1 (EASU, then optionally RCAS) on a luma plane, using the
official headers from github.com/GPUOpen-Effects/FidelityFX-FSR."""
import re
from pathlib import Path
import moderngl
import numpy as np

HEAD = """#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform sampler2D src;
layout(r32f, binding = 0) writeonly uniform image2D dst;
#define A_GPU 1
#define A_GLSL 1
"""
EASU = """
#define FSR_EASU_F 1
AF4 FsrEasuRF(AF2 p) { return textureGather(src, p, 0); }
AF4 FsrEasuGF(AF2 p) { return textureGather(src, p, 0); }
AF4 FsrEasuBF(AF2 p) { return textureGather(src, p, 0); }
%s
void main() {
    AU4 a, b, c, d;
    AF2 i = AF2(textureSize(src, 0)), o = AF2(imageSize(dst));
    FsrEasuCon(a, b, c, d, i.x, i.y, i.x, i.y, o.x, o.y);
    AF3 rgb;
    FsrEasuF(rgb, gl_GlobalInvocationID.xy, a, b, c, d);
    imageStore(dst, ivec2(gl_GlobalInvocationID.xy), vec4(rgb.g));
}
"""
RCAS = """
#define FSR_RCAS_F 1
AF4 FsrRcasLoadF(ASU2 p) { return texelFetch(src, clamp(p, ASU2(0), textureSize(src, 0) - 1), 0).rrrr; }
void FsrRcasInputF(inout AF1 r, inout AF1 g, inout AF1 b) {}
%s
void main() {
    AU4 con;
    FsrRcasCon(con, 0.2);
    AF1 r, g, b;
    FsrRcasF(r, g, b, gl_GlobalInvocationID.xy, con);
    imageStore(dst, ivec2(gl_GlobalInvocationID.xy), vec4(g));
}
"""


class FSR1:
    def __init__(self, repo):
        headers = Path(repo) / "ffx-fsr"
        # moderngl would act on the #include examples in the header comments
        a, fsr = (re.sub(r'#include[^\n]*', "", (headers / n).read_text()) for n in ("ffx_a.h", "ffx_fsr1.h"))
        self.ctx = moderngl.create_context(standalone=True, backend="egl", require=450)
        self.easu = self.ctx.compute_shader(HEAD + a + EASU % fsr)
        self.rcas = self.ctx.compute_shader(HEAD + a + RCAS % fsr)

    def _run(self, shader, src, size):
        dst = self.ctx.texture(size, 1, dtype="f4")
        src.repeat_x = src.repeat_y = False
        src.use(0)
        dst.bind_to_image(0, read=False, write=True)
        shader.run((size[0] + 7) // 8, (size[1] + 7) // 8)
        self.ctx.memory_barrier()
        return dst

    def __call__(self, lr):
        h, w = lr.shape
        src = self.ctx.texture((w, h), 1, np.ascontiguousarray(lr, "f4").tobytes(), dtype="f4")
        up = self._run(self.easu, src, (w * 2, h * 2))
        sharp = self._run(self.rcas, up, (w * 2, h * 2))
        out = [np.frombuffer(t.read(), "f4").reshape(h * 2, w * 2).copy() for t in (up, sharp)]
        for t in (src, up, sharp):
            t.release()
        return out
