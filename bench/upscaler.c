/* Runs the upscaler compute passes headless through EGL, on Android or Linux.
 *   upscaler SHADER_DIR WIDTH HEIGHT [FRAMES]           time the network
 *   upscaler SHADER_DIR WIDTH HEIGHT --image IN OUT     upscale raw float32 luma
 * Options: --to WxH      resize the 2x result to any output size
 *          --split F     demo mode, plain bicubic left of fraction F of the width */
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void die(const char *msg) { fprintf(stderr, "error: %s\n", msg); exit(1); }

static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die(path);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    rewind(f);
    char *s = calloc(n + 1, 1);
    if (!s || fread(s, 1, n, f) != (size_t)n) die(path);
    fclose(f);
    return s;
}

static void init_egl(void) {
    EGLDisplay d = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (d == EGL_NO_DISPLAY || !eglInitialize(d, 0, 0)) die("eglInitialize");
    const EGLint cfg_attr[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR,
                               EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_NONE};
    const EGLint ctx_attr[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE};
    const EGLint pb_attr[] = {EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE};
    EGLConfig cfg;
    EGLint n = 0;
    if (!eglChooseConfig(d, cfg_attr, &cfg, 1, &n) || n < 1) die("no EGL config");
    EGLSurface s = eglCreatePbufferSurface(d, cfg, pb_attr);
    EGLContext c = eglCreateContext(d, cfg, EGL_NO_CONTEXT, ctx_attr);
    if (c == EGL_NO_CONTEXT || !eglMakeCurrent(d, s, s, c)) die("no GLES 3.1 context");
}

static GLuint build(const char *path) {
    char *src = slurp(path), log[4096];
    GLuint sh = glCreateShader(GL_COMPUTE_SHADER), prog = glCreateProgram();
    GLint ok;
    glShaderSource(sh, 1, (const char *const *)&src, 0);
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) { glGetShaderInfoLog(sh, sizeof log, 0, log); die(log); }
    glAttachShader(prog, sh);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) { glGetProgramInfoLog(prog, sizeof log, 0, log); die(log); }
    glDeleteShader(sh);
    free(src);
    return prog;
}

static GLuint texture(GLenum fmt, int w, int h) {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexStorage2D(GL_TEXTURE_2D, 1, fmt, w, h);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return t;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

#define MAX_PASSES 16
#define MAX_GROUPS 2

int main(int argc, char **argv) {
    int tw = 0, th = 0, n = 0;
    float split = 0;
    for (int i = 0; i < argc; i++) {  /* take the options out of argv */
        if (!strcmp(argv[i], "--to") && i + 1 < argc) {
            if (sscanf(argv[++i], "%dx%d", &tw, &th) != 2 || tw < 1 || th < 1 || tw > 8192 || th > 8192)
                die("bad --to size");
        } else if (!strcmp(argv[i], "--split") && i + 1 < argc) {
            split = atof(argv[++i]);
        } else {
            argv[n++] = argv[i];
        }
    }
    argc = n;
    if (argc < 4) die("usage: upscaler SHADER_DIR WIDTH HEIGHT [FRAMES | --image IN OUT]");
    const char *dir = argv[1];
    int w = atoi(argv[2]), h = atoi(argv[3]), passes, groups;
    int image = argc == 7 && !strcmp(argv[4], "--image");
    int frames = !image && argc > 4 ? atoi(argv[4]) : 100;
    if (w < 1 || h < 1 || w > 4096 || h > 4096 || frames < 1) die("bad size or frame count");

    char path[1024];
    snprintf(path, sizeof path, "%s/net.txt", dir);
    char *meta = slurp(path);
    if (sscanf(meta, "%d %d", &passes, &groups) != 2 || passes < 2 || passes > MAX_PASSES ||
        groups < 1 || groups > MAX_GROUPS) die("bad net.txt");
    free(meta);

    init_egl();
    fprintf(stderr, "GPU: %s | %s\n", glGetString(GL_RENDERER), glGetString(GL_VERSION));

    GLuint prog[MAX_PASSES], feat[MAX_PASSES][MAX_GROUPS];
    for (int i = 0; i < passes; i++) {
        snprintf(path, sizeof path, "%s/pass%d.comp", dir, i);
        prog[i] = build(path);
        if (i < passes - 1)
            for (int g = 0; g < groups; g++) feat[i][g] = texture(GL_RGBA16F, w, h);
    }
    GLuint in = texture(GL_R32F, w, h), out = texture(GL_R32F, w * 2, h * 2), fbo;

    GLuint resize = 0, final = out;
    int ow = w * 2, oh = h * 2;
    if (tw && (tw != ow || th != oh)) {
        snprintf(path, sizeof path, "%s/../resize.comp", dir);
        resize = build(path);
        final = texture(GL_R32F, tw, th);
        ow = tw;
        oh = th;
    }
    glUseProgram(prog[passes - 1]);
    glUniform1f(0, split);

    float *src = malloc((size_t)w * h * sizeof *src);
    if (!src) die("out of memory");
    if (image) {
        FILE *f = fopen(argv[5], "rb");
        if (!f || fread(src, sizeof *src, (size_t)w * h, f) != (size_t)w * h) die("short input");
        fclose(f);
        frames = 1;
    } else {
        for (int i = 0; i < w * h; i++) src[i] = (i * 31 % 255) / 255.0f;
    }
    glBindTexture(GL_TEXTURE_2D, in);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RED, GL_FLOAT, src);

    double start = 0;
    int warmup = image ? 0 : 5;
    for (int frame = 0; frame < warmup + frames; frame++) {
        if (frame == warmup) { glFinish(); start = now(); }
        for (int i = 0; i < passes; i++) {
            int last = i == passes - 1;
            int inputs = i == 0 ? 1 : groups;
            glUseProgram(prog[i]);
            for (int g = 0; g < inputs; g++) {
                glActiveTexture(GL_TEXTURE0 + g);
                glBindTexture(GL_TEXTURE_2D, i == 0 ? in : feat[i - 1][g]);
            }
            if (last) {
                glActiveTexture(GL_TEXTURE0 + inputs);
                glBindTexture(GL_TEXTURE_2D, in);
                glBindImageTexture(0, out, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
            } else {
                for (int g = 0; g < groups; g++)
                    glBindImageTexture(g, feat[i][g], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
            }
            glDispatchCompute((w + 7) / 8, (h + 7) / 8, 1);
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT);
        }
        if (resize) {
            glUseProgram(resize);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, out);
            glBindImageTexture(0, final, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
            glDispatchCompute((ow + 7) / 8, (oh + 7) / 8, 1);
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT);
        }
        glFinish();
    }
    double ms = (now() - start) / frames;
    if (glGetError() != GL_NO_ERROR) die("GL error while running");

    if (image) {
        /* ES cannot read R32F textures directly; read as RGBA floats */
        float *rgba = malloc((size_t)ow * oh * 4 * sizeof *rgba);
        if (!rgba) die("out of memory");
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, final, 0);
        glReadPixels(0, 0, ow, oh, GL_RGBA, GL_FLOAT, rgba);
        if (glGetError() != GL_NO_ERROR) die("readback failed");
        FILE *f = fopen(argv[6], "wb");
        if (!f) die("cannot write output");
        for (int i = 0; i < ow * oh; i++) fwrite(&rgba[i * 4], sizeof(float), 1, f);
        fclose(f);
    } else {
        printf("%dx%d -> %dx%d: %.2f ms per frame (%.1f fps)\n", w, h, ow, oh, ms, 1000 / ms);
    }
    return 0;
}
