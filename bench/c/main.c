// The C side of the benchmark matrix on the CPU, one thread. For each kernel
// it times c-scalar (plain.c without auto-vectorization), c-autovec (plain.c
// with it) and c-avx2 (avx2.c), and prints, like bench/lane/main.lane:
//   R <implementation> <kernel> <checksum> <ms> <ms> ...
#include "../common.h"
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

#define DECLARE(p)                                                                                          \
    void p##saxpy(float *restrict, const float *restrict, const float *restrict, float, uint32_t);       \
    void p##sum(float *restrict, const float *restrict, uint32_t, uint32_t);                              \
    void p##mandelbrot(uint32_t *restrict, uint32_t, uint32_t);                                          \
    void p##gather(float *restrict, const uint32_t *restrict, const float *restrict, uint32_t);          \
    void p##blur(float *restrict, const float *restrict, uint32_t, uint32_t);
DECLARE(scalar_)
DECLARE(autovec_)
DECLARE(avx2_)
void scalar_raytrace(float *restrict, const Sphere *, uint32_t, const Scene *, const View *);
void autovec_raytrace(float *restrict, const Sphere *, uint32_t, const Scene *, const View *);

static double freq;
static double now_ms(void) { LARGE_INTEGER t; QueryPerformanceCounter(&t); return (double)t.QuadPart * 1000.0 / freq; }

typedef struct { double ms[BENCH_REPS]; int n; } Samples;

static void add(Samples *s, int rep, double t0) {
    double t1 = now_ms();
    if (rep >= BENCH_WARMUP && s->n < BENCH_REPS) s->ms[s->n++] = t1 - t0;
}

static void report(const char *impl, const char *kernel, double check, Samples *s) {
    printf("R %s %s %.9g", impl, kernel, check);
    for (int i = 0; i < s->n; i++) printf(" %.4f", s->ms[i]);
    printf("\n");
    fflush(stdout);
}

static double sum_f32(const float *x, size_t n) { double s = 0; for (size_t i = 0; i < n; i++) s += x[i]; return s; }
static double sum_u32(const uint32_t *x, size_t n) { double s = 0; for (size_t i = 0; i < n; i++) s += x[i]; return s; }
static double sum_rgb(const float *x, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; i++) s += (double)x[4 * i] + (double)x[4 * i + 1] + (double)x[4 * i + 2];
    return s;
}

static void *alloc(size_t bytes) { return _aligned_malloc(bytes, 64); }

#define TIME(impl, kernel, call, check)                                                     \
    do {                                                                                    \
        Samples s = { 0 };                                                                  \
        for (int r = 0; r < BENCH_WARMUP + BENCH_REPS; r++) { double t0 = now_ms(); call; add(&s, r, t0); } \
        report(impl, kernel, check, &s);                                                    \
    } while (0)

int main(void) {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    freq = (double)f.QuadPart;

    float *xs = alloc(sizeof(float) * BENCH_N), *ys = alloc(sizeof(float) * BENCH_N), *out = alloc(sizeof(float) * BENCH_N);
    float *table = alloc(sizeof(float) * BENCH_TABLE), *partials = alloc(sizeof(float) * BENCH_PARTIALS);
    uint32_t *idx = alloc(sizeof(uint32_t) * BENCH_N), *counts = alloc(sizeof(uint32_t) * BENCH_MW * BENCH_MW);
    size_t pixels = (size_t)BENCH_BW * BENCH_BW;
    float *image = alloc(sizeof(float) * pixels), *blurred = alloc(sizeof(float) * pixels);
    float *colors = alloc(sizeof(float) * 4 * BENCH_RW * BENCH_RH);
    for (uint32_t i = 0; i < BENCH_N; i++) { xs[i] = bench_unit(i, 1); ys[i] = bench_unit(i, 2); idx[i] = bench_index(i, 5, BENCH_TABLE - 1); }
    for (uint32_t i = 0; i < BENCH_TABLE; i++) table[i] = bench_unit(i, 4);
    for (uint32_t i = 0; i < pixels; i++) image[i] = bench_unit(i, 6);
    Scene scene;
    Sphere spheres[4];
    View view;
    bench_scene(&scene, spheres, &view);

    struct { const char *name; int which; } impls[] = { { "c-scalar", 0 }, { "c-autovec", 1 }, { "c-avx2", 2 } };
    for (int k = 0; k < 3; k++) {
        const char *nm = impls[k].name;
        int w = impls[k].which;
        memset(out, 0, sizeof(float) * BENCH_N);   // each implementation's own output is checked
        TIME(nm, "saxpy", (w == 0 ? scalar_saxpy : w == 1 ? autovec_saxpy : avx2_saxpy)(out, xs, ys, BENCH_SAXPY_A, BENCH_N),
             sum_f32(out, BENCH_N));
    }
    for (int k = 0; k < 3; k++) {
        int w = impls[k].which;
        memset(partials, 0, sizeof(float) * BENCH_PARTIALS);
        TIME(impls[k].name, "sum", (w == 0 ? scalar_sum : w == 1 ? autovec_sum : avx2_sum)(partials, xs, BENCH_N, BENCH_PARTIALS),
             sum_f32(partials, BENCH_PARTIALS));
    }
    for (int k = 0; k < 3; k++) {
        int w = impls[k].which;
        memset(counts, 0, sizeof(uint32_t) * BENCH_MW * BENCH_MW);
        TIME(impls[k].name, "mandelbrot", (w == 0 ? scalar_mandelbrot : w == 1 ? autovec_mandelbrot : avx2_mandelbrot)(counts, BENCH_MW, BENCH_MW),
             sum_u32(counts, (size_t)BENCH_MW * BENCH_MW));
    }
    for (int k = 0; k < 3; k++) {
        int w = impls[k].which;
        memset(out, 0, sizeof(float) * BENCH_N);
        TIME(impls[k].name, "gather", (w == 0 ? scalar_gather : w == 1 ? autovec_gather : avx2_gather)(out, idx, table, BENCH_N),
             sum_f32(out, BENCH_N));
    }
    for (int k = 0; k < 3; k++) {
        int w = impls[k].which;
        memset(blurred, 0, sizeof(float) * pixels);
        TIME(impls[k].name, "blur", (w == 0 ? scalar_blur : w == 1 ? autovec_blur : avx2_blur)(blurred, image, BENCH_BW, BENCH_BW),
             sum_f32(blurred, pixels));
    }
    memset(colors, 0, sizeof(float) * 4 * BENCH_RW * BENCH_RH);
    TIME("c-scalar", "raytrace", scalar_raytrace(colors, spheres, 4, &scene, &view), sum_rgb(colors, (size_t)BENCH_RW * BENCH_RH));
    memset(colors, 0, sizeof(float) * 4 * BENCH_RW * BENCH_RH);
    TIME("c-autovec", "raytrace", autovec_raytrace(colors, spheres, 4, &scene, &view), sum_rgb(colors, (size_t)BENCH_RW * BENCH_RH));
    return 0;
}
