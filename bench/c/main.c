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
    void p##blur(float *restrict, const float *restrict, uint32_t, uint32_t);                             \
    void p##matmul(float *restrict, const float *restrict, const float *restrict, uint32_t);              \
    void p##nbody(float *restrict, const float *restrict, const float *restrict, const float *restrict,   \
                  const float *restrict, uint32_t);                                                      \
    void p##collatz(uint32_t *restrict, uint32_t);                                                       \
    void p##grayscale(float *restrict, const uint32_t *restrict, uint32_t);                              \
    void p##particles(Particle *restrict, const Particle *restrict, float, uint32_t);                    \
    void p##horner(float *restrict, const float *restrict, uint32_t);
DECLARE(scalar_)
DECLARE(autovec_)
DECLARE(avx2_)
void scalar_raytrace(float *restrict, const Sphere *, uint32_t, const Scene *, const View *);
void autovec_raytrace(float *restrict, const Sphere *, uint32_t, const Scene *, const View *);
#ifdef HAVE_ISPC   // bench/ispc/kernels.ispc: a fourth implementation, ispc (8 lanes, one thread)
DECLARE(ispc_)
void ispc_raytrace(float *restrict, const Sphere *, uint32_t, const Scene *, const View *);
#define NIMPL 4
#define ISPC_OR(f, other) ispc_##f
#else
#define NIMPL 3
#define ISPC_OR(f, other) other##f
#endif
#define PICK(f) (w == 0 ? scalar_##f : w == 1 ? autovec_##f : w == 2 ? avx2_##f : ISPC_OR(f, avx2_))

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

// As bench/lane/main.lane's: each float added in memory order.
static double sum_particles(const Particle *x, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; i++) {
        s += x[i].pos.x; s += x[i].pos.y; s += x[i].pos.z;
        s += x[i].vel.x; s += x[i].vel.y; s += x[i].vel.z;
    }
    return s;
}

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
    size_t mm = (size_t)BENCH_MN * BENCH_MN;
    float *ma = alloc(sizeof(float) * mm), *mb = alloc(sizeof(float) * mm), *mc = alloc(sizeof(float) * mm);
    for (uint32_t i = 0; i < mm; i++) { ma[i] = bench_unit(i, 17); mb[i] = bench_unit(i, 18); }
    float *bx = alloc(sizeof(float) * BENCH_NB), *by = alloc(sizeof(float) * BENCH_NB), *bz = alloc(sizeof(float) * BENCH_NB);
    float *bm = alloc(sizeof(float) * BENCH_NB), *bacc = alloc(sizeof(float) * BENCH_NB);
    for (uint32_t i = 0; i < BENCH_NB; i++) { bx[i] = bench_unit(i, 13); by[i] = bench_unit(i, 14); bz[i] = bench_unit(i, 15); bm[i] = bench_unit(i, 16); }
    uint32_t *steps = alloc(sizeof(uint32_t) * BENCH_NC), *rgba = alloc(sizeof(uint32_t) * BENCH_N);
    for (uint32_t i = 0; i < BENCH_N; i++) rgba[i] = bench_index(i, 19, 0xFFFFFFFFu);
    Particle *parts = alloc(sizeof(Particle) * BENCH_NP), *pout = alloc(sizeof(Particle) * BENCH_NP);
    for (uint32_t i = 0; i < BENCH_NP; i++) parts[i] = bench_particle(i);

    struct { const char *name; int which; } impls[] = { { "c-scalar", 0 }, { "c-autovec", 1 }, { "c-avx2", 2 }, { "ispc", 3 } };
    for (int k = 0; k < NIMPL; k++) {
        const char *nm = impls[k].name;
        int w = impls[k].which;
        memset(out, 0, sizeof(float) * BENCH_N);   // each implementation's own output is checked
        TIME(nm, "saxpy", PICK(saxpy)(out, xs, ys, BENCH_SAXPY_A, BENCH_N),
             sum_f32(out, BENCH_N));
    }
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(partials, 0, sizeof(float) * BENCH_PARTIALS);
        TIME(impls[k].name, "sum", PICK(sum)(partials, xs, BENCH_N, BENCH_PARTIALS),
             sum_f32(partials, BENCH_PARTIALS));
    }
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(counts, 0, sizeof(uint32_t) * BENCH_MW * BENCH_MW);
        TIME(impls[k].name, "mandelbrot", PICK(mandelbrot)(counts, BENCH_MW, BENCH_MW),
             sum_u32(counts, (size_t)BENCH_MW * BENCH_MW));
    }
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(out, 0, sizeof(float) * BENCH_N);
        TIME(impls[k].name, "gather", PICK(gather)(out, idx, table, BENCH_N),
             sum_f32(out, BENCH_N));
    }
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(blurred, 0, sizeof(float) * pixels);
        TIME(impls[k].name, "blur", PICK(blur)(blurred, image, BENCH_BW, BENCH_BW),
             sum_f32(blurred, pixels));
    }
    memset(colors, 0, sizeof(float) * 4 * BENCH_RW * BENCH_RH);
    TIME("c-scalar", "raytrace", scalar_raytrace(colors, spheres, 4, &scene, &view), sum_rgb(colors, (size_t)BENCH_RW * BENCH_RH));
    memset(colors, 0, sizeof(float) * 4 * BENCH_RW * BENCH_RH);
    TIME("c-autovec", "raytrace", autovec_raytrace(colors, spheres, 4, &scene, &view), sum_rgb(colors, (size_t)BENCH_RW * BENCH_RH));
#ifdef HAVE_ISPC
    memset(colors, 0, sizeof(float) * 4 * BENCH_RW * BENCH_RH);
    TIME("ispc", "raytrace", ispc_raytrace(colors, spheres, 4, &scene, &view), sum_rgb(colors, (size_t)BENCH_RW * BENCH_RH));
#endif
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(mc, 0, sizeof(float) * mm);
        TIME(impls[k].name, "matmul", PICK(matmul)(mc, ma, mb, BENCH_MN), sum_f32(mc, mm));
    }
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(bacc, 0, sizeof(float) * BENCH_NB);
        TIME(impls[k].name, "nbody", PICK(nbody)(bacc, bx, by, bz, bm, BENCH_NB),
             sum_f32(bacc, BENCH_NB));
    }
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(steps, 0, sizeof(uint32_t) * BENCH_NC);
        TIME(impls[k].name, "collatz", PICK(collatz)(steps, BENCH_NC), sum_u32(steps, BENCH_NC));
    }
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(out, 0, sizeof(float) * BENCH_N);
        TIME(impls[k].name, "grayscale", PICK(grayscale)(out, rgba, BENCH_N),
             sum_f32(out, BENCH_N));
    }
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(pout, 0, sizeof(Particle) * BENCH_NP);
        TIME(impls[k].name, "particles", PICK(particles)(pout, parts, BENCH_DT, BENCH_NP),
             sum_particles(pout, BENCH_NP));
    }
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(out, 0, sizeof(float) * BENCH_N);
        TIME(impls[k].name, "horner", PICK(horner)(out, xs, BENCH_N), sum_f32(out, BENCH_N));
    }
    return 0;
}
