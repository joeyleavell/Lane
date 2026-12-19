// C + ISPC driver for the untested-territory holdout benchmarks.
#include "../common.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#define DECLARE(p)                                                                                                   \
    void p##matmul_npot(float *restrict, const float *restrict, const float *restrict, uint32_t);                    \
    void p##gauss_5x5(float *restrict, const float *restrict, uint32_t, uint32_t);                                   \
    void p##bvh_walk(float *restrict, const Ray *restrict, const BvhNode *restrict, const LeafSphere *restrict, uint32_t); \
    void p##fbm_noise(float *restrict, uint32_t, uint32_t);                                                          \
    void p##skinning(SkinOut *restrict, const SkinVertex *restrict, const BoneMat *restrict, uint32_t);              \
    void p##rk4_f64(double *restrict, double *restrict, const double *restrict, const double *restrict, uint32_t);   \
    void p##histogram(uint32_t *restrict, const uint32_t *restrict, uint32_t);

DECLARE(scalar_)
DECLARE(autovec_)
#ifdef HAVE_ISPC
DECLARE(ispc_)
#define NIMPL 3
#define PICK(f) (w == 0 ? scalar_##f : w == 1 ? autovec_##f : ispc_##f)
#else
#define NIMPL 2
#define PICK(f) (w == 0 ? scalar_##f : autovec_##f)
#endif

static double freq;
static double now_ms(void) { LARGE_INTEGER t; QueryPerformanceCounter(&t); return (double)t.QuadPart * 1000.0 / freq; }

typedef struct { double ms[H_REPS]; int n; } Samples;

static void add(Samples *s, int rep, double t0) {
    double t1 = now_ms();
    if (rep >= H_WARMUP && s->n < H_REPS) s->ms[s->n++] = t1 - t0;
}

static void report(const char *impl, const char *kernel, double check, Samples *s) {
    printf("R %s %s %.9g", impl, kernel, check);
    for (int i = 0; i < s->n; i++) printf(" %.4f", s->ms[i]);
    printf("\n");
    fflush(stdout);
}

static void *alloc(size_t bytes) { return _aligned_malloc(bytes, 64); }
static double sum_f32(const float *x, size_t n) { double s = 0; for (size_t i = 0; i < n; i++) s += x[i]; return s; }
static double sum_f64(const double *a, const double *b, size_t n) { double s = 0; for (size_t i = 0; i < n; i++) s += a[i] + b[i]; return s; }
static double sum_skin(const SkinOut *x, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; i++) {
        s += x[i].pos.x; s += x[i].pos.y; s += x[i].pos.z;
        s += x[i].norm.x; s += x[i].norm.y; s += x[i].norm.z;
        s += x[i].uv.x; s += x[i].uv.y;
    }
    return s;
}
static double sum_hist(const uint32_t *b, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; i++) s += (double)(i + 1) * (double)b[i];
    return s;
}

#define TIME(impl, kernel, prep, call, check)                                                                        \
    do {                                                                                                             \
        Samples s = { 0 };                                                                                           \
        for (int r = 0; r < H_WARMUP + H_REPS; r++) { prep; double t0 = now_ms(); call; add(&s, r, t0); }            \
        report(impl, kernel, check, &s);                                                                             \
    } while (0)

int main(void) {
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    freq = (double)f.QuadPart;

    size_t mm = (size_t)H_MN * H_MN;
    float *ma = alloc(sizeof(float) * mm), *mb = alloc(sizeof(float) * mm), *mc = alloc(sizeof(float) * mm);
    for (uint32_t i = 0; i < mm; i++) { ma[i] = h_unit(i, 101); mb[i] = h_unit(i, 102); }

    size_t gpx = (size_t)H_GW * H_GH;
    float *gsrc = alloc(sizeof(float) * gpx), *gdst = alloc(sizeof(float) * gpx);
    for (uint32_t i = 0; i < gpx; i++) gsrc[i] = h_unit(i, 103);

    BvhNode *nodes = alloc(sizeof(BvhNode) * H_NODES);
    LeafSphere *spheres = alloc(sizeof(LeafSphere) * H_LEAVES);
    h_build_bvh(nodes, spheres);
    Ray *rays = alloc(sizeof(Ray) * H_RAYS);
    float *hits = alloc(sizeof(float) * H_RAYS);
    for (uint32_t i = 0; i < H_RAYS; i++) rays[i] = h_make_ray(i);

    size_t npx = (size_t)H_NW * H_NH;
    float *noise = alloc(sizeof(float) * npx);

    BoneMat *bones = alloc(sizeof(BoneMat) * H_BONES);
    for (uint32_t b = 0; b < H_BONES; b++) bones[b] = h_make_bone(b);
    SkinVertex *verts = alloc(sizeof(SkinVertex) * H_VERTS);
    SkinOut *vout = alloc(sizeof(SkinOut) * H_VERTS);
    for (uint32_t i = 0; i < H_VERTS; i++) verts[i] = h_make_vertex(i);

    double *xi = alloc(sizeof(double) * H_ODE), *vi = alloc(sizeof(double) * H_ODE);
    double *xo = alloc(sizeof(double) * H_ODE), *vo = alloc(sizeof(double) * H_ODE);
    for (uint32_t i = 0; i < H_ODE; i++) {
        xi[i] = ((double)h_unit(i, 110) - 0.5) * 2.0;
        vi[i] = ((double)h_unit(i, 111) - 0.5) * 2.0;
    }

    uint32_t *hdata = alloc(sizeof(uint32_t) * H_HIST_N);
    uint32_t *bins = alloc(sizeof(uint32_t) * H_BINS);
    for (uint32_t i = 0; i < H_HIST_N; i++) hdata[i] = h_hash(i ^ (112u * 0x85EBCA77u));

    struct { const char *name; int which; } impls[] = { { "c-scalar", 0 }, { "c-autovec", 1 }, { "ispc", 2 } };

    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(mc, 0, sizeof(float) * mm);
        TIME(impls[k].name, "matmul_npot", (void)0, PICK(matmul_npot)(mc, ma, mb, H_MN), sum_f32(mc, mm));
    }
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(gdst, 0, sizeof(float) * gpx);
        TIME(impls[k].name, "gauss_5x5", (void)0, PICK(gauss_5x5)(gdst, gsrc, H_GW, H_GH), sum_f32(gdst, gpx));
    }
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(hits, 0, sizeof(float) * H_RAYS);
        TIME(impls[k].name, "bvh_walk", (void)0, PICK(bvh_walk)(hits, rays, nodes, spheres, H_RAYS), sum_f32(hits, H_RAYS));
    }
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(noise, 0, sizeof(float) * npx);
        TIME(impls[k].name, "fbm_noise", (void)0, PICK(fbm_noise)(noise, H_NW, H_NH), sum_f32(noise, npx));
    }
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(vout, 0, sizeof(SkinOut) * H_VERTS);
        TIME(impls[k].name, "skinning", (void)0, PICK(skinning)(vout, verts, bones, H_VERTS), sum_skin(vout, H_VERTS));
    }
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        memset(xo, 0, sizeof(double) * H_ODE);
        memset(vo, 0, sizeof(double) * H_ODE);
        TIME(impls[k].name, "rk4_f64", (void)0, PICK(rk4_f64)(xo, vo, xi, vi, H_ODE), sum_f64(xo, vo, H_ODE));
    }
    for (int k = 0; k < NIMPL; k++) {
        int w = impls[k].which;
        TIME(impls[k].name, "histogram", memset(bins, 0, sizeof(uint32_t) * H_BINS),
             PICK(histogram)(bins, hdata, H_HIST_N), sum_hist(bins, H_BINS));
    }
    return 0;
}
