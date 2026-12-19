// Holdout benchmarks in plain C (compiled twice: c-scalar and c-autovec).
// Uses fmaf/fma where Lane's contraction rule fuses a * b + c so checksums
// match bit-for-bit against Lane.
#include "../common.h"

#ifndef PREFIX
#error define PREFIX
#endif
#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#define NAME(n) CAT(PREFIX, n)

// 1. Non-power-of-two runtime-stride matmul (500x500).
void NAME(matmul_npot)(float *restrict c, const float *restrict a, const float *restrict b, uint32_t n) {
    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t col = 0; col < n; col++) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < n; k++) {
                acc = fmaf(a[(size_t)row * n + k], b[(size_t)k * n + col], acc);
            }
            c[(size_t)row * n + col] = acc;
        }
    }
}

// 2. 5x5 Gaussian blur (exact integer weights [1,4,6,4,1] / 256, clamped edges).
static inline int h_clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

static float gauss_row5(const float *p) {
    float s = p[-2];
    s = fmaf(p[-1], 4.0f, s);
    s = fmaf(p[0],  6.0f, s);
    s = fmaf(p[1],  4.0f, s);
    return s + p[2];
}

void NAME(gauss_5x5)(float *restrict out, const float *restrict src, uint32_t w, uint32_t h) {
    static const float kw[5] = { 1.0f, 4.0f, 6.0f, 4.0f, 1.0f };
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            float s = 0.0f;
            if (x >= 2 && x + 2 < w && y >= 2 && y + 2 < h) {
                size_t i = (size_t)y * w + x;
                size_t r = (size_t)w;
                float r0 = gauss_row5(src + i - 2 * r);
                float r1 = gauss_row5(src + i - r);
                float r2 = gauss_row5(src + i);
                float r3 = gauss_row5(src + i + r);
                float r4 = gauss_row5(src + i + 2 * r);
                s = fmaf(r1, 4.0f, r0);
                s = fmaf(r2, 6.0f, s);
                s = fmaf(r3, 4.0f, s);
                s = s + r4;
            } else {
                for (int dy = 0; dy < 5; dy++) {
                    int cy = h_clampi((int)y + dy - 2, 0, (int)h - 1);
                    float rs = 0.0f;
                    for (int dx = 0; dx < 5; dx++) {
                        int cx = h_clampi((int)x + dx - 2, 0, (int)w - 1);
                        rs = fmaf(src[(size_t)cy * w + (size_t)cx], kw[dx], rs);
                    }
                    s = fmaf(rs, kw[dy], s);
                }
            }
            out[(size_t)y * w + x] = s * (1.0f / 256.0f);
        }
    }
}

// 3. Divergent binary BVH ray-AABB traversal with local [8]u32 stack.
static inline float h_minf(float a, float b) { return a < b ? a : b; }
static inline float h_maxf(float a, float b) { return a > b ? a : b; }

void NAME(bvh_walk)(float *restrict out, const Ray *restrict rays, const BvhNode *restrict nodes,
                    const LeafSphere *restrict spheres, uint32_t nrays) {
    for (uint32_t i = 0; i < nrays; i++) {
        Ray ray = rays[i];
        float invx = 1.0f / ray.d.x;
        float invy = 1.0f / ray.d.y;
        float invz = 1.0f / ray.d.z;
        float best = 1.0e30f;
        uint32_t stk[8];
        uint32_t sp = 1;
        stk[0] = 0;
        while (sp > 0) {
            sp -= 1;
            uint32_t ni = stk[sp];
            BvhNode nd = nodes[ni];
            float t0x = (nd.bmin.x - ray.o.x) * invx, t1x = (nd.bmax.x - ray.o.x) * invx;
            float t0y = (nd.bmin.y - ray.o.y) * invy, t1y = (nd.bmax.y - ray.o.y) * invy;
            float t0z = (nd.bmin.z - ray.o.z) * invz, t1z = (nd.bmax.z - ray.o.z) * invz;
            float tmin = h_maxf(h_maxf(h_minf(t0x, t1x), h_minf(t0y, t1y)), h_maxf(h_minf(t0z, t1z), 0.0f));
            float tmax = h_minf(h_minf(h_maxf(t0x, t1x), h_maxf(t0y, t1y)), h_minf(h_maxf(t0z, t1z), best));
            if (tmin <= tmax) {
                if (nd.count != 0) {
                    LeafSphere s = spheres[nd.left];
                    float ocx = ray.o.x - s.center.x;
                    float ocy = ray.o.y - s.center.y;
                    float ocz = ray.o.z - s.center.z;
                    float b = fmaf(ocz, ray.d.z, fmaf(ocy, ray.d.y, ocx * ray.d.x));
                    float c = fmaf(-s.radius, s.radius, fmaf(ocz, ocz, fmaf(ocy, ocy, ocx * ocx)));
                    float disc = fmaf(b, b, -c);
                    if (disc > 0.0f) {
                        float t = -b - sqrtf(disc);
                        if (t > 0.001f && t < best) best = t;
                    }
                } else {
                    stk[sp] = nd.left;
                    stk[sp + 1] = nd.left + 1;
                    sp += 2;
                }
            }
        }
        out[i] = best < 1.0e20f ? best : 0.0f;
    }
}

// 4. 2-D Procedural Value-Noise FBM (6 octaves).
static inline float hash2f(int32_t ix, int32_t iy) {
    uint32_t h = (uint32_t)ix * 0x9E3779B1u ^ ((uint32_t)iy * 0x85EBCA77u);
    h = (h ^ (h >> 15)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12)) * 0x297A2D39u;
    return (float)((h ^ (h >> 15)) >> 8) * (1.0f / 16777216.0f);
}

static inline float vnoise2(float x, float y) {
    float fx = floorf(x), fy = floorf(y);
    int32_t ix = (int32_t)fx, iy = (int32_t)fy;
    float ux = x - fx, uy = y - fy;
    float sx = ux * ux * fmaf(-2.0f, ux, 3.0f);
    float sy = uy * uy * fmaf(-2.0f, uy, 3.0f);
    float n00 = hash2f(ix, iy);
    float n10 = hash2f(ix + 1, iy);
    float n01 = hash2f(ix, iy + 1);
    float n11 = hash2f(ix + 1, iy + 1);
    float nx0 = fmaf(n10 - n00, sx, n00);
    float nx1 = fmaf(n11 - n01, sx, n01);
    return fmaf(nx1 - nx0, sy, nx0);
}

void NAME(fbm_noise)(float *restrict out, uint32_t w, uint32_t h) {
    float inv_w = 8.0f / (float)w;
    float inv_h = 8.0f / (float)h;
    for (uint32_t py = 0; py < h; py++) {
        for (uint32_t px = 0; px < w; px++) {
            float x = (float)px * inv_w;
            float y = (float)py * inv_h;
            float sum = 0.0f, amp = 0.5f, freq = 1.0f;
            for (uint32_t oct = 0; oct < 6; oct++) {
                sum = fmaf(vnoise2(x * freq, y * freq), amp, sum);
                freq *= 2.0f;
                amp *= 0.5f;
            }
            out[(size_t)py * w + px] = sum;
        }
    }
}

// 5. 48-byte AoS skinned vertex transform (2-bone linear blend skinning).
static inline hf3 mul_pt(BoneMat M, hf3 p) {
    float x = fmaf(M.m[2], p.z, fmaf(M.m[1], p.y, fmaf(M.m[0], p.x, M.m[3])));
    float y = fmaf(M.m[6], p.z, fmaf(M.m[5], p.y, fmaf(M.m[4], p.x, M.m[7])));
    float z = fmaf(M.m[10], p.z, fmaf(M.m[9], p.y, fmaf(M.m[8], p.x, M.m[11])));
    return (hf3){ x, y, z };
}

static inline hf3 mul_dir(BoneMat M, hf3 n) {
    float x = fmaf(M.m[2], n.z, fmaf(M.m[1], n.y, M.m[0] * n.x));
    float y = fmaf(M.m[6], n.z, fmaf(M.m[5], n.y, M.m[4] * n.x));
    float z = fmaf(M.m[10], n.z, fmaf(M.m[9], n.y, M.m[8] * n.x));
    return (hf3){ x, y, z };
}

void NAME(skinning)(SkinOut *restrict out, const SkinVertex *restrict verts, const BoneMat *restrict bones, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        SkinVertex v = verts[i];
        BoneMat m0 = bones[v.bone0];
        BoneMat m1 = bones[v.bone1];
        hf3 p0 = mul_pt(m0, v.pos), p1 = mul_pt(m1, v.pos);
        hf3 n0 = mul_dir(m0, v.norm), n1 = mul_dir(m1, v.norm);
        hf3 p = { fmaf(p1.x, v.w1, p0.x * v.w0), fmaf(p1.y, v.w1, p0.y * v.w0), fmaf(p1.z, v.w1, p0.z * v.w0) };
        float nx = fmaf(n1.x, v.w1, n0.x * v.w0);
        float ny = fmaf(n1.y, v.w1, n0.y * v.w0);
        float nz = fmaf(n1.z, v.w1, n0.z * v.w0);
        float inv = 1.0f / sqrtf(fmaf(nz, nz, fmaf(ny, ny, nx * nx)));
        out[i] = (SkinOut){ p, { nx * inv, ny * inv, nz * inv }, v.uv };
    }
}

// 6. Double-precision (f64) RK4 Duffing oscillator integrator.
static inline double duffing(double x, double v) {
    double x3 = x * x * x;
    return fma(-0.05, v, fma(-0.25, x3, -1.5 * x));
}

void NAME(rk4_f64)(double *restrict xo, double *restrict vo, const double *restrict xi, const double *restrict vi, uint32_t n) {
    const double dt = 0.015625;
    const double half = 0.5 * dt;
    const double sixth = dt / 6.0;
    for (uint32_t i = 0; i < n; i++) {
        double x = xi[i], v = vi[i];
        for (uint32_t s = 0; s < H_ODE_STEP; s++) {
            double k1x = v, k1v = duffing(x, v);
            double x2 = fma(half, k1x, x), v2 = fma(half, k1v, v);
            double k2x = v2, k2v = duffing(x2, v2);
            double x3 = fma(half, k2x, x), v3 = fma(half, k2v, v);
            double k3x = v3, k3v = duffing(x3, v3);
            double x4 = fma(dt, k3x, x), v4 = fma(dt, k3v, v);
            double k4x = v4, k4v = duffing(x4, v4);
            x = fma(sixth, (k1x + 2.0 * k2x + 2.0 * k3x + k4x), x);
            v = fma(sixth, (k1v + 2.0 * k2v + 2.0 * k3v + k4v), v);
        }
        xo[i] = x;
        vo[i] = v;
    }
}

// 7. 256-bin histogram (scalar C increments directly on 1T).
void NAME(histogram)(uint32_t *restrict bins, const uint32_t *restrict data, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        bins[data[i] & (H_BINS - 1u)] += 1;
    }
}
