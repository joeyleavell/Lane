// The benchmark kernels with AVX2 intrinsics, eight floats at a time: what a
// programmer writing SIMD by hand would do. No FMA and the same order of
// operations as Lane, so the results are the same bits.
#include "../common.h"
#include <immintrin.h>

void avx2_saxpy(float *restrict out, const float *restrict xs, const float *restrict ys, float a, uint32_t n) {
    __m256 va = _mm256_set1_ps(a);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 r = _mm256_add_ps(_mm256_mul_ps(va, _mm256_loadu_ps(xs + i)), _mm256_loadu_ps(ys + i));
        _mm256_storeu_ps(out + i, r);
    }
    for (; i < n; i++) out[i] = a * xs[i] + ys[i];
}

// Row by row through xs (column by column is 3-5x slower: a 256 KB stride).
void avx2_sum(float *restrict partials, const float *restrict xs, uint32_t n, uint32_t stride) {
    for (uint32_t i = 0; i < stride; i += 8) _mm256_storeu_ps(partials + i, _mm256_setzero_ps());
    for (uint32_t k = 0; k < n / stride; k++) {
        const float *row = xs + (size_t)k * stride;
        for (uint32_t i = 0; i < stride; i += 8) {
            _mm256_storeu_ps(partials + i, _mm256_add_ps(_mm256_loadu_ps(partials + i), _mm256_loadu_ps(row + i)));
        }
    }
}

void avx2_mandelbrot(uint32_t *restrict out, uint32_t w, uint32_t h) {
    float scale = 3.0f / (float)w;
    __m256 lane = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7);
    __m256 four = _mm256_set1_ps(4.0f), two = _mm256_set1_ps(2.0f);
    for (uint32_t py = 0; py < h; py++) {
        __m256 cy = _mm256_set1_ps(((float)py - (float)h * 0.5f) * scale);
        for (uint32_t px = 0; px < w; px += 8) {
            __m256 fx = _mm256_add_ps(_mm256_set1_ps((float)px), lane);
            __m256 cx = _mm256_fmsub_ps(_mm256_sub_ps(fx, _mm256_set1_ps((float)w * 0.5f)), _mm256_set1_ps(scale),
                                        _mm256_set1_ps(0.5f));
            __m256 x = _mm256_setzero_ps(), y = _mm256_setzero_ps();
            __m256i n = _mm256_setzero_si256();
            __m256 live = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
            for (int it = 0; it < 256; it++) {
                // as Lane fuses them: x*x + y*y, (x*x - y*y) + cx, 2*x*y + cy
                __m256 yy = _mm256_mul_ps(y, y);
                live = _mm256_and_ps(live, _mm256_cmp_ps(_mm256_fmadd_ps(x, x, yy), four, _CMP_LT_OQ));
                if (_mm256_testz_ps(live, live)) break;
                __m256 t = _mm256_add_ps(_mm256_fmsub_ps(x, x, yy), cx);
                __m256 ny = _mm256_fmadd_ps(_mm256_mul_ps(two, x), y, cy);
                x = _mm256_blendv_ps(x, t, live);
                y = _mm256_blendv_ps(y, ny, live);
                n = _mm256_sub_epi32(n, _mm256_castps_si256(live));   // live lanes are -1
            }
            _mm256_storeu_si256((__m256i *)(out + (size_t)py * w + px), n);
        }
    }
}

void avx2_gather(float *restrict out, const uint32_t *restrict idx, const float *restrict table, uint32_t n) {
    __m256 two = _mm256_set1_ps(2.0f), one = _mm256_set1_ps(1.0f);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_i32gather_ps(table, _mm256_loadu_si256((const __m256i *)(idx + i)), 4);
        _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_mul_ps(v, two), one));
    }
    for (; i < n; i++) out[i] = table[idx[i]] * 2.0f + 1.0f;
}

static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

static float blur_edge(const float *src, uint32_t w, uint32_t h, uint32_t x, uint32_t y) {
    float s = 0.0f;
    for (int dy = 0; dy < 3; dy++) {
        for (int dx = 0; dx < 3; dx++) {
            int cx = clampi((int)x + dx - 1, 0, (int)w - 1);
            int cy = clampi((int)y + dy - 1, 0, (int)h - 1);
            s += src[(size_t)cy * w + (size_t)cx];
        }
    }
    return s * (1.0f / 9.0f);
}

void avx2_blur(float *restrict out, const float *restrict src, uint32_t w, uint32_t h) {
    __m256 ninth = _mm256_set1_ps(1.0f / 9.0f);
    for (uint32_t y = 0; y < h; y++) {
        if (y == 0 || y + 1 == h) {
            for (uint32_t x = 0; x < w; x++) out[(size_t)y * w + x] = blur_edge(src, w, h, x, y);
            continue;
        }
        out[(size_t)y * w] = blur_edge(src, w, h, 0, y);
        uint32_t x = 1;
        for (; x + 8 < w; x += 8) {
            const float *c = src + (size_t)y * w + x;
            __m256 s = _mm256_add_ps(_mm256_loadu_ps(c - w - 1), _mm256_loadu_ps(c - w));
            s = _mm256_add_ps(s, _mm256_loadu_ps(c - w + 1));
            s = _mm256_add_ps(s, _mm256_loadu_ps(c - 1));
            s = _mm256_add_ps(s, _mm256_loadu_ps(c));
            s = _mm256_add_ps(s, _mm256_loadu_ps(c + 1));
            s = _mm256_add_ps(s, _mm256_loadu_ps(c + w - 1));
            s = _mm256_add_ps(s, _mm256_loadu_ps(c + w));
            s = _mm256_add_ps(s, _mm256_loadu_ps(c + w + 1));
            _mm256_storeu_ps(out + (size_t)y * w + x, _mm256_mul_ps(s, ninth));
        }
        for (; x < w; x++) {
            if (x + 1 == w) { out[(size_t)y * w + x] = blur_edge(src, w, h, x, y); continue; }
            const float *c = src + (size_t)y * w + x;
            float s = c[-(int)w - 1] + c[-(int)w] + c[-(int)w + 1] + c[-1] + c[0] + c[1] + c[w - 1] + c[w] + c[w + 1];
            out[(size_t)y * w + x] = s * (1.0f / 9.0f);
        }
    }
}

// The cases below are the Lane kernels written with intrinsics, eight values at
// a time, with the same loops and the same order of operations: what Lane's
// x86 code could be at best for the same program.

void avx2_matmul(float *restrict c, const float *restrict a, const float *restrict b, uint32_t n) {
    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t col = 0; col < n; col += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (uint32_t k = 0; k < n; k++)
                acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_set1_ps(a[row * n + k]), _mm256_loadu_ps(b + (size_t)k * n + col)));
            _mm256_storeu_ps(c + (size_t)row * n + col, acc);
        }
    }
}

void avx2_nbody(float *restrict out, const float *restrict px, const float *restrict py, const float *restrict pz,
                const float *restrict m, uint32_t n) {
    __m256 eps = _mm256_set1_ps(0.01f), one = _mm256_set1_ps(1.0f);
    for (uint32_t i = 0; i < n; i += 8) {
        __m256 x = _mm256_loadu_ps(px + i), y = _mm256_loadu_ps(py + i), z = _mm256_loadu_ps(pz + i);
        __m256 ax = _mm256_setzero_ps(), ay = _mm256_setzero_ps(), az = _mm256_setzero_ps();
        for (uint32_t j = 0; j < n; j++) {
            __m256 dx = _mm256_sub_ps(_mm256_set1_ps(px[j]), x);
            __m256 dy = _mm256_sub_ps(_mm256_set1_ps(py[j]), y);
            __m256 dz = _mm256_sub_ps(_mm256_set1_ps(pz[j]), z);
            // as Lane fuses dx*dx + dy*dy + dz*dz + 0.01: ((fma(dx, dx, dy*dy)) then fma(dz, dz, .)) + 0.01
            __m256 d2 = _mm256_add_ps(_mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy))), eps);
            __m256 inv = _mm256_div_ps(one, _mm256_sqrt_ps(d2));
            __m256 s = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(m[j]), inv), inv), inv);
            ax = _mm256_fmadd_ps(dx, s, ax);
            ay = _mm256_fmadd_ps(dy, s, ay);
            az = _mm256_fmadd_ps(dz, s, az);
        }
        _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_add_ps(ax, ay), az));
    }
}

void avx2_collatz(uint32_t *restrict steps, uint32_t count) {
    __m256i one = _mm256_set1_epi32(1), zero = _mm256_setzero_si256(), lane = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    for (uint32_t i = 0; i < count; i += 8) {
        __m256i n = _mm256_add_epi32(_mm256_set1_epi32((int)i), lane), s = zero;
        for (;;) {
            __m256i live = _mm256_xor_si256(_mm256_cmpeq_epi32(n, one), _mm256_set1_epi32(-1));
            if (_mm256_testz_si256(live, live)) break;
            __m256i even = _mm256_cmpeq_epi32(_mm256_and_si256(n, one), zero);
            __m256i tri = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(n, 1), n), one);
            __m256i next = _mm256_blendv_epi8(tri, _mm256_srli_epi32(n, 1), even);
            n = _mm256_blendv_epi8(n, next, live);
            s = _mm256_sub_epi32(s, live);
        }
        _mm256_storeu_si256((__m256i *)(steps + i), s);
    }
}

void avx2_grayscale(float *restrict out, const uint32_t *restrict px, uint32_t n) {
    __m256i byte = _mm256_set1_epi32(0xFF);
    __m256 kr = _mm256_set1_ps(0.2126f), kg = _mm256_set1_ps(0.7152f), kb = _mm256_set1_ps(0.0722f), k = _mm256_set1_ps(1.0f / 255.0f);
    for (uint32_t i = 0; i < n; i += 8) {
        __m256i p = _mm256_loadu_si256((const __m256i *)(px + i));
        __m256 r = _mm256_cvtepi32_ps(_mm256_and_si256(p, byte));
        __m256 g = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 8), byte));
        __m256 b = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(p, 16), byte));
        __m256 v = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(kr, r), _mm256_mul_ps(kg, g)), _mm256_mul_ps(kb, b));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(v, k));
    }
}

void avx2_particles(Particle *restrict out, const Particle *restrict ps, float dt, uint32_t n) {
    __m256i idx = _mm256_setr_epi32(0, 6, 12, 18, 24, 30, 36, 42);   // floats: 6 a particle
    __m256 vdt = _mm256_set1_ps(dt), g = _mm256_set1_ps(9.81f * dt), damp = _mm256_set1_ps(0.9f), sign = _mm256_set1_ps(-0.0f);
    __m256 zero = _mm256_setzero_ps();
    for (uint32_t i = 0; i < n; i += 8) {
        const float *base = (const float *)(ps + i);
        __m256 c[6];
        for (int f = 0; f < 6; f++) c[f] = _mm256_i32gather_ps(base + f, idx, 4);
        __m256 vy = _mm256_sub_ps(c[4], g);
        __m256 x = _mm256_add_ps(c[0], _mm256_mul_ps(c[3], vdt));
        __m256 y = _mm256_add_ps(c[1], _mm256_mul_ps(vy, vdt));
        __m256 z = _mm256_add_ps(c[2], _mm256_mul_ps(c[5], vdt));
        __m256 under = _mm256_cmp_ps(y, zero, _CMP_LT_OQ);
        y = _mm256_blendv_ps(y, _mm256_xor_ps(y, sign), under);
        vy = _mm256_blendv_ps(vy, _mm256_mul_ps(_mm256_xor_ps(vy, sign), damp), under);
        float t[6][8];
        _mm256_storeu_ps(t[0], x); _mm256_storeu_ps(t[1], y); _mm256_storeu_ps(t[2], z);
        _mm256_storeu_ps(t[3], c[3]); _mm256_storeu_ps(t[4], vy); _mm256_storeu_ps(t[5], c[5]);
        for (int l = 0; l < 8; l++) {
            out[i + l].pos = (f3){ t[0][l], t[1][l], t[2][l] };
            out[i + l].vel = (f3){ t[3][l], t[4][l], t[5][l] };
        }
    }
}

void avx2_horner(float *restrict out, const float *restrict xs, uint32_t n) {
    for (uint32_t i = 0; i < n; i += 8) {
        __m256 x = _mm256_loadu_ps(xs + i), r = _mm256_set1_ps(0.0137f);
        r = _mm256_sub_ps(_mm256_mul_ps(r, x), _mm256_set1_ps(0.0421f));
        r = _mm256_add_ps(_mm256_mul_ps(r, x), _mm256_set1_ps(0.1234f));
        r = _mm256_sub_ps(_mm256_mul_ps(r, x), _mm256_set1_ps(0.2071f));
        r = _mm256_add_ps(_mm256_mul_ps(r, x), _mm256_set1_ps(0.3333f));
        r = _mm256_sub_ps(_mm256_mul_ps(r, x), _mm256_set1_ps(0.4142f));
        r = _mm256_add_ps(_mm256_mul_ps(r, x), _mm256_set1_ps(0.5f));
        r = _mm256_sub_ps(_mm256_mul_ps(r, x), _mm256_set1_ps(0.6180f));
        r = _mm256_add_ps(_mm256_mul_ps(r, x), _mm256_set1_ps(0.7071f));
        r = _mm256_sub_ps(_mm256_mul_ps(r, x), _mm256_set1_ps(0.8660f));
        r = _mm256_add_ps(_mm256_mul_ps(r, x), _mm256_set1_ps(1.0f));
        _mm256_storeu_ps(out + i, r);
    }
}
