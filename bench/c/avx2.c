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
            __m256 cx = _mm256_sub_ps(_mm256_mul_ps(_mm256_sub_ps(fx, _mm256_set1_ps((float)w * 0.5f)), _mm256_set1_ps(scale)),
                                      _mm256_set1_ps(0.5f));
            __m256 x = _mm256_setzero_ps(), y = _mm256_setzero_ps();
            __m256i n = _mm256_setzero_si256();
            __m256 live = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
            for (int it = 0; it < 256; it++) {
                __m256 xx = _mm256_mul_ps(x, x), yy = _mm256_mul_ps(y, y);
                live = _mm256_and_ps(live, _mm256_cmp_ps(_mm256_add_ps(xx, yy), four, _CMP_LT_OQ));
                if (_mm256_testz_ps(live, live)) break;
                __m256 t = _mm256_add_ps(_mm256_sub_ps(xx, yy), cx);
                __m256 ny = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(two, x), y), cy);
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
