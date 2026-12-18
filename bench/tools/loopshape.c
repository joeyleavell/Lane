// Mandelbrot loop shapes in C, timed against clang's own (the bench's avx2_mandelbrot):
// B is Lane's generated loop op for op; B1-B7 change one thing each. It found
// that the order of the mask ands decided most of the gap (B6), which led to
// reassociating and/or/xor chains in native2.c. Build:
//   clang-cl /O2 /arch:AVX2 bench\\tools\\loopshape.c

#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>
#define W 1024
static double now(void) { LARGE_INTEGER t, f; QueryPerformanceCounter(&t); QueryPerformanceFrequency(&f); return (double)t.QuadPart * 1000.0 / (double)f.QuadPart; }
typedef void (*Fn)(uint32_t *);

// A: the bench's C
static void A(uint32_t *out) {
    float scale = 3.0f / W;
    __m256 lane = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7), four = _mm256_set1_ps(4.0f), two = _mm256_set1_ps(2.0f);
    for (int py = 0; py < W; py++) {
        __m256 cy = _mm256_set1_ps(((float)py - W * 0.5f) * scale);
        for (int px = 0; px < W; px += 8) {
            __m256 cx = _mm256_sub_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_add_ps(_mm256_set1_ps((float)px), lane), _mm256_set1_ps(W * 0.5f)), _mm256_set1_ps(scale)), _mm256_set1_ps(0.5f));
            __m256 x = _mm256_setzero_ps(), y = x; __m256i n = _mm256_setzero_si256();
            __m256 live = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
            for (int it = 0; it < 256; it++) {
                __m256 xx = _mm256_mul_ps(x, x), yy = _mm256_mul_ps(y, y);
                live = _mm256_and_ps(live, _mm256_cmp_ps(_mm256_add_ps(xx, yy), four, _CMP_LT_OQ));
                if (_mm256_testz_ps(live, live)) break;
                __m256 t = _mm256_add_ps(_mm256_sub_ps(xx, yy), cx);
                __m256 ny = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(two, x), y), cy);
                x = _mm256_blendv_ps(x, t, live); y = _mm256_blendv_ps(y, ny, live);
                n = _mm256_sub_epi32(n, _mm256_castps_si256(live));
            }
            _mm256_storeu_si256((__m256i *)(out + py * W + px), n);
        }
    }
}

// B: Lane's loop, op for op (flags pick variants)
#define LANE_LOOP(NAME, ADDX, SCALARN, SUBN, TESTZ) LANE_LOOP2(NAME, ADDX, SCALARN, SUBN, TESTZ, 0)
#define LANE_LOOP2(NAME, ADDX, SCALARN, SUBN, TESTZ, REASSOC) \
static void NAME(uint32_t *out) { \
    float scale = 3.0f / W; \
    __m256 lane = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7), four = _mm256_set1_ps(4.0f), two = _mm256_set1_ps(2.0f); \
    __m256i sgn = _mm256_set1_epi32((int)0x80000000), lim = _mm256_set1_epi32((int)0x80000100), one = _mm256_set1_epi32(1); \
    for (int py = 0; py < W; py++) { \
        __m256 cy = _mm256_set1_ps(((float)py - W * 0.5f) * scale); \
        for (int px = 0; px < W; px += 8) { \
            __m256 cx = _mm256_sub_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_add_ps(_mm256_set1_ps((float)px), lane), _mm256_set1_ps(W * 0.5f)), _mm256_set1_ps(scale)), _mm256_set1_ps(0.5f)); \
            __m256 x = _mm256_setzero_ps(), y = x; __m256i n = _mm256_setzero_si256(); \
            __m256 m = _mm256_castsi256_ps(_mm256_set1_epi32(-1)); \
            for (int it = 0;; it++) { \
                __m256 c1 = SCALARN ? _mm256_castsi256_ps(_mm256_set1_epi32(it < 256 ? -1 : 0)) \
                                    : _mm256_castsi256_ps(_mm256_cmpgt_epi32(lim, _mm256_xor_si256(n, sgn))); \
                __m256 xx = _mm256_mul_ps(x, x), yy = _mm256_mul_ps(y, y); \
                __m256 c2 = _mm256_cmp_ps(_mm256_add_ps(xx, yy), four, _CMP_LT_OQ); \
                m = REASSOC ? _mm256_and_ps(_mm256_and_ps(m, c1), c2) : _mm256_and_ps(m, _mm256_and_ps(c1, c2)); \
                if (TESTZ ? _mm256_testz_ps(m, m) : !_mm256_movemask_ps(m)) break; \
                __m256 t = _mm256_add_ps(_mm256_sub_ps(xx, yy), cx); \
                __m256 ny = _mm256_add_ps(_mm256_mul_ps(ADDX ? _mm256_add_ps(x, x) : _mm256_mul_ps(two, x), y), cy); \
                y = _mm256_blendv_ps(y, ny, m); x = _mm256_blendv_ps(x, t, m); \
                n = SUBN ? _mm256_sub_epi32(n, _mm256_castps_si256(m)) \
                         : _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(n), _mm256_castsi256_ps(_mm256_add_epi32(n, one)), m)); \
            } \
            _mm256_storeu_si256((__m256i *)(out + py * W + px), n); \
        } \
    } \
}
LANE_LOOP(B, 0, 0, 0, 0)
LANE_LOOP(B1, 1, 0, 0, 0)
LANE_LOOP(B2, 0, 1, 0, 0)
LANE_LOOP(B3, 0, 0, 1, 0)
LANE_LOOP(B4, 0, 0, 0, 1)
LANE_LOOP(B5, 1, 1, 1, 1)
LANE_LOOP2(B6, 0, 0, 0, 0, 1)
LANE_LOOP2(B7, 0, 1, 0, 0, 1)

int main(void) {
    uint32_t *out = malloc(sizeof(uint32_t) * W * W);
    struct { const char *name; Fn fn; } v[] = { {"A clang", A}, {"B lane", B}, {"B1 x+x", B1}, {"B2 scalar n", B2}, {"B3 n-=m", B3}, {"B4 testz", B4}, {"B5 all", B5}, {"B6 reassoc", B6}, {"B7 reas+sc", B7} };
    for (int r = 0; r < 2; r++) for (int k = 0; k < 9; k++) {
        double best = 1e9; uint64_t sum = 0;
        for (int rep = 0; rep < 7; rep++) { double t0 = now(); v[k].fn(out); double t = now() - t0; if (t < best) best = t; }
        for (int i = 0; i < W * W; i++) sum += out[i];
        if (r) printf("%-12s %6.1f ms  %llu\n", v[k].name, best, (unsigned long long)sum);
    }
    return 0;
}
