// lane_cpu_helpers.h: C functions native Lane code calls, each computing
// exactly what the interpreter does. The compiler includes this for its JIT
// (as static functions); the CPU runtime includes it with LANE_HELPER empty,
// so executables link against the same code.
//
// Native f32 code runs with FTZ and DAZ set. The f32 helpers switch to the
// default MXCSR around the C library call, as the interpreter computes them;
// native code flushes their results. f64 code (and so the f64 helpers) runs
// with the default MXCSR already.

#ifndef LANE_CPU_HELPERS_H
#define LANE_CPU_HELPERS_H

#include <math.h>
#include <stdint.h>
#include <xmmintrin.h>
#include "lane_cpu.h"

#ifndef LANE_HELPER
#define LANE_HELPER
#endif

#define NH_DEFAULT_CSR(body) do { uint32_t csr_ = _mm_getcsr(); _mm_setcsr(csr_ & ~0x8040u); body; _mm_setcsr(csr_); } while (0)

LANE_HELPER float nh_sinf(float x) { float r; NH_DEFAULT_CSR(r = sinf(x)); return r; }
LANE_HELPER float nh_cosf(float x) { float r; NH_DEFAULT_CSR(r = cosf(x)); return r; }
LANE_HELPER float nh_tanf(float x) { float r; NH_DEFAULT_CSR(r = tanf(x)); return r; }
LANE_HELPER float nh_expf(float x) { float r; NH_DEFAULT_CSR(r = expf(x)); return r; }
LANE_HELPER float nh_logf(float x) { float r; NH_DEFAULT_CSR(r = logf(x)); return r; }
LANE_HELPER float nh_powf(float x, float y) { float r; NH_DEFAULT_CSR(r = powf(x, y)); return r; }
// atan2f looks at its operands' bits, so denormals (0 to native code) are made
// 0 here: atan2(1e-40, -1e-40) is atan2(0, -0) on every target. A denormal
// angle is made 0 too.
static inline float nh_flush_(float x) {
    union { float f; uint32_t u; } b = { x };
    if (!(b.u & 0x7F800000u)) b.u &= 0x80000000u;
    return b.f;
}
LANE_HELPER float nh_atan2f(float y, float x) { float r; NH_DEFAULT_CSR(r = atan2f(nh_flush_(y), nh_flush_(x))); return nh_flush_(r); }
LANE_HELPER float nh_fmaf(float x, float y, float z) { float r; NH_DEFAULT_CSR(r = fmaf(x, y, z)); return r; }
LANE_HELPER float nh_fmodf(float x, float y) { float r; NH_DEFAULT_CSR(r = (float)fmod((double)x, (double)y)); return r; }
LANE_HELPER float nh_u64_to_f32(uint64_t v) { float r; NH_DEFAULT_CSR(r = (float)(double)v); return r; }
LANE_HELPER float nh_i64_to_f32(int64_t v) { float r; NH_DEFAULT_CSR(r = (float)(double)v); return r; }

LANE_HELPER double nh_sin(double x) { return sin(x); }
LANE_HELPER double nh_cos(double x) { return cos(x); }
LANE_HELPER double nh_tan(double x) { return tan(x); }
LANE_HELPER double nh_exp(double x) { return exp(x); }
LANE_HELPER double nh_log(double x) { return log(x); }
LANE_HELPER double nh_pow(double x, double y) { return pow(x, y); }
LANE_HELPER double nh_atan2(double y, double x) { return atan2(y, x); }
LANE_HELPER double nh_fma(double x, double y, double z) { return fma(x, y, z); }
LANE_HELPER double nh_fmod(double x, double y) { return fmod(x, y); }
LANE_HELPER double nh_u64_to_f64(uint64_t v) { return (double)v; }

// Float to integer, saturating; NaN gives 0.
LANE_HELPER uint64_t nh_f2i(double d, uint32_t bits, uint32_t sg) {
    if (d != d) return 0;
    double lo = sg ? -ldexp(1.0, (int)bits - 1) : 0.0;
    double hi = sg ? ldexp(1.0, (int)bits - 1) - 1.0 : ldexp(1.0, (int)bits) - 1.0;
    if (bits >= 64) hi = sg ? (double)INT64_MAX : (double)UINT64_MAX;
    if (d <= lo) return sg ? (uint64_t)(bits >= 64 ? INT64_MIN : -(int64_t)(1ull << (bits - 1))) : 0;
    if (d >= hi) return sg ? (bits >= 64 ? (uint64_t)INT64_MAX : (1ull << (bits - 1)) - 1) : (bits >= 64 ? UINT64_MAX : (1ull << bits) - 1);
    return sg ? (uint64_t)(int64_t)d : (uint64_t)d;
}

// Bit reversal, byte swap and rotations of the low `bits` bits.
// op_bits = op << 8 | bits, op a LANE_BITOP_ value.
LANE_HELPER uint64_t nh_bitop(uint64_t v, uint64_t amount, uint32_t op_bits) {
    uint32_t op = op_bits >> 8, bits = op_bits & 0xFF;
    uint64_t mask = bits >= 64 ? ~0ull : (1ull << bits) - 1;
    uint64_t x = v & mask, r = 0;
    switch (op) {
    case LANE_BITOP_REVERSE:
        for (uint32_t i = 0; i < bits; i++) if (x >> i & 1) r |= 1ull << (bits - 1 - i);
        return r;
    case LANE_BITOP_BYTE_SWAP: {
        uint32_t bytes = (bits + 7) / 8;
        for (uint32_t i = 0; i < bytes; i++) r |= ((x >> (8 * i)) & 0xff) << (8 * (bytes - 1 - i));
        return r;
    }
    case LANE_BITOP_ROTL: case LANE_BITOP_ROTR: {
        uint32_t a = (uint32_t)amount % bits;   // the interpreter truncates the amount to u32 first
        if (!a) return x;
        r = op == LANE_BITOP_ROTL ? (x << a) | (x >> (bits - a)) : (x >> a) | (x << (bits - a));
        return r & mask;
    }
    }
    return v;
}

#endif
