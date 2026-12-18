// What every benchmark implementation shares: the inputs (the same values as
// bench/lane/kernels.lane's fill kernels make), the sizes, and the ray
// tracer's scene, laid out as Lane lays out its structs (f32x3 is 12 bytes).
#ifndef BENCH_COMMON_H
#define BENCH_COMMON_H

#include <stdint.h>
#include <math.h>

enum {
    BENCH_N        = 1 << 24,   // saxpy, sum, gather, grayscale, horner
    BENCH_MN       = 512,       // matmul
    BENCH_NB       = 2048,      // n-body
    BENCH_NC       = 1 << 17,   // Collatz (every trajectory below 2^32)
    BENCH_NP       = 1 << 21,   // particles
    BENCH_TABLE    = 1 << 20,   // gather's table
    BENCH_PARTIALS = 1 << 16,   // sum: items
    BENCH_MW       = 1024,      // Mandelbrot
    BENCH_BW       = 2048,      // blur
    BENCH_RW       = 640,       // ray tracer
    BENCH_RH       = 360,
    BENCH_RS       = 4,
    BENCH_WARMUP   = 2,
    BENCH_REPS     = 10,
};

#define BENCH_SAXPY_A 2.5f

static inline uint32_t bench_hash(uint32_t i) {
    uint32_t h = i * 0x9E3779B1u;
    h = (h ^ (h >> 15)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12)) * 0x297A2D39u;
    return h ^ (h >> 15);
}

// In [0, 1).
static inline float bench_unit(uint32_t i, uint32_t stream) {
    return (float)(bench_hash(i ^ (stream * 0x85EBCA77u)) >> 8) / 16777216.0f;
}

static inline uint32_t bench_index(uint32_t i, uint32_t stream, uint32_t mask) {
    return bench_hash(i ^ (stream * 0x85EBCA77u)) & mask;
}

// Streams: saxpy xs 1, ys 2; gather table 4, indices 5; blur image 6; sum and
// horner use xs; particles 7-12; n-body x y z 13-15, mass 16; matmul a 17,
// b 18; grayscale pixels 19 (all 32 bits).

typedef struct { float x, y, z; } f3;
typedef struct { f3 center; float radius; f3 color; float reflect; } Sphere;
typedef struct { f3 eye, forward, right, up; float tan_half; } Camera;
typedef struct {
    Camera camera;
    f3 sun_dir, sun_color, horizon, zenith;
    float floor_y;
    f3 floor_a, floor_b;
    float floor_reflect;
} Scene;
typedef struct { uint32_t width, height, samples; } View;
typedef struct { f3 pos, vel; } Particle;   // Lane's: 24 bytes

#define BENCH_DT 0.01f

static inline Particle bench_particle(uint32_t i) {
    Particle p;
    p.pos = (f3){ bench_unit(i, 7) * 10.0f, bench_unit(i, 8) * 10.0f, bench_unit(i, 9) * 10.0f };
    p.vel = (f3){ (bench_unit(i, 10) - 0.5f) * 4.0f, (bench_unit(i, 11) - 0.5f) * 4.0f, (bench_unit(i, 12) - 0.5f) * 4.0f };
    return p;
}

static inline f3 v3(float x, float y, float z) { f3 r = { x, y, z }; return r; }
static inline f3 add3(f3 a, f3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline f3 sub3(f3 a, f3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline f3 mul3(f3 a, f3 b) { return v3(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline f3 scale3(f3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
// a * s + c and a * b + c rounded once, as Lane fuses them (the ray tracer mirrors Lane's expressions).
static inline f3 madds3(f3 a, float s, f3 c) { return v3(fmaf(a.x, s, c.x), fmaf(a.y, s, c.y), fmaf(a.z, s, c.z)); }
static inline f3 madd3(f3 a, f3 b, f3 c) { return v3(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z)); }
// As Lane's dot: the first product, then a fused multiply-add per element.
static inline float dot3(f3 a, f3 b) { return fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x)); }
static inline f3 cross3(f3 a, f3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline f3 norm3(f3 a) { float l = sqrtf(dot3(a, a)); return v3(a.x / l, a.y / l, a.z / l); }

static inline Camera bench_camera(f3 eye, f3 target, float fov_degrees) {
    Camera c;
    c.eye = eye;
    c.forward = norm3(sub3(target, eye));
    c.right = norm3(cross3(v3(0, 1, 0), c.forward));
    c.up = cross3(c.forward, c.right);
    float half = fov_degrees * 0.5f * 3.14159265f / 180.0f;
    c.tan_half = sinf(half) / cosf(half);
    return c;
}

// examples/raytracer/scenes/spheres.scene
static inline void bench_scene(Scene *s, Sphere sp[4], View *v) {
    sp[0] = (Sphere){ { 0.0f, 0.8f, 0.0f }, 0.8f, { 0.85f, 0.2f, 0.15f }, 0.3f };
    sp[1] = (Sphere){ { -1.7f, 0.55f, 0.6f }, 0.55f, { 0.95f, 0.95f, 0.95f }, 0.9f };
    sp[2] = (Sphere){ { 1.6f, 0.45f, -0.3f }, 0.45f, { 0.2f, 0.6f, 0.9f }, 0.05f };
    sp[3] = (Sphere){ { 0.7f, 0.2f, -1.4f }, 0.2f, { 0.95f, 0.8f, 0.2f }, 0.5f };
    s->camera = bench_camera(v3(0.0f, 1.4f, -5.0f), v3(0.0f, 0.6f, 0.0f), 40.0f);
    s->sun_dir = norm3(v3(-0.6f, 0.8f, -0.5f));
    s->sun_color = v3(1.0f, 0.92f, 0.8f);
    s->horizon = v3(0.7f, 0.8f, 0.95f);
    s->zenith = v3(0.1f, 0.3f, 0.8f);
    s->floor_y = 0.0f;
    s->floor_a = v3(0.9f, 0.9f, 0.85f);
    s->floor_b = v3(0.25f, 0.25f, 0.3f);
    s->floor_reflect = 0.15f;
    v->width = BENCH_RW;
    v->height = BENCH_RH;
    v->samples = BENCH_RS;
}

#endif
