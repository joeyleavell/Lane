// Shared inputs, sizes, and struct layouts for the untested-territory holdout
// benchmarks (bench/holdout/). Kept separate from the core 12 kernels so we
// can test how well backend passes generalize to unseen code patterns.
#ifndef HOLDOUT_COMMON_H
#define HOLDOUT_COMMON_H

#include <stdint.h>
#include <math.h>

enum {
    H_MN       = 500,       // matmul_npot: non-power-of-two runtime stride
    H_GW       = 1024,      // gauss_5x5: 2-D grid(2) 5x5 stencil
    H_GH       = 1024,
    H_RAYS     = 1 << 17,   // bvh_walk: 131,072 rays over 63-node BVH
    H_NODES    = 63,
    H_LEAVES   = 32,
    H_NW       = 512,       // fbm_noise: 512x512, 6 octaves
    H_NH       = 512,
    H_VERTS    = 1 << 19,   // skinning: 524,288 48-byte AoS vertices
    H_BONES    = 32,
    H_ODE      = 1 << 16,   // rk4_f64: 65,536 f64 oscillators x 64 steps
    H_ODE_STEP = 64,
    H_HIST_N   = 1 << 22,   // histogram: 4M u32s into 256 bins
    H_BINS     = 256,
    H_WARMUP   = 2,
    H_REPS     = 10,
};

static inline uint32_t h_hash(uint32_t i) {
    uint32_t h = i * 0x9E3779B1u;
    h = (h ^ (h >> 15)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12)) * 0x297A2D39u;
    return h ^ (h >> 15);
}

static inline float h_unit(uint32_t i, uint32_t stream) {
    return (float)(h_hash(i ^ (stream * 0x85EBCA77u)) >> 8) / 16777216.0f;
}

typedef struct { float x, y, z; } hf3;
typedef struct { float x, y; } hf2;

typedef struct {
    hf3 bmin;
    uint32_t left;   // internal: left child (right = left + 1); leaf: sphere index
    hf3 bmax;
    uint32_t count;  // 0 = internal, 1 = leaf
} BvhNode;

typedef struct {
    hf3 center;
    float radius;
} LeafSphere;

typedef struct {
    hf3 o;
    float pad0;
    hf3 d;
    float pad1;
} Ray;

typedef struct {
    hf3 pos;
    hf3 norm;
    hf2 uv;
    uint32_t bone0;
    uint32_t bone1;
    float w0;
    float w1;
} SkinVertex;   // 48 bytes (12 4-byte fields, mixed f32/u32)

typedef struct {
    hf3 pos;
    hf3 norm;
    hf2 uv;
} SkinOut;      // 32 bytes (8 4-byte fields)

typedef struct {
    float m[16]; // row-major 4x4: rows 0..2 transform xyz + translation
} BoneMat;

static inline void h_build_bvh(BvhNode nodes[H_NODES], LeafSphere spheres[H_LEAVES]) {
    // 32 leaf spheres on a 4x4x2 grid in [-4, 4] x [-4, 4] x [2, 6].
    for (uint32_t k = 0; k < H_LEAVES; k++) {
        uint32_t ix = k & 3u, iy = (k >> 2) & 3u, iz = (k >> 4) & 1u;
        float cx = -3.0f + 2.0f * (float)ix + (h_unit(k, 40) - 0.5f) * 0.4f;
        float cy = -3.0f + 2.0f * (float)iy + (h_unit(k, 41) - 0.5f) * 0.4f;
        float cz =  3.0f + 2.0f * (float)iz + (h_unit(k, 42) - 0.5f) * 0.4f;
        float r  =  0.45f + 0.25f * h_unit(k, 43);
        spheres[k] = (LeafSphere){ { cx, cy, cz }, r };
        uint32_t ni = 31u + k;
        nodes[ni].bmin = (hf3){ cx - r, cy - r, cz - r };
        nodes[ni].bmax = (hf3){ cx + r, cy + r, cz + r };
        nodes[ni].left = k;
        nodes[ni].count = 1;
    }
    for (int i = 30; i >= 0; i--) {
        uint32_t l = (uint32_t)(2 * i + 1), r = l + 1;
        nodes[i].bmin.x = nodes[l].bmin.x < nodes[r].bmin.x ? nodes[l].bmin.x : nodes[r].bmin.x;
        nodes[i].bmin.y = nodes[l].bmin.y < nodes[r].bmin.y ? nodes[l].bmin.y : nodes[r].bmin.y;
        nodes[i].bmin.z = nodes[l].bmin.z < nodes[r].bmin.z ? nodes[l].bmin.z : nodes[r].bmin.z;
        nodes[i].bmax.x = nodes[l].bmax.x > nodes[r].bmax.x ? nodes[l].bmax.x : nodes[r].bmax.x;
        nodes[i].bmax.y = nodes[l].bmax.y > nodes[r].bmax.y ? nodes[l].bmax.y : nodes[r].bmax.y;
        nodes[i].bmax.z = nodes[l].bmax.z > nodes[r].bmax.z ? nodes[l].bmax.z : nodes[r].bmax.z;
        nodes[i].left = l;
        nodes[i].count = 0;
    }
}

static inline Ray h_make_ray(uint32_t i) {
    float ox = (h_unit(i, 50) - 0.5f) * 6.0f;
    float oy = (h_unit(i, 51) - 0.5f) * 6.0f;
    float oz = -2.0f;
    float tx = (h_unit(i, 52) - 0.5f) * 8.0f;
    float ty = (h_unit(i, 53) - 0.5f) * 8.0f;
    float tz =  4.0f;
    float dx = tx - ox, dy = ty - oy, dz = tz - oz;
    if (dx > -0.001f && dx < 0.001f) dx = 0.05f;
    if (dy > -0.001f && dy < 0.001f) dy = 0.05f;
    float inv = 1.0f / sqrtf(fmaf(dz, dz, fmaf(dy, dy, dx * dx)));
    return (Ray){ { ox, oy, oz }, 0.0f, { dx * inv, dy * inv, dz * inv }, 0.0f };
}

static inline BoneMat h_make_bone(uint32_t b) {
    float a = (float)b * 0.19634954f; // b * pi / 16
    float c = cosf(a), s = sinf(a);
    float tx = (h_unit(b, 60) - 0.5f) * 2.0f;
    float ty = (h_unit(b, 61) - 0.5f) * 2.0f;
    float tz = (h_unit(b, 62) - 0.5f) * 2.0f;
    BoneMat M = {{
        c, -s, 0.0f, tx,
        s,  c, 0.0f, ty,
        0.0f, 0.0f, 1.0f, tz,
        0.0f, 0.0f, 0.0f, 1.0f,
    }};
    return M;
}

static inline SkinVertex h_make_vertex(uint32_t i) {
    float nx = h_unit(i, 73) - 0.5f;
    float ny = h_unit(i, 74) - 0.5f;
    float nz = h_unit(i, 75) + 0.1f;
    float inv = 1.0f / sqrtf(fmaf(nz, nz, fmaf(ny, ny, nx * nx)));
    float w0 = 0.25f + 0.5f * h_unit(i, 78);
    SkinVertex v;
    v.pos = (hf3){ (h_unit(i, 70) - 0.5f) * 4.0f, (h_unit(i, 71) - 0.5f) * 4.0f, (h_unit(i, 72) - 0.5f) * 4.0f };
    v.norm = (hf3){ nx * inv, ny * inv, nz * inv };
    v.uv = (hf2){ h_unit(i, 76), h_unit(i, 77) };
    v.bone0 = h_hash(i ^ (79u * 0x85EBCA77u)) & (H_BONES - 1u);
    v.bone1 = h_hash(i ^ (80u * 0x85EBCA77u)) & (H_BONES - 1u);
    v.w0 = w0;
    v.w1 = 1.0f - w0;
    return v;
}

#endif
