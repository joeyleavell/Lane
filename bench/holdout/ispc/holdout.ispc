// Untested-territory holdout benchmarks in ISPC (avx2-i32x8, one thread).

struct F3 { float x, y, z; };
struct F2 { float x, y; };
struct BvhNode { F3 bmin; uint32 left; F3 bmax; uint32 count; };
struct LeafSphere { F3 center; float radius; };
struct Ray { F3 o; float pad0; F3 d; float pad1; };
struct SkinVertex { F3 pos; F3 norm; F2 uv; uint32 bone0; uint32 bone1; float w0; float w1; };
struct SkinOut { F3 pos; F3 norm; F2 uv; };
struct BoneMat { float m[16]; };

// 1. Non-power-of-two runtime-stride matmul
export void ispc_matmul_npot(uniform float c[], uniform const float a[], uniform const float b[], uniform uint32 n) {
    for (uniform uint32 row = 0; row < n; row++) {
        foreach (col = 0 ... n) {
            float acc = 0.0f;
            for (uniform uint32 k = 0; k < n; k++) {
                acc += a[row * n + k] * b[k * n + col];
            }
            c[row * n + col] = acc;
        }
    }
}

// 2. 5x5 Gaussian blur (exact integer weights [1,4,6,4,1] / 256)
static inline float gauss_row5_v(uniform const float src[], int base) {
    float s = src[base - 2];
    s = s + src[base - 1] * 4.0f;
    s = s + src[base]     * 6.0f;
    s = s + src[base + 1] * 4.0f;
    return s + src[base + 2];
}

export void ispc_gauss_5x5(uniform float out[], uniform const float src[], uniform uint32 w, uniform uint32 h) {
    static const uniform float kw[5] = { 1.0f, 4.0f, 6.0f, 4.0f, 1.0f };
    uniform int iw = (uniform int)w, ih = (uniform int)h;
    foreach (y = 0 ... h, x = 0 ... w) {
        int ix = (int)x, iy = (int)y;
        int i = iy * iw + ix;
        float s = 0.0f;
        if (ix >= 2 && ix + 2 < iw && iy >= 2 && iy + 2 < ih) {
            float r0 = gauss_row5_v(src, i - 2 * iw);
            float r1 = gauss_row5_v(src, i - iw);
            float r2 = gauss_row5_v(src, i);
            float r3 = gauss_row5_v(src, i + iw);
            float r4 = gauss_row5_v(src, i + 2 * iw);
            s = r0 + r1 * 4.0f + r2 * 6.0f + r3 * 4.0f + r4;
        } else {
            for (uniform int dy = 0; dy < 5; dy++) {
                int cy = min(max(iy + dy - 2, 0), ih - 1);
                float rs = 0.0f;
                for (uniform int dx = 0; dx < 5; dx++) {
                    int cx = min(max(ix + dx - 2, 0), iw - 1);
                    rs += src[cy * iw + cx] * kw[dx];
                }
                s += rs * kw[dy];
            }
        }
        out[i] = s * (1.0f / 256.0f);
    }
}

// 3. Divergent binary BVH ray-AABB traversal with local [8]uint32 stack
export void ispc_bvh_walk(uniform float out[], uniform const Ray rays[], uniform const BvhNode nodes[],
                          uniform const LeafSphere spheres[], uniform uint32 nrays) {
    foreach (i = 0 ... nrays) {
        float ox = rays[i].o.x, oy = rays[i].o.y, oz = rays[i].o.z;
        float dx = rays[i].d.x, dy = rays[i].d.y, dz = rays[i].d.z;
        float invx = 1.0f / dx, invy = 1.0f / dy, invz = 1.0f / dz;
        float best = 1.0e30f;
        uint32 stk[8];
        uint32 sp = 1;
        stk[0] = 0;
        while (sp > 0) {
            sp -= 1;
            uint32 ni = stk[sp];
            float bminx = nodes[ni].bmin.x, bminy = nodes[ni].bmin.y, bminz = nodes[ni].bmin.z;
            float bmaxx = nodes[ni].bmax.x, bmaxy = nodes[ni].bmax.y, bmaxz = nodes[ni].bmax.z;
            uint32 left = nodes[ni].left;
            uint32 count = nodes[ni].count;
            float t0x = (bminx - ox) * invx, t1x = (bmaxx - ox) * invx;
            float t0y = (bminy - oy) * invy, t1y = (bmaxy - oy) * invy;
            float t0z = (bminz - oz) * invz, t1z = (bmaxz - oz) * invz;
            float tmin = max(max(min(t0x, t1x), min(t0y, t1y)), max(min(t0z, t1z), 0.0f));
            float tmax = min(min(max(t0x, t1x), max(t0y, t1y)), min(max(t0z, t1z), best));
            if (tmin <= tmax) {
                if (count != 0) {
                    float cx = spheres[left].center.x, cy = spheres[left].center.y, cz = spheres[left].center.z;
                    float rad = spheres[left].radius;
                    float ocx = ox - cx, ocy = oy - cy, ocz = oz - cz;
                    float b = ocx * dx + ocy * dy + ocz * dz;
                    float c = ocx * ocx + ocy * ocy + ocz * ocz - rad * rad;
                    float disc = b * b - c;
                    if (disc > 0.0f) {
                        float t = -b - sqrt(disc);
                        if (t > 0.001f && t < best) best = t;
                    }
                } else {
                    stk[sp] = left;
                    stk[sp + 1] = left + 1;
                    sp += 2;
                }
            }
        }
        out[i] = best < 1.0e20f ? best : 0.0f;
    }
}

// 4. 2-D Procedural Value-Noise FBM (6 octaves)
static inline float hash2f(int32 ix, int32 iy) {
    uint32 h = ((uint32)ix * 0x9E3779B1u) ^ ((uint32)iy * 0x85EBCA77u);
    h = (h ^ (h >> 15)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12)) * 0x297A2D39u;
    return (float)(int)((h ^ (h >> 15)) >> 8) * (1.0f / 16777216.0f);
}

static inline float vnoise2(float x, float y) {
    float fx = floor(x), fy = floor(y);
    int32 ix = (int32)fx, iy = (int32)fy;
    float ux = x - fx, uy = y - fy;
    float sx = ux * ux * (3.0f - 2.0f * ux);
    float sy = uy * uy * (3.0f - 2.0f * uy);
    float n00 = hash2f(ix, iy);
    float n10 = hash2f(ix + 1, iy);
    float n01 = hash2f(ix, iy + 1);
    float n11 = hash2f(ix + 1, iy + 1);
    float nx0 = n00 + (n10 - n00) * sx;
    float nx1 = n01 + (n11 - n01) * sx;
    return nx0 + (nx1 - nx0) * sy;
}

export void ispc_fbm_noise(uniform float out[], uniform uint32 w, uniform uint32 h) {
    uniform float inv_w = 8.0f / (uniform float)w;
    uniform float inv_h = 8.0f / (uniform float)h;
    foreach (py = 0 ... h, px = 0 ... w) {
        float x = (float)px * inv_w;
        float y = (float)py * inv_h;
        float sum = 0.0f, amp = 0.5f, freq = 1.0f;
        for (uniform uint32 oct = 0; oct < 6; oct++) {
            sum += vnoise2(x * freq, y * freq) * amp;
            freq *= 2.0f;
            amp *= 0.5f;
        }
        out[py * w + px] = sum;
    }
}

// 5. 48-byte AoS skinned vertex transform
export void ispc_skinning(uniform SkinOut out[], uniform const SkinVertex verts[],
                          uniform const BoneMat bones[], uniform uint32 n) {
    foreach (i = 0 ... n) {
        float px = verts[i].pos.x, py = verts[i].pos.y, pz = verts[i].pos.z;
        float nx = verts[i].norm.x, ny = verts[i].norm.y, nz = verts[i].norm.z;
        float uvx = verts[i].uv.x, uvy = verts[i].uv.y;
        uint32 b0 = verts[i].bone0, b1 = verts[i].bone1;
        float w0 = verts[i].w0, w1 = verts[i].w1;

        float p0x = bones[b0].m[0] * px + bones[b0].m[1] * py + bones[b0].m[2] * pz + bones[b0].m[3];
        float p0y = bones[b0].m[4] * px + bones[b0].m[5] * py + bones[b0].m[6] * pz + bones[b0].m[7];
        float p0z = bones[b0].m[8] * px + bones[b0].m[9] * py + bones[b0].m[10] * pz + bones[b0].m[11];

        float p1x = bones[b1].m[0] * px + bones[b1].m[1] * py + bones[b1].m[2] * pz + bones[b1].m[3];
        float p1y = bones[b1].m[4] * px + bones[b1].m[5] * py + bones[b1].m[6] * pz + bones[b1].m[7];
        float p1z = bones[b1].m[8] * px + bones[b1].m[9] * py + bones[b1].m[10] * pz + bones[b1].m[11];

        float n0x = bones[b0].m[0] * nx + bones[b0].m[1] * ny + bones[b0].m[2] * nz;
        float n0y = bones[b0].m[4] * nx + bones[b0].m[5] * ny + bones[b0].m[6] * nz;
        float n0z = bones[b0].m[8] * nx + bones[b0].m[9] * ny + bones[b0].m[10] * nz;

        float n1x = bones[b1].m[0] * nx + bones[b1].m[1] * ny + bones[b1].m[2] * nz;
        float n1y = bones[b1].m[4] * nx + bones[b1].m[5] * ny + bones[b1].m[6] * nz;
        float n1z = bones[b1].m[8] * nx + bones[b1].m[9] * ny + bones[b1].m[10] * nz;

        float rnx = n0x * w0 + n1x * w1;
        float rny = n0y * w0 + n1y * w1;
        float rnz = n0z * w0 + n1z * w1;
        float inv = 1.0f / sqrt(rnx * rnx + rny * rny + rnz * rnz);

        out[i].pos.x = p0x * w0 + p1x * w1;
        out[i].pos.y = p0y * w0 + p1y * w1;
        out[i].pos.z = p0z * w0 + p1z * w1;
        out[i].norm.x = rnx * inv;
        out[i].norm.y = rny * inv;
        out[i].norm.z = rnz * inv;
        out[i].uv.x = uvx;
        out[i].uv.y = uvy;
    }
}

// 6. Double-precision (f64) RK4 Duffing oscillator
static inline double duffing(double x, double v) {
    double x3 = x * x * x;
    return -1.5 * x - 0.25 * x3 - 0.05 * v;
}

export void ispc_rk4_f64(uniform double xo[], uniform double vo[], uniform const double xi[],
                         uniform const double vi[], uniform uint32 n) {
    uniform double dt = 0.015625;
    uniform double half = 0.5 * dt;
    uniform double sixth = dt / 6.0;
    foreach (i = 0 ... n) {
        double x = xi[i], v = vi[i];
        for (uniform uint32 s = 0; s < 64; s++) {
            double k1x = v, k1v = duffing(x, v);
            double x2 = x + half * k1x, v2 = v + half * k1v;
            double k2x = v2, k2v = duffing(x2, v2);
            double x3 = x + half * k2x, v3 = v + half * k2v;
            double k3x = v3, k3v = duffing(x3, v3);
            double x4 = x + dt * k3x, v4 = v + dt * k3v;
            double k4x = v4, k4v = duffing(x4, v4);
            x += sixth * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
            v += sixth * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        }
        xo[i] = x;
        vo[i] = v;
    }
}

// 7. 256-bin atomic histogram
export void ispc_histogram(uniform uint32 bins[], uniform const uint32 data[], uniform uint32 n) {
    foreach (i = 0 ... n) {
        uint32 b = data[i] & 255u;
        atomic_add_global(&bins[b], 1u);
    }
}
