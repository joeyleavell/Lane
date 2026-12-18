// The benchmark kernels in ISPC (Intel's SPMD compiler for CPU SIMD), written as
// an ISPC programmer would: the same computations as bench/lane/kernels.lane and
// bench/c/plain.c, on 8-lane AVX2 (--target=avx2-i32x8), one thread. Exported
// as ispc_<kernel> with bench/c/main.c's signatures; structs as bench/common.h.

struct F3 { float x, y, z; };
struct Sphere { F3 center; float radius; F3 color; float reflect; };
struct Camera { F3 eye, forward, right, up; float tan_half; };
struct Scene {
    Camera camera;
    F3 sun_dir, sun_color, horizon, zenith;
    float floor_y;
    F3 floor_a, floor_b;
    float floor_reflect;
};
struct View { uint32 width, height, samples; };
struct Particle { F3 pos, vel; };

// 1. saxpy
export void ispc_saxpy(uniform float out[], uniform const float xs[], uniform const float ys[], uniform float a,
                       uniform uint32 n) {
    foreach (i = 0 ... n) out[i] = a * xs[i] + ys[i];
}

// 2. Strided sums: partial i adds xs[i], xs[i + P], ...
export void ispc_sum(uniform float partials[], uniform const float xs[], uniform uint32 n, uniform uint32 p) {
    uniform uint32 rows = n / p;
    foreach (i = 0 ... p) {
        float acc = 0.0f;
        for (uniform uint32 k = 0; k < rows; k++) acc += xs[k * p + i];
        partials[i] = acc;
    }
}

// 3. Mandelbrot
static inline uint32 escape(float cx, float cy) {
    float x = 0.0f, y = 0.0f;
    uint32 n = 0;
    while (n < 256 && x * x + y * y < 4.0f) {
        float t = x * x - y * y + cx;
        y = 2.0f * x * y + cy;
        x = t;
        n++;
    }
    return n;
}

export void ispc_mandelbrot(uniform uint32 out[], uniform uint32 w, uniform uint32 h) {
    uniform float scale = 3.0f / (float)w;
    foreach (py = 0 ... h, px = 0 ... w) {
        float cx = ((float)px - (float)w * 0.5f) * scale - 0.5f;
        float cy = ((float)py - (float)h * 0.5f) * scale;
        out[py * w + px] = escape(cx, cy);
    }
}

// 4. Gather
export void ispc_gather(uniform float out[], uniform const uint32 idx[], uniform const float table[], uniform uint32 n) {
    foreach (i = 0 ... n) out[i] = table[idx[i]] * 2.0f + 1.0f;
}

// 5. A 3x3 box blur, edges clamped
export void ispc_blur(uniform float out[], uniform const float src[], uniform uint32 w, uniform uint32 h) {
    foreach (y = 0 ... h, x = 0 ... w) {
        float s = 0.0f;
        int i = y * (uniform int)w + x;   // (signed: ISPC's indices; i - w - 1 must not wrap)
        uniform int iw = (uniform int)w;
        if (x > 0 && x + 1 < iw && y > 0 && y + 1 < (uniform int)h) {
            s = src[i - iw - 1] + src[i - iw] + src[i - iw + 1] + src[i - 1] + src[i] + src[i + 1] + src[i + iw - 1]
                + src[i + iw] + src[i + iw + 1];
        } else {
            for (uniform int dy = 0; dy < 3; dy++) {
                for (uniform int dx = 0; dx < 3; dx++) {
                    int cx = min(max((int)x + dx - 1, 0), (uniform int)w - 1);
                    int cy = min(max((int)y + dy - 1, 0), (uniform int)h - 1);
                    s += src[cy * iw + cx];
                }
            }
        }
        out[i] = s * (1.0f / 9.0f);
    }
}

// 6. The ray tracer's shade kernel
static const uniform uint32 MAX_BOUNCES = 4;
static const uniform float FAR = 1.0e30f;
static const uniform float EPS = 0.001f;

struct Hit { float t; float<3> normal; float<3> color; float reflect; };

static inline float<3> v(uniform F3 a) { float<3> r = { a.x, a.y, a.z }; return r; }
static inline float dot(float<3> a, float<3> b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline uniform float<3> uv(uniform F3 a) { uniform float<3> r = { a.x, a.y, a.z }; return r; }

static inline uint32 rt_hash(uint32 a, uniform uint32 b, uniform uint32 c) {
    uint32 h = a * 0x9E3779B1u + b * 0x85EBCA77u + c * 0xC2B2AE3Du;
    h = (h ^ (h >> 15)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12)) * 0x297A2D39u;
    return h ^ (h >> 15);
}

static inline float rt_random(uint32 a, uniform uint32 b, uniform uint32 c) {
    return (float)(int)(rt_hash(a, b, c) >> 8) / 16777216.0f;   // (24 bits: the int conversion)
}

static inline float<3> sky(uniform const Scene &sc, float<3> d) {
    float t = sqrt(clamp(d.y, 0.0f, 1.0f));
    return uv(sc.horizon) + (uv(sc.zenith) - uv(sc.horizon)) * t;
}

static Hit intersect(uniform const Scene &sc, uniform const Sphere sp[], uniform uint32 ns, float<3> o, float<3> d) {
    float<3> up = { 0.0f, 1.0f, 0.0f }, black = { 0.0f, 0.0f, 0.0f };
    Hit hit;
    hit.t = FAR;
    hit.normal = up;
    hit.color = black;
    hit.reflect = 0.0f;
    if (d.y < -0.0001f) {
        float t = (sc.floor_y - o.y) / d.y;
        if (t > EPS) {
            float<3> p = o + d * t;
            int odd = ((int)floor(p.x) + (int)floor(p.z)) & 1;
            hit.t = t;
            hit.normal = up;
            hit.color = odd == 0 ? uv(sc.floor_a) : uv(sc.floor_b);
            hit.reflect = sc.floor_reflect;
        }
    }
    for (uniform uint32 k = 0; k < ns; k++) {
        uniform float<3> center = uv(sp[k].center);
        uniform float radius = sp[k].radius;
        float<3> oc = o - center;
        float b = dot(oc, d);
        float c = dot(oc, oc) - radius * radius;
        float disc = b * b - c;
        if (disc > 0.0f) {
            float t = -b - sqrt(disc);
            if (t > EPS && t < hit.t) {
                hit.t = t;
                hit.normal = (o + d * t - center) / radius;
                hit.color = uv(sp[k].color);
                hit.reflect = sp[k].reflect;
            }
        }
    }
    return hit;
}

static float sunlit(uniform const Scene &sc, uniform const Sphere sp[], uniform uint32 ns, float<3> p) {
    float lit = 1.0f;
    for (uniform uint32 k = 0; k < ns; k++) {
        uniform float<3> center = uv(sp[k].center);
        uniform float radius = sp[k].radius;
        float<3> oc = p - center;
        float b = dot(oc, uv(sc.sun_dir));
        float c = dot(oc, oc) - radius * radius;
        float disc = b * b - c;
        if (disc > 0.0f && -b - sqrt(disc) > EPS) lit = 0.0f;
    }
    return lit;
}

static float<3> trace(uniform const Scene &sc, uniform const Sphere sp[], uniform uint32 ns, float<3> o, float<3> d) {
    float<3> color = { 0.0f, 0.0f, 0.0f }, weight = { 1.0f, 1.0f, 1.0f };
    for (uniform uint32 bounce = 0; bounce < MAX_BOUNCES; bounce++) {
        Hit hit = intersect(sc, sp, ns, o, d);
        if (hit.t == FAR) {
            color += weight * sky(sc, d);
            break;
        }
        float<3> p = o + d * hit.t;
        float<3> n = hit.normal;
        float diffuse = max(dot(n, uv(sc.sun_dir)), 0.0f) * sunlit(sc, sp, ns, p + n * EPS);
        float<3> ambient = sky(sc, n) * 0.35f;
        color += weight * hit.color * (uv(sc.sun_color) * diffuse + ambient) * (1.0f - hit.reflect);
        weight *= hit.color * hit.reflect;
        d = d - n * (2.0f * dot(d, n));
        o = p + n * EPS;
        if (!(hit.reflect > 0.0f && max(weight.x, max(weight.y, weight.z)) > 0.01f)) break;
    }
    return color;
}

export void ispc_raytrace(uniform float out[], uniform const Sphere sp[], uniform uint32 ns, uniform const Scene &sc,
                          uniform const View &view) {
    uniform float aspect = (float)view.width / (float)view.height;
    uniform const Camera &cam = sc.camera;
    foreach (y = 0 ... view.height, x = 0 ... view.width) {
        uint32 i = y * view.width + x;
        float<3> acc = { 0.0f, 0.0f, 0.0f };
        for (uniform uint32 s = 0; s < view.samples; s++) {
            float u = (((float)(int)x + rt_random(i, s, 0)) / (float)view.width * 2.0f - 1.0f) * cam.tan_half * aspect;
            float w = (1.0f - ((float)(int)y + rt_random(i, s, 1)) / (float)view.height * 2.0f) * cam.tan_half;
            float<3> d = uv(cam.forward) + uv(cam.right) * u + uv(cam.up) * w;
            d = d / sqrt(dot(d, d));
            acc += trace(sc, sp, ns, uv(cam.eye), d);
        }
        acc = acc / (float)view.samples;
        out[4 * i + 0] = acc.x;
        out[4 * i + 1] = acc.y;
        out[4 * i + 2] = acc.z;
        out[4 * i + 3] = 1.0f;
    }
}

// 7. Matrix multiply: a lane a column, k in order
export void ispc_matmul(uniform float c[], uniform const float a[], uniform const float b[], uniform uint32 n) {
    for (uniform uint32 row = 0; row < n; row++) {
        foreach (col = 0 ... n) {
            float acc = 0.0f;
            for (uniform uint32 k = 0; k < n; k++) acc += a[row * n + k] * b[k * n + col];
            c[row * n + col] = acc;
        }
    }
}

// 8. N-body
export void ispc_nbody(uniform float out[], uniform const float px[], uniform const float py[], uniform const float pz[],
                       uniform const float m[], uniform uint32 n) {
    foreach (i = 0 ... n) {
        float x = px[i], y = py[i], z = pz[i];
        float ax = 0.0f, ay = 0.0f, az = 0.0f;
        for (uniform uint32 j = 0; j < n; j++) {
            float dx = px[j] - x, dy = py[j] - y, dz = pz[j] - z;
            float d2 = dx * dx + dy * dy + dz * dz + 0.01f;
            float inv = 1.0f / sqrt(d2);
            float s = m[j] * inv * inv * inv;
            ax += dx * s;
            ay += dy * s;
            az += dz * s;
        }
        out[i] = ax + ay + az;
    }
}

// 9. Collatz
export void ispc_collatz(uniform uint32 steps[], uniform uint32 count) {
    foreach (i = 0 ... count) {
        uint32 n = i + 1, s = 0;
        while (n != 1) {
            n = (n & 1) == 0 ? n >> 1 : 3 * n + 1;
            s++;
        }
        steps[i] = s;
    }
}

// 10. RGBA8 to luminance
export void ispc_grayscale(uniform float out[], uniform const uint32 px[], uniform uint32 n) {
    foreach (i = 0 ... n) {
        uint32 p = px[i];
        float r = (float)(int)(p & 0xFF), g = (float)(int)((p >> 8) & 0xFF), b = (float)(int)((p >> 16) & 0xFF);
        out[i] = (0.2126f * r + 0.7152f * g + 0.0722f * b) * (1.0f / 255.0f);
    }
}

// 11. Particles, an array of structs
export void ispc_particles(uniform Particle out[], uniform const Particle ps[], uniform float dt, uniform uint32 n) {
    foreach (i = 0 ... n) {
        Particle p = ps[i];
        F3 vel = { p.vel.x, p.vel.y - 9.81f * dt, p.vel.z };
        F3 pos = { p.pos.x + vel.x * dt, p.pos.y + vel.y * dt, p.pos.z + vel.z * dt };
        if (pos.y < 0.0f) {
            pos.y = -pos.y;
            vel.y = -vel.y * 0.9f;
        }
        Particle q = { pos, vel };
        out[i] = q;
    }
}

// 12. Horner, degree 10
export void ispc_horner(uniform float out[], uniform const float xs[], uniform uint32 n) {
    foreach (i = 0 ... n) {
        float x = xs[i];
        float r = 0.0137f;
        r = r * x - 0.0421f;
        r = r * x + 0.1234f;
        r = r * x - 0.2071f;
        r = r * x + 0.3333f;
        r = r * x - 0.4142f;
        r = r * x + 0.5f;
        r = r * x - 0.6180f;
        r = r * x + 0.7071f;
        r = r * x - 0.8660f;
        r = r * x + 1.0f;
        out[i] = r;
    }
}
