// The benchmark kernels in plain C, as a C programmer would write them
// (restrict pointers: Lane assumes kernel parameters do not alias, too).
// Built twice: auto-vectorization off (c-scalar) and on (c-autovec), both
// with -ffp-contract=off, so the float operations are Lane's, one by one.
#include "../common.h"

#ifndef PREFIX
#error define PREFIX
#endif
#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#define NAME(n) CAT(PREFIX, n)

void NAME(saxpy)(float *restrict out, const float *restrict xs, const float *restrict ys, float a, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) out[i] = a * xs[i] + ys[i];
}

// partials[i] adds xs[i], xs[i + S], ... in that order (S = the partial count).
void NAME(sum)(float *restrict partials, const float *restrict xs, uint32_t n, uint32_t stride) {
    for (uint32_t i = 0; i < stride; i++) partials[i] = 0.0f;
    for (uint32_t k = 0; k < n / stride; k++) {
        const float *row = xs + (size_t)k * stride;
        for (uint32_t i = 0; i < stride; i++) partials[i] += row[i];
    }
}

void NAME(mandelbrot)(uint32_t *restrict out, uint32_t w, uint32_t h) {
    float scale = 3.0f / (float)w;
    for (uint32_t py = 0; py < h; py++) {
        for (uint32_t px = 0; px < w; px++) {
            float cx = ((float)px - (float)w * 0.5f) * scale - 0.5f;
            float cy = ((float)py - (float)h * 0.5f) * scale;
            float x = 0.0f, y = 0.0f;
            uint32_t n = 0;
            while (n < 256 && x * x + y * y < 4.0f) {
                float t = x * x - y * y + cx;
                y = 2.0f * x * y + cy;
                x = t;
                n++;
            }
            out[(size_t)py * w + px] = n;
        }
    }
}

void NAME(gather)(float *restrict out, const uint32_t *restrict idx, const float *restrict table, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) out[i] = table[idx[i]] * 2.0f + 1.0f;
}

static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

void NAME(blur)(float *restrict out, const float *restrict src, uint32_t w, uint32_t h) {
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            size_t i = (size_t)y * w + x;
            float s;
            if (x > 0 && x + 1 < w && y > 0 && y + 1 < h) {
                s = src[i - w - 1] + src[i - w] + src[i - w + 1]
                  + src[i - 1]     + src[i]     + src[i + 1]
                  + src[i + w - 1] + src[i + w] + src[i + w + 1];
            } else {
                s = 0.0f;
                for (int dy = 0; dy < 3; dy++) {
                    for (int dx = 0; dx < 3; dx++) {
                        int cx = clampi((int)x + dx - 1, 0, (int)w - 1);
                        int cy = clampi((int)y + dy - 1, 0, (int)h - 1);
                        s += src[(size_t)cy * w + (size_t)cx];
                    }
                }
            }
            out[i] = s * (1.0f / 9.0f);
        }
    }
}

// The ray tracer (examples/raytracer/render.lane), one pixel at a time.
#define FAR 1.0e30f
#define EPS 0.001f
#define MAX_BOUNCES 4

typedef struct { float t; f3 normal, color; float reflect; } Hit;

static uint32_t rt_hash(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t h = a * 0x9E3779B1u + b * 0x85EBCA77u + c * 0xC2B2AE3Du;
    h = (h ^ (h >> 15)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12)) * 0x297A2D39u;
    return h ^ (h >> 15);
}

static float rt_random(uint32_t a, uint32_t b, uint32_t c) { return (float)(rt_hash(a, b, c) >> 8) / 16777216.0f; }

static f3 sky(const Scene *s, f3 d) {
    float t = sqrtf(fminf(fmaxf(d.y, 0.0f), 1.0f));
    return add3(s->horizon, scale3(sub3(s->zenith, s->horizon), t));
}

static Hit intersect(const Scene *sc, const Sphere *sp, uint32_t ns, f3 o, f3 d) {
    Hit hit = { FAR, { 0, 1, 0 }, { 0, 0, 0 }, 0.0f };
    if (d.y < -0.0001f) {
        float t = (sc->floor_y - o.y) / d.y;
        if (t > EPS) {
            f3 p = add3(o, scale3(d, t));
            int odd = ((int)floorf(p.x) + (int)floorf(p.z)) & 1;
            hit.t = t;
            hit.normal = v3(0, 1, 0);
            hit.color = odd == 0 ? sc->floor_a : sc->floor_b;
            hit.reflect = sc->floor_reflect;
        }
    }
    for (uint32_t k = 0; k < ns; k++) {
        Sphere s = sp[k];
        f3 oc = sub3(o, s.center);
        float b = dot3(oc, d);
        float c = dot3(oc, oc) - s.radius * s.radius;
        float disc = b * b - c;
        if (disc > 0.0f) {
            float t = -b - sqrtf(disc);
            if (t > EPS && t < hit.t) {
                hit.t = t;
                f3 n = sub3(add3(o, scale3(d, t)), s.center);
                hit.normal = v3(n.x / s.radius, n.y / s.radius, n.z / s.radius);
                hit.color = s.color;
                hit.reflect = s.reflect;
            }
        }
    }
    return hit;
}

static float sunlit(const Scene *sc, const Sphere *sp, uint32_t ns, f3 p) {
    float lit = 1.0f;
    for (uint32_t k = 0; k < ns; k++) {
        Sphere s = sp[k];
        f3 oc = sub3(p, s.center);
        float b = dot3(oc, sc->sun_dir);
        float c = dot3(oc, oc) - s.radius * s.radius;
        float disc = b * b - c;
        if (disc > 0.0f && -b - sqrtf(disc) > EPS) lit = 0.0f;
    }
    return lit;
}

static f3 trace(const Scene *sc, const Sphere *sp, uint32_t ns, f3 o, f3 d) {
    f3 color = v3(0, 0, 0), weight = v3(1, 1, 1);
    for (int bounce = 0; bounce < MAX_BOUNCES; bounce++) {
        Hit hit = intersect(sc, sp, ns, o, d);
        if (hit.t == FAR) {
            color = add3(color, mul3(weight, sky(sc, d)));
            break;
        }
        f3 p = add3(o, scale3(d, hit.t));
        f3 n = hit.normal;
        float diffuse = fmaxf(dot3(n, sc->sun_dir), 0.0f) * sunlit(sc, sp, ns, add3(p, scale3(n, EPS)));
        f3 ambient = scale3(sky(sc, n), 0.35f);
        color = add3(color, scale3(mul3(mul3(weight, hit.color), add3(scale3(sc->sun_color, diffuse), ambient)), 1.0f - hit.reflect));
        weight = mul3(weight, scale3(hit.color, hit.reflect));
        d = sub3(d, scale3(n, 2.0f * dot3(d, n)));
        o = add3(p, scale3(n, EPS));
        if (!(hit.reflect > 0.0f && fmaxf(weight.x, fmaxf(weight.y, weight.z)) > 0.01f)) break;
    }
    return color;
}

void NAME(raytrace)(float *restrict out, const Sphere *sp, uint32_t ns, const Scene *sc, const View *v) {
    uint32_t count = v->width * v->height;
    Camera cam = sc->camera;
    float aspect = (float)v->width / (float)v->height;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t x = i % v->width, y = i / v->width;
        f3 acc = v3(0, 0, 0);
        for (uint32_t s = 0; s < v->samples; s++) {
            float u = (((float)x + rt_random(i, s, 0)) / (float)v->width * 2.0f - 1.0f) * cam.tan_half * aspect;
            float w = (1.0f - ((float)y + rt_random(i, s, 1)) / (float)v->height * 2.0f) * cam.tan_half;
            f3 d = norm3(add3(add3(cam.forward, scale3(cam.right, u)), scale3(cam.up, w)));
            acc = add3(acc, trace(sc, sp, ns, cam.eye, d));
        }
        float inv = (float)v->samples;
        out[4 * i + 0] = acc.x / inv;
        out[4 * i + 1] = acc.y / inv;
        out[4 * i + 2] = acc.z / inv;
        out[4 * i + 3] = 1.0f;
    }
}

void NAME(matmul)(float *restrict c, const float *restrict a, const float *restrict b, uint32_t n) {
    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t col = 0; col < n; col++) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < n; k++) acc += a[row * n + k] * b[k * n + col];
            c[row * n + col] = acc;
        }
    }
}

void NAME(nbody)(float *restrict out, const float *restrict px, const float *restrict py, const float *restrict pz,
                 const float *restrict m, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        float x = px[i], y = py[i], z = pz[i], ax = 0.0f, ay = 0.0f, az = 0.0f;
        for (uint32_t j = 0; j < n; j++) {
            float dx = px[j] - x, dy = py[j] - y, dz = pz[j] - z;
            float d2 = dx * dx + dy * dy + dz * dz + 0.01f;
            float inv = 1.0f / sqrtf(d2);
            float s = m[j] * inv * inv * inv;
            ax += dx * s;
            ay += dy * s;
            az += dz * s;
        }
        out[i] = ax + ay + az;
    }
}

void NAME(collatz)(uint32_t *restrict steps, uint32_t count) {
    for (uint32_t i = 0; i < count; i++) {
        uint32_t n = i + 1, s = 0;
        while (n != 1) {
            n = (n & 1) == 0 ? n >> 1 : 3 * n + 1;
            s++;
        }
        steps[i] = s;
    }
}

void NAME(grayscale)(float *restrict out, const uint32_t *restrict px, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        uint32_t p = px[i];
        float r = (float)(p & 0xFF), g = (float)((p >> 8) & 0xFF), b = (float)((p >> 16) & 0xFF);
        out[i] = (0.2126f * r + 0.7152f * g + 0.0722f * b) * (1.0f / 255.0f);
    }
}

void NAME(particles)(Particle *restrict out, const Particle *restrict ps, float dt, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        Particle p = ps[i];
        f3 vel = { p.vel.x, p.vel.y - 9.81f * dt, p.vel.z };
        f3 pos = { p.pos.x + vel.x * dt, p.pos.y + vel.y * dt, p.pos.z + vel.z * dt };
        if (pos.y < 0.0f) {
            pos.y = -pos.y;
            vel.y = -vel.y * 0.9f;
        }
        out[i].pos = pos;
        out[i].vel = vel;
    }
}

void NAME(horner)(float *restrict out, const float *restrict xs, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        float x = xs[i], r = 0.0137f;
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
