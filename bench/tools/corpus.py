"""A larger program for compile-time measurements: K renamed copies of the
benchmark's code in each language.

    python bench/tools/corpus.py OUT_DIR K

Writes OUT_DIR/lane (a project: K copies of kernels.lane and scalar.lane, each
with an `exercise` fn that calls every fn and dispatches every kernel, so
`lane build` compiles all of it for x86 and SPIR-V), OUT_DIR/c (K translation
units of plain.c and of avx2.c) and OUT_DIR/glsl (K copies of each shader).
"""

import os
import re
import sys

BENCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Calls every fn and dispatches every kernel of one copy (names before renaming).
EXERCISE = """
pub fn exercise(pool: *cpu.Pool, a: *mem.Arena) {
    let n: u32 = MN * MN;
    let f = mem.alloc(a, f32, u64(n));
    let g = mem.alloc(a, f32, u64(n));
    let h = mem.alloc(a, f32, u64(n));
    let u = mem.alloc(a, u32, u64(n));
    let parts = mem.alloc(a, Particle, u64(n));
    let pout = mem.alloc(a, Particle, u64(n));
    let colors = mem.alloc(a, f32x4, 64);
    let spheres = mem.alloc(a, Sphere, 4);
    cpu.dispatch(pool, fill_unit, n, f, 1);
    cpu.dispatch(pool, fill_unit, n, g, 2);
    cpu.dispatch(pool, fill_index, n, u, 5, 255);
    cpu.dispatch(pool, saxpy, n, h, f, g, 2.5);
    cpu.dispatch(pool, sum_strided, 64, h, f);
    cpu.dispatch(pool, mandelbrot, 64 * 64, u, 64, 64);
    cpu.dispatch(pool, gather_table, n, h, u, g);
    cpu.dispatch(pool, blur, 64 * 64, h, f, 64, 64);
    cpu.dispatch(pool, shade, 64, colors, spheres, Scene{ .. }, View{ width = 8, height = 8, samples = 1 });
    cpu.dispatch(pool, matmul, n, h, f, g);
    cpu.dispatch(pool, nbody, 64, h, f, g, f, g);
    cpu.dispatch(pool, collatz, 64, u);
    cpu.dispatch(pool, grayscale, n, h, u);
    cpu.dispatch(pool, fill_particles, n, parts);
    cpu.dispatch(pool, particles, n, pout, parts, 0.01);
    cpu.dispatch(pool, horner, n, h, f);
    saxpy_scalar(h, f, g, 2.5);
    sum_scalar(h[0..64], f);
    mandelbrot_scalar(u[0..4096], 64, 64);
    gather_scalar(h, u, g);
    blur_scalar(h[0..4096], f[0..4096], 64, 64);
    matmul_scalar(h, f, g);
    nbody_scalar(h[0..64], f[0..64], g[0..64], f[0..64], g[0..64]);
    collatz_scalar(u[0..64]);
    grayscale_scalar(h, u);
    particles_scalar(pout, parts, 0.01);
    horner_scalar(h, f);
}
"""

DECL = re.compile(r"^(?:pub )?(?:kernel|spmd fn|fn|struct|const) (\w+)", re.M)


def lane_copy(texts, k):
    names = sorted({n for t in texts for n in DECL.findall(t)}, key=len, reverse=True)
    pat = re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\b")
    body = "\n".join(texts)
    return "import std.mem;\nimport std.cpu;\n\n" + pat.sub(lambda m: "%s_c%d" % (m.group(1), k), body)


def main():
    out, count = sys.argv[1], int(sys.argv[2])
    lane_dir, c_dir, glsl_dir = (os.path.join(out, d) for d in ("lane", "c", "glsl"))
    for d in (lane_dir, c_dir, glsl_dir):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            p = os.path.join(d, f)
            if os.path.isfile(p):
                os.remove(p)
    texts = [open(os.path.join(BENCH, "lane", f), encoding="utf-8").read() for f in ("kernels.lane", "scalar.lane")]
    texts.append(EXERCISE)
    for k in range(count):
        with open(os.path.join(lane_dir, "copy%d.lane" % k), "w", encoding="utf-8", newline="\n") as f:
            f.write(lane_copy(texts, k))
    with open(os.path.join(lane_dir, "main.lane"), "w", encoding="utf-8", newline="\n") as f:
        f.write("import std.mem;\nimport std.cpu;\n\npub fn main() -> i32 {\n")
        f.write("    var arena = mem.arena_reserve(u64(1) << 30);\n")
        f.write("    var pool = cpu.create_pool(&arena, cpu.PoolDesc{ threads = 1 });\n")
        for k in range(count):
            f.write("    exercise_c%d(&pool, &arena);\n" % k)
        f.write("    return 0;\n}\n")
    with open(os.path.join(lane_dir, "project.lane"), "w", encoding="utf-8", newline="\n") as f:
        f.write('import std.build;\n\npub const project = build.Project{\n    name = "corpus",\n'
                '    outputs = [build.exe("corpus", "."), build.spirv("corpus-gpu", ".")],\n'
                '    cpu_targets = [build.avx2],\n    gpu_lane_count = 32,\n};\n')
    c = os.path.join(BENCH, "c").replace("\\", "/")
    avx2 = open(os.path.join(BENCH, "c", "avx2.c"), encoding="utf-8").read().replace('#include "../common.h"', '#include "%s/../common.h"' % c)
    for k in range(count):
        with open(os.path.join(c_dir, "plain%d.c" % k), "w", encoding="utf-8", newline="\n") as f:
            f.write('#define PREFIX c%d_\n#include "%s/plain.c"\n' % (k, c))
        with open(os.path.join(c_dir, "avx2_%d.c" % k), "w", encoding="utf-8", newline="\n") as f:
            f.write(re.sub(r"\bavx2_(\w+)\(", lambda m: "avx2_%s_c%d(" % (m.group(1), k), avx2))
    glsl = os.path.join(BENCH, "glsl")
    for name in sorted(os.listdir(glsl)):
        src = open(os.path.join(glsl, name), encoding="utf-8").read()
        if name.endswith(".glsl"):
            open(os.path.join(glsl_dir, name), "w", encoding="utf-8", newline="\n").write(src)
            continue
        for k in range(count):
            open(os.path.join(glsl_dir, "%s_%d.comp" % (name[:-5], k)), "w", encoding="utf-8", newline="\n").write(src)


if __name__ == "__main__":
    main()
