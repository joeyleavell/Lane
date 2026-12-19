"""The benchmark matrix: Lane against C on x86 and against GLSL on the GPU.

    python bench/run.py [--rounds N] [--no-gpu]

Builds every implementation, runs them, checks that they computed the same
results, and writes bench/results.md (and prints it).

CPU, one thread, AVX2 + FMA (clang-cl /O2 /arch:AVX2 -mfma -ffp-contract=on, with
fmaf / _mm256_fmadd_ps written where Lane's rule fuses a * b + c, so the float
results are the same bits):
    c-scalar      plain C with auto-vectorization off
    c-autovec     the same C, auto-vectorized
    c-avx2        AVX2 intrinsics written by hand
    ispc          ISPC (bench/ispc/kernels.ispc, avx2-i32x8: 8 lanes), when ISPC is
                  found (ISPC=<ispc.exe>, or unpacked under bench/out/ispc)
    lane-scalar   Lane `fn` code (no lanes)
    lane-simd-1t  the Lane kernel through cpu.dispatch on one thread
    lane-simd-mt  the same on a thread per core (for reference)
GPU (bench/gpu/harness.c, same buffers and push constants, subgroup size 32):
    glsl-gpu      GLSL through glslangValidator
    lane-gpu      the Lane kernel's SPIR-V
Compile time: an optimized lane.exe (built into bench/out/lanec) building this
project and a corpus of CORPUS_COPIES renamed copies of it (bench/tools/
corpus.py), phase by phase (LANE_TIME); clang-cl -O2 and -O0 on the same C;
glslangValidator on the GLSL. The fastest of three runs each.
"""

import argparse
import glob
import os
import time
import platform
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "bench")
OUT = os.path.join(BENCH, "out")
LANE = os.path.join(ROOT, "bin", "lane.exe")
SDK = os.environ.get("VULKAN_SDK", "")
CC = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "LLVM", "bin", "clang-cl.exe")


def find_ispc():
    """ISPC (Intel's SPMD compiler), if there is one: ISPC=<ispc.exe>, else unpacked under bench/out/ispc."""
    if os.environ.get("ISPC"):
        return os.environ["ISPC"]
    for root, _, files in os.walk(os.path.join(OUT, "ispc")):
        if "ispc.exe" in files:
            return os.path.join(root, "ispc.exe")
    return None


ISPC = find_ispc()

KERNELS = [  # (name in the table, CPU name, GPU name, what it stresses)
    ("saxpy", "saxpy", "saxpy", "16M floats: out = a*x + y (memory bound)"),
    ("sum", "sum", "sum_strided", "16M floats into 64K partial sums (memory bound, a reduction)"),
    ("mandelbrot", "mandelbrot", "mandelbrot", "1024x1024, up to 256 iterations (compute, divergent loops)"),
    ("gather", "gather", "gather_table", "16M random reads from a 4 MB table"),
    ("blur", "blur", "blur", "3x3 box blur of 2048x2048, clamped edges (stencil)"),
    ("raytrace", "raytrace", "shade", "640x360, 4 samples: examples/raytracer's shade (calls, structs, branches)"),
    ("matmul", "matmul", "matmul", "512x512 matrices: a row a workgroup (uniform), a column a lane (compute)"),
    ("nbody", "nbody", "nbody", "2048 bodies, every pair: a square root and a division each (compute)"),
    ("collatz", "collatz", "collatz", "steps to 1 from each of 1..131072 (integer, very divergent loops)"),
    ("grayscale", "grayscale", "grayscale", "16M RGBA8 pixels to luminance (byte unpacking, int to float)"),
    ("particles", "particles", "particles", "2M particles of two f32x3, a step under gravity (array of structs)"),
    ("horner", "horner", "horner", "16M values through a degree-10 polynomial (a chain of multiply-adds)"),
]
CPU_IMPLS = ["c-scalar", "c-autovec", "c-avx2", "ispc", "lane-scalar", "lane-simd-1t", "lane-simd-mt"]
CORPUS_COPIES = 20
LANEC = os.path.join(OUT, "lanec", "bin", "lane.exe")   # the optimized compiler: compile times
GPU_IMPLS = ["glsl-gpu", "lane-gpu"]


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        sys.exit("failed: %s\n%s%s" % (" ".join(cmd), r.stdout, r.stderr))
    return r.stdout


def build(gpu):
    os.makedirs(OUT, exist_ok=True)
    common = ["/nologo", "/std:c11", "/O2", "/arch:AVX2", "/clang:-ffp-contract=on", "/clang:-mfma", "/c"]
    c = os.path.join(BENCH, "c")
    sh([CC] + common + ["/clang:-fno-vectorize", "/clang:-fno-slp-vectorize", "/DPREFIX=scalar_",
                        os.path.join(c, "plain.c"), "/Fo" + os.path.join(OUT, "scalar.obj")])
    sh([CC] + common + ["/DPREFIX=autovec_", os.path.join(c, "plain.c"), "/Fo" + os.path.join(OUT, "autovec.obj")])
    sh([CC] + common + [os.path.join(c, "avx2.c"), "/Fo" + os.path.join(OUT, "avx2.obj")])
    objs = ["main.obj", "scalar.obj", "autovec.obj", "avx2.obj"]
    have = []
    if ISPC:   # 8 lanes of AVX2, like Lane's CPU target; ISPC's own float rules (it may fuse multiply-adds)
        sh([ISPC, os.path.join(BENCH, "ispc", "kernels.ispc"), "-O2", "--target=avx2-i32x8", "--opt=disable-assertions",
            "-o", os.path.join(OUT, "ispc.obj")])
        objs.append("ispc.obj")
        have = ["/DHAVE_ISPC"]
    sh([CC] + common + have + [os.path.join(c, "main.c"), "/Fo" + os.path.join(OUT, "main.obj")])
    sh([CC, "/nologo"] + [os.path.join(OUT, o) for o in objs] + ["/Fe" + os.path.join(OUT, "bench_c.exe")])
    sh([LANE, "build", os.path.join(BENCH, "lane")])
    # an optimized compiler (bin/lane.exe is build.bat's debug build) and the corpus, for compile times
    os.makedirs(os.path.join(OUT, "lanec", "obj"), exist_ok=True)
    os.makedirs(os.path.dirname(LANEC), exist_ok=True)
    vk = ["/I" + os.path.join(SDK, "Include"), "/DLANE_HAVE_VULKAN"] if SDK else []
    sh([CC, "/nologo", "/std:c11", "/W4", "/WX", "/D_CRT_SECURE_NO_WARNINGS", "/O2", "/DNDEBUG", "/Zi",
        "-fuse-ld=lld", "-Wno-unused-function", "/Fo" + os.path.join(OUT, "lanec", "obj") + "\\",
        "/Fd" + os.path.join(OUT, "lanec", "obj") + "\\", "/Fe" + LANEC] + vk +
       [os.path.join(ROOT, "compiler", "main.c"), "/link", "/DEBUG", "/INCREMENTAL:NO", "/STACK:0x4000000"])
    sh([CC, "/nologo", "/std:c11", "/D_CRT_SECURE_NO_WARNINGS", "/c", "/MT", "/O2", "/Z7", "-fuse-ld=lld",
        os.path.join(ROOT, "runtime", "cpu", "lane_cpu.c"), "/Fo" + os.path.join(os.path.dirname(LANEC), "lane_cpu.obj")])
    sh([sys.executable, os.path.join(BENCH, "tools", "corpus.py"), os.path.join(OUT, "corpus"), str(CORPUS_COPIES)])
    if gpu:
        glsl = os.path.join(BENCH, "glsl")
        os.makedirs(os.path.join(OUT, "glsl"), exist_ok=True)
        for f in sorted(os.listdir(glsl)):
            if f.endswith(".comp"):
                sh([os.path.join(SDK, "Bin", "glslangValidator.exe"), "--target-env", "vulkan1.3", "-V",
                    os.path.join(glsl, f), "-o", os.path.join(OUT, "glsl", f[:-5] + ".spv")])
        sh([CC, "/nologo", "/std:c11", "/O2", "/D_CRT_SECURE_NO_WARNINGS", "/I" + os.path.join(SDK, "Include"),
            os.path.join(BENCH, "gpu", "harness.c"), "/Fo" + os.path.join(OUT, "harness.obj"),
            "/Fe" + os.path.join(OUT, "harness.exe"), "/link", "/LIBPATH:" + os.path.join(SDK, "Lib"), "vulkan-1.lib"])


def collect(cmd, results, gpu_names=None):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("failed: %s\n%s%s" % (" ".join(cmd), r.stdout, r.stderr))
    for line in r.stdout.splitlines():
        f = line.split()
        if len(f) < 5 or f[0] != "R":
            continue
        impl, kernel, check, ms = f[1], f[2], float(f[3]), [float(x) for x in f[4:]]
        if gpu_names:
            kernel = gpu_names.get(kernel, kernel)
        e = results.setdefault((impl, kernel), {"ms": [], "checks": []})
        e["ms"] += ms
        e["checks"].append(check)
    return r.stderr


def stats(ms):
    s = sorted(ms)
    med = statistics.median(s)
    p10 = s[int(0.1 * (len(s) - 1))]
    p90 = s[int(0.9 * (len(s) - 1))]
    return med, (p90 - p10) / med * 100 if med else 0.0


def fmt_ms(v):
    return "%.3f" % v if v < 1 else "%.2f" % v if v < 10 else "%.1f" % v


def cell(results, impl, kernel):
    r = results.get((impl, kernel))
    if not r:
        return "-", None
    med, spread = stats(r["ms"])
    return "%s ±%d%%" % (fmt_ms(med), round(spread / 2)), med


def check_cell(results, impl, kernel, ref):
    r = results.get((impl, kernel))
    if not r or ref is None:
        return ""
    c = r["checks"][-1]
    if c == ref:
        return "="
    return "%.1e" % (abs(c - ref) / abs(ref))


def table(results, gpu):
    lines = []
    head = ("| kernel | C scalar | C auto-vec | C AVX2 | ISPC | Lane `fn` | Lane kernel 1T | Lane / best C | Lane / ISPC "
            "| Lane kernel all cores |")
    lines += [head, "|---" * 10 + "|"]
    for name, cpu, _, _ in KERNELS:
        cells = {i: cell(results, i, cpu) for i in CPU_IMPLS}
        best_c = min((cells[i][1] for i in ("c-scalar", "c-autovec", "c-avx2") if cells[i][1]), default=None)
        lane = cells["lane-simd-1t"][1]
        ratio = "%.2fx" % (lane / best_c) if lane and best_c else "-"
        ispc = cells["ispc"][1]
        ratio_i = "%.2fx" % (lane / ispc) if lane and ispc else "-"
        lines.append("| %s | %s | %s | %s | %s | %s | %s | **%s** | **%s** | %s |" % (
            name, cells["c-scalar"][0], cells["c-autovec"][0], cells["c-avx2"][0], cells["ispc"][0] or "-",
            cells["lane-scalar"][0], cells["lane-simd-1t"][0], ratio, ratio_i, cells["lane-simd-mt"][0]))
    lines.append("")
    lines.append("Milliseconds, median ± half the 10-90% spread. **Lane / best C** is the Lane kernel on one thread "
                 "over the fastest C column, **Lane / ISPC** over ISPC (bench/ispc/kernels.ispc, avx2-i32x8, one "
                 "thread): below 1 is faster.")
    if gpu:
        lines += ["", "| kernel | GLSL | Lane | Lane / GLSL |", "|---|---|---|---|"]
        for name, _, g, _ in KERNELS:
            gl, gm = cell(results, "glsl-gpu", g)
            la, lm = cell(results, "lane-gpu", g)
            ratio = "%.2fx" % (lm / gm) if lm and gm else "-"
            lines.append("| %s | %s | %s | **%s** |" % (name, gl, la, ratio))
        lines.append("")
        lines.append("Milliseconds of GPU time (timestamps around the dispatch), median ± half the 10-90% spread.")
    return lines


def checks(results, gpu):
    lines = ["| kernel | reference (C scalar) | " + " | ".join(CPU_IMPLS[1:] + (GPU_IMPLS if gpu else [])) + " |",
             "|---" * (2 + len(CPU_IMPLS) - 1 + (len(GPU_IMPLS) if gpu else 0)) + "|"]
    bad = []
    for name, cpu, g, _ in KERNELS:
        ref = results.get(("c-scalar", cpu), {"checks": [None]})["checks"][-1]
        row = [name, "%.9g" % ref if ref is not None else "-"]
        for impl in CPU_IMPLS[1:]:
            c = check_cell(results, impl, cpu, ref)
            row.append(c)
            # (ISPC fuses multiply-adds by its own rules: within 1e-4, as a comparison, not a reference)
            if c not in ("", "=") and (impl != "ispc" or float(c) > 1e-4):
                bad.append("%s %s" % (impl, name))
        if gpu:
            for impl in GPU_IMPLS:
                c = check_cell(results, impl, g, ref)
                row.append(c)
                if c not in ("", "=") and float(c) > 1e-3:
                    bad.append("%s %s" % (impl, name))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("Each implementation's checksum (the f64 sum of its output) against C scalar's: `=` is the same "
                 "value, else the relative difference. The CPU must match exactly (ISPC, which fuses multiply-adds by its "
                 "own rules, within 1e-4); the GPU within 1e-3 (its sqrt, "
                 "division and, for GLSL, fused multiply-adds round differently).")
    return lines, bad


def lines_of(paths):
    return sum(open(p, encoding="utf-8").read().count("\n") for p in paths)


def wall(cmd, env=None, runs=3):
    """The fastest of `runs` runs of cmd, in ms (and the last run's stderr)."""
    best, err = None, ""
    for _ in range(runs):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        ms = (time.perf_counter() - t0) * 1000
        if r.returncode != 0:
            sys.exit("failed: %s\n%s%s" % (" ".join(cmd), r.stdout, r.stderr))
        best = ms if best is None or ms < best else best
        err = r.stderr
    return best, err


def lane_phases(project):
    """lane build with LANE_TIME: the run with the fastest total, phase by phase."""
    env = dict(os.environ, LANE_TIME="1", LANE_STD=os.path.join(ROOT, "std"))
    best = None
    for _ in range(3):
        r = subprocess.run([LANEC, "build", "--rebuild", project], capture_output=True, text=True, env=env)
        if r.returncode != 0:
            sys.exit("failed: lane build %s\n%s%s" % (project, r.stdout, r.stderr))
        line = next(l for l in r.stderr.splitlines() if l.startswith("T "))
        f = line.split()
        ph = {f[i]: float(f[i + 1]) for i in range(1, len(f) - 1, 2)}
        if best is None or ph["total"] < best["total"]:
            best = ph
    return best


def compile_times(gpu):
    lines = []
    corpus = os.path.join(OUT, "corpus")
    head = "| program | lines | front end | x86 code | object | link | SPIR-V | total | lines/s (total) |"
    lines += ["Lane, an optimized lane.exe, `lane build` (x86 executable with its PDB, and every kernel's SPIR-V); "
              "milliseconds, the fastest of three:", "", head, "|---" * 9 + "|"]
    for name, project in (("bench", os.path.join(BENCH, "lane")),
                          ("corpus (%d copies)" % CORPUS_COPIES, os.path.join(corpus, "lane"))):
        ph = lane_phases(project)
        lines.append("| %s | %d | %.1f | %.1f | %.1f | %.1f | %.1f | **%.1f** | %.0f |" % (
            name, ph["lines"], ph["front"], ph["codegen"], ph["object"], ph["link"], ph["spirv"], ph["total"],
            ph["lines"] / (ph["total"] / 1000.0)))
    lines += ["", "Front end: parse, check, lower to IR (std included in the lines). Link: lld-link, a process.", "",
              "| program | lines | clang-cl -O2 | clang-cl -O0 | lines/s (-O2) |", "|---|---|---|---|---|"]
    cdir = os.path.join(BENCH, "c")
    common = ["/nologo", "/std:c11", "/arch:AVX2", "/clang:-ffp-contract=on", "/clang:-mfma", "/c", "/Fo" + os.path.join(OUT, "ct") + "\\"]
    os.makedirs(os.path.join(OUT, "ct"), exist_ok=True)
    for name, files in (("bench (plain.c, avx2.c, main.c)", [os.path.join(cdir, f) for f in ("plain.c", "avx2.c", "main.c")]),
                        ("corpus (%d copies)" % CORPUS_COPIES, sorted(glob.glob(os.path.join(corpus, "c", "*.c"))))):
        src = [os.path.join(cdir, "plain.c") if os.path.basename(f).startswith("plain") and "corpus" in f else f for f in files]
        n = lines_of(src)
        pre = ["/DPREFIX=x_"] if "corpus" not in name else []   # (the corpus's files define it)
        o2, _ = wall([CC] + common + ["/O2"] + pre + files)
        o0, _ = wall([CC] + common + ["/Od"] + pre + files)
        lines.append("| %s | %d | **%.1f** | %.1f | %.0f |" % (name, n, o2, o0, n / (o2 / 1000.0)))
    if ISPC:   # ISPC on the same 12 kernels (Lane's are kernels.lane's kernels and spmd fns)
        src = os.path.join(BENCH, "ispc", "kernels.ispc")
        n = lines_of([src])
        best, _ = wall([ISPC, src, "-O2", "--target=avx2-i32x8", "-o", os.path.join(OUT, "ct", "k.obj")])
        lines += ["", "| program | lines | ISPC -O2 (avx2-i32x8) | lines/s |", "|---|---|---|---|",
                  "| bench kernels (kernels.ispc) | %d | **%.1f** | %.0f |" % (n, best, n / (best / 1000.0))]
    if gpu:
        glsl = os.path.join(SDK, "Bin", "glslangValidator.exe")
        lines += ["", "| program | lines | glslangValidator (a process a shader) | lines/s |", "|---|---|---|---|"]
        for name, d in (("bench (12 shaders)", os.path.join(BENCH, "glsl")),
                        ("corpus (%d copies)" % CORPUS_COPIES, os.path.join(corpus, "glsl"))):
            comps = sorted(glob.glob(os.path.join(d, "*.comp")))
            n = lines_of(comps)
            best = None
            for _ in range(3):
                t0 = time.perf_counter()
                for f in comps:
                    sh([glsl, "--target-env", "vulkan1.3", "-V", f, "-o", os.path.join(OUT, "ct", "t.spv")])
                ms = (time.perf_counter() - t0) * 1000
                best = ms if best is None or ms < best else best
            lines.append("| %s | %d | **%.1f** | %.0f |" % (name, n, best, n / (best / 1000.0)))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--no-gpu", action="store_true")
    args = ap.parse_args()
    gpu = not args.no_gpu and bool(SDK) and subprocess.run([LANE, "gpu"], capture_output=True).returncode == 0
    print("building...", flush=True)
    build(gpu)
    results = {}
    gpu_name = ""
    for r in range(args.rounds):
        print("round %d of %d: C" % (r + 1, args.rounds), flush=True)
        collect([os.path.join(OUT, "bench_c.exe")], results)
        print("round %d of %d: Lane" % (r + 1, args.rounds), flush=True)
        collect([os.path.join(BENCH, "lane", "lane-out", "bench", "bench.exe")], results)
        if gpu:
            print("round %d of %d: GPU" % (r + 1, args.rounds), flush=True)
            err = collect([os.path.join(OUT, "harness.exe"), os.path.join(BENCH, "lane", "lane-out", "bench-gpu"),
                           os.path.join(OUT, "glsl")], results)
            gpu_name = next((l[5:] for l in err.splitlines() if l.startswith("GPU: ")), gpu_name)
    check_lines, bad = checks(results, gpu)
    cpu_name = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                              capture_output=True, text=True).stdout.strip()
    lane_version = sh([LANE, "version"]).strip()
    md = ["# Benchmark matrix", "",
          "Generated by `python bench/run.py` (%d rounds): %s, %s; %s; %s." % (
              args.rounds, cpu_name or platform.processor(), gpu_name or "no GPU", lane_version, platform.platform()), "",
          "## Kernels", ""]
    md += ["- **%s**: %s" % (n, d) for n, _, _, d in KERNELS]
    print("compile times...", flush=True)
    md += ["", "## Speed", ""] + table(results, gpu) + ["", "## Same results", ""] + check_lines
    md += ["", "## Compile time", ""] + compile_times(gpu)
    text = "\n".join(md) + "\n"
    with open(os.path.join(BENCH, "results.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(text)
    if bad:
        sys.exit("results differ: " + ", ".join(bad))


if __name__ == "__main__":
    main()
