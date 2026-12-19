"""The benchmark matrix: Lane against C on x86 and against GLSL on the GPU.

    python bench/run.py [--rounds N] [--no-gpu] [--build-only] [--laneengine DIR]

Builds every implementation, runs them, checks that they computed the same
results, and writes bench/results.md (runtime p50/p99) and bench/build_results.md
(separate compile-time matrix).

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
glslangValidator on the GLSL. Median (min-max) of three runs each.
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


def pct(s, p):
    idx = int(round(p * (len(s) - 1)))
    return s[max(0, min(len(s) - 1, idx))]


def stats(ms):
    s = sorted(ms)
    return s[0], statistics.median(s), pct(s, 0.90), pct(s, 0.99)


def fmt_ms(v):
    return "%.3f" % v if v < 1 else "%.2f" % v if v < 10 else "%.1f" % v


def cell(results, impl, kernel):
    r = results.get((impl, kernel))
    if not r:
        return "-", None, None
    _, p50, _, p99 = stats(r["ms"])
    return "%s / %s" % (fmt_ms(p50), fmt_ms(p99)), p50, p99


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
    head = ("| kernel | C scalar | C auto-vec | C AVX2 | ISPC | Lane `fn` | Lane 1T | Lane MT "
            "| p50 L/C | p99 L/C | p50 L/ISPC | p99 L/ISPC |")
    lines += [head, "|---" * 12 + "|"]
    for name, cpu, _, _ in KERNELS:
        cells = {i: cell(results, i, cpu) for i in CPU_IMPLS}
        c50 = min((cells[i][1] for i in ("c-scalar", "c-autovec", "c-avx2") if cells[i][1]), default=None)
        c99 = min((cells[i][2] for i in ("c-scalar", "c-autovec", "c-avx2") if cells[i][2]), default=None)
        l50, l99 = cells["lane-simd-1t"][1], cells["lane-simd-1t"][2]
        i50, i99 = cells["ispc"][1], cells["ispc"][2]
        r50c = "%.2fx" % (l50 / c50) if l50 and c50 else "-"
        r99c = "%.2fx" % (l99 / c99) if l99 and c99 else "-"
        r50i = "%.2fx" % (l50 / i50) if l50 and i50 else "-"
        r99i = "%.2fx" % (l99 / i99) if l99 and i99 else "-"
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | **%s** | %s | **%s** | %s |" % (
            name, cells["c-scalar"][0], cells["c-autovec"][0], cells["c-avx2"][0], cells["ispc"][0],
            cells["lane-scalar"][0], cells["lane-simd-1t"][0], cells["lane-simd-mt"][0],
            r50c, r99c, r50i, r99i))
    lines.append("")
    lines.append("Milliseconds as `p50 / p99` across all runs (below 1x is faster). **L/C** is Lane kernel 1T over the "
                 "fastest C column; **L/ISPC** over ISPC (`avx2-i32x8`, 1T).")
    lines += ["", "### Distribution detail (`min / p50 / p90 / p99`, ms)", "",
              "| kernel | Lane 1T | Best C | ISPC | Scalar Lane / C (`p50`) |", "|---|---|---|---|---|"]
    for name, cpu, _, _ in KERNELS:
        def fmt4(im):
            r = results.get((im, cpu))
            if not r:
                return "-"
            mn, p50, p90, p99 = stats(r["ms"])
            return "%s / %s / %s / %s" % (fmt_ms(mn), fmt_ms(p50), fmt_ms(p90), fmt_ms(p99))
        c_im = min((i for i in ("c-scalar", "c-autovec", "c-avx2") if (i, cpu) in results),
                   key=lambda i: stats(results[(i, cpu)]["ms"])[1], default=None)
        bc = "%s (%s)" % (fmt4(c_im), c_im[2:]) if c_im else "-"
        ls = results.get(("lane-scalar", cpu))
        cs = results.get(("c-scalar", cpu))
        sr = "%.2fx" % (stats(ls["ms"])[1] / stats(cs["ms"])[1]) if ls and cs else "-"
        lines.append("| %s | %s | %s | %s | %s |" % (name, fmt4("lane-simd-1t"), bc, fmt4("ispc"), sr))
    if gpu:
        lines += ["", "| kernel | GLSL (`p50 / p99`) | Lane (`p50 / p99`) | p50 L/GLSL | p99 L/GLSL |", "|---|---|---|---|---|"]
        for name, _, g, _ in KERNELS:
            gl, g50, g99 = cell(results, "glsl-gpu", g)
            la, l50, l99 = cell(results, "lane-gpu", g)
            r50 = "%.2fx" % (l50 / g50) if l50 and g50 else "-"
            r99 = "%.2fx" % (l99 / g99) if l99 and g99 else "-"
            lines.append("| %s | %s | %s | **%s** | %s |" % (name, gl, la, r50, r99))
        lines.append("")
        lines.append("Milliseconds of GPU time (timestamps around the dispatch) as `p50 / p99`.")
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


def wall_runs(cmd, env=None, runs=3):
    """Run cmd `runs` times; return (list of ms, last stderr)."""
    ms_list, err = [], ""
    for _ in range(runs):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        ms = (time.perf_counter() - t0) * 1000
        if r.returncode != 0:
            sys.exit("failed: %s\n%s%s" % (" ".join(cmd), r.stdout, r.stderr))
        ms_list.append(ms)
        err = r.stderr
    return ms_list, err


def lane_phases(project, extra_args=None, extra_env=None, runs=3, with_time=True):
    """lane build: median phase breakdown (when with_time=True), wall times, and per-target times over `runs` runs."""
    env = dict(os.environ, LANE_STD=os.path.join(ROOT, "std"))
    if with_time:
        env["LANE_TIME"] = "1"
    else:
        env.pop("LANE_TIME", None)
    if extra_env:
        env.update(extra_env)
    phs, walls, per_tgt = [], [], {}
    cmd = [LANEC, "build", "--rebuild"] + (extra_args or []) + [project]
    for _ in range(runs):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        walls.append((time.perf_counter() - t0) * 1000)
        if r.returncode != 0:
            sys.exit("failed: %s\n%s%s" % (" ".join(cmd), r.stdout, r.stderr))
        line = next((l for l in r.stderr.splitlines() if l.startswith("T ")), None)
        if line:
            f = line.split()
            phs.append({f[i]: float(f[i + 1]) for i in range(1, len(f) - 1, 2)})
        for out_line in r.stdout.splitlines():
            if " -> " in out_line and "(avx2, " in out_line:
                nm = out_line.split(" -> ")[0].strip()
                ms = float(out_line.split("(avx2, ")[1].split(" ms")[0])
                per_tgt.setdefault(nm, []).append(ms)
    med = {k: statistics.median([p[k] for p in phs]) for k in phs[0]} if phs else {}
    tots = [p["total"] for p in phs] if phs else walls
    return med, tots, walls, per_tgt


def compile_times(gpu, laneengine=None):
    lines = []
    corpus = os.path.join(OUT, "corpus")
    head = "| program | lines | front | x86 code | object | link | SPIR-V | total p50 (min-max) | lines/s |"
    lines += ["Lane, an optimized `lane.exe`, `lane build --rebuild` (x86 executable + PDB + SPIR-V); "
              "milliseconds, median (`min-max`) of 3 runs:", "", head, "|---" * 9 + "|"]
    lane_cases = [
        ("bench (exe + SPIR-V)", os.path.join(BENCH, "lane"), [], {"LANE_BUILD_SERIAL": "1"}, False),
        ("bench (exe only)", os.path.join(BENCH, "lane"), ["--target", "bench"], {"LANE_BUILD_SERIAL": "1"}, False),
        ("corpus (%d copies)" % CORPUS_COPIES, os.path.join(corpus, "lane"), [], {"LANE_BUILD_SERIAL": "1"}, False),
    ]
    if laneengine and os.path.isfile(os.path.join(laneengine, "project.lane")):
        lane_cases.append(("LaneEngine (serial)", laneengine, [], {"LANE_BUILD_SERIAL": "1"}, False))
        lane_cases.append(("LaneEngine (parallel wall)", laneengine, [], {}, True))
    le_tgts = {}
    last_lines = 0
    for name, project, extra_args, extra_env, use_wall in lane_cases:
        ph, tots, walls, tgts = lane_phases(project, extra_args, extra_env, with_time=not use_wall)
        if name == "LaneEngine (serial)":
            le_tgts = tgts
        vals = walls if use_wall else tots
        p50 = statistics.median(vals)
        nlines = int(ph.get("lines", 0)) or last_lines
        last_lines = nlines
        lps = nlines / (p50 / 1000.0) if p50 else 0
        if use_wall:
            lines.append("| %s | %d | - | - | - | - | - | **%.1f** (%.1f-%.1f) | %.0f |" % (
                name, nlines, p50, min(vals), max(vals), lps))
        else:
            lines.append("| %s | %d | %.1f | %.1f | %.1f | %.1f | %.1f | **%.1f** (%.1f-%.1f) | %.0f |" % (
                name, nlines, ph["front"], ph["codegen"], ph["object"], ph["link"], ph["spirv"],
                p50, min(vals), max(vals), lps))
    lines += ["", "Front end: parse, check, lower to IR (std included in the lines). Link: lld-link, a process."]
    if le_tgts:
        lines += ["", "### LaneEngine per-target (`LANE_BUILD_SERIAL=1`, 3 runs)", "",
                  "| target | p50 ms | min-max ms |", "|---|---|---|"]
        for nm, ms in le_tgts.items():
            lines.append("| %s | %.1f | %.1f-%.1f |" % (nm, statistics.median(ms), min(ms), max(ms)))
    lines += ["", "| program | lines | clang-cl -O2 p50 (min-max) | clang-cl -O0 p50 (min-max) | lines/s (-O2) |",
              "|---|---|---|---|---|"]
    cdir = os.path.join(BENCH, "c")
    common = ["/nologo", "/std:c11", "/arch:AVX2", "/clang:-ffp-contract=on", "/clang:-mfma", "/c", "/Fo" + os.path.join(OUT, "ct") + "\\"]
    os.makedirs(os.path.join(OUT, "ct"), exist_ok=True)
    for name, files in (("bench (plain.c, avx2.c, main.c)", [os.path.join(cdir, f) for f in ("plain.c", "avx2.c", "main.c")]),
                        ("corpus (%d copies)" % CORPUS_COPIES, sorted(glob.glob(os.path.join(corpus, "c", "*.c"))))):
        src = [os.path.join(cdir, "plain.c") if os.path.basename(f).startswith("plain") and "corpus" in f else f for f in files]
        n = lines_of(src)
        pre = ["/DPREFIX=x_"] if "corpus" not in name else []   # (the corpus's files define it)
        o2_list, _ = wall_runs([CC] + common + ["/O2"] + pre + files)
        o0_list, _ = wall_runs([CC] + common + ["/Od"] + pre + files)
        o2 = statistics.median(o2_list)
        o0 = statistics.median(o0_list)
        lines.append("| %s | %d | **%.1f** (%.1f-%.1f) | %.1f (%.1f-%.1f) | %.0f |" % (
            name, n, o2, min(o2_list), max(o2_list), o0, min(o0_list), max(o0_list), n / (o2 / 1000.0)))
    if ISPC:   # ISPC on the same 12 kernels (Lane's are kernels.lane's kernels and spmd fns)
        src = os.path.join(BENCH, "ispc", "kernels.ispc")
        n = lines_of([src])
        ws, _ = wall_runs([ISPC, src, "-O2", "--target=avx2-i32x8", "-o", os.path.join(OUT, "ct", "k.obj")])
        p50 = statistics.median(ws)
        lines += ["", "| program | lines | ISPC -O2 (avx2-i32x8) p50 (min-max) | lines/s |", "|---|---|---|---|",
                  "| bench kernels (kernels.ispc) | %d | **%.1f** (%.1f-%.1f) | %.0f |" % (
                      n, p50, min(ws), max(ws), n / (p50 / 1000.0))]
    if gpu:
        glsl = os.path.join(SDK, "Bin", "glslangValidator.exe")
        lines += ["", "| program | lines | glslangValidator p50 (min-max) | lines/s |", "|---|---|---|---|"]
        for name, d in (("bench (12 shaders)", os.path.join(BENCH, "glsl")),
                        ("corpus (%d copies)" % CORPUS_COPIES, os.path.join(corpus, "glsl"))):
            comps = sorted(glob.glob(os.path.join(d, "*.comp")))
            n = lines_of(comps)
            ws = []
            for _ in range(3):
                t0 = time.perf_counter()
                for f in comps:
                    sh([glsl, "--target-env", "vulkan1.3", "-V", f, "-o", os.path.join(OUT, "ct", "t.spv")])
                ws.append((time.perf_counter() - t0) * 1000)
            p50 = statistics.median(ws)
            lines.append("| %s | %d | **%.1f** (%.1f-%.1f) | %.0f |" % (name, n, p50, min(ws), max(ws), n / (p50 / 1000.0)))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--laneengine", default="", help="Optional path to LaneEngine project for real-world build timing")
    args = ap.parse_args()
    gpu = not args.no_gpu and bool(SDK) and subprocess.run([LANE, "gpu"], capture_output=True).returncode == 0
    le_dir = args.laneengine
    if not le_dir:
        cand = os.path.join(os.path.dirname(ROOT), "LaneEngine")
        if os.path.isfile(os.path.join(cand, "project.lane")):
            le_dir = cand
    print("building...", flush=True)
    build(gpu)
    cpu_name = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                              capture_output=True, text=True).stdout.strip()
    lane_version = sh([LANE, "version"]).strip()
    print("compile times...", flush=True)
    ct_lines = compile_times(gpu, le_dir or None)
    build_md = ["# Build-time matrix", "",
                "Generated by `python bench/run.py`: %s; %s; %s." % (
                    cpu_name or platform.processor(), lane_version, platform.platform()), ""] + ct_lines
    build_text = "\n".join(build_md) + "\n"
    with open(os.path.join(BENCH, "build_results.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(build_text)
    if args.build_only:
        print(build_text)
        return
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
    md = ["# Benchmark matrix", "",
          "Generated by `python bench/run.py` (%d rounds, %d samples/cell): %s, %s; %s; %s." % (
              args.rounds, args.rounds * 10, cpu_name or platform.processor(), gpu_name or "no GPU",
              lane_version, platform.platform()), "",
          "## Kernels", ""]
    md += ["- **%s**: %s" % (n, d) for n, _, _, d in KERNELS]
    md += ["", "## Speed", ""] + table(results, gpu) + ["", "## Same results", ""] + check_lines
    md += ["", "## Compile time", "", "Also written standalone to [build_results.md](build_results.md).", ""] + ct_lines
    text = "\n".join(md) + "\n"
    with open(os.path.join(BENCH, "results.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(text)
    if bad:
        sys.exit("results differ: " + ", ".join(bad))


if __name__ == "__main__":
    main()
