"""Untested-territory holdout benchmark suite (C vs ISPC vs Lane).

    python bench/holdout/run.py [--rounds N]

Measures how well Lane's x86-64 AVX2 backend generalizes to workloads it was
never tuned against (non-power-of-two strides, grid(2) stencils, divergent
multi-block BVH traversal with local arrays, nested spmd noise, 48-byte AoS
skinning, pure f64 RK4 ODEs, and atomic histograms). Reports p50 / p99 and
min / p50 / p90 / p99, verifies exact checksums, and writes bench/holdout/results.md.
"""

import argparse
import os
import platform
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
ROOT = os.path.dirname(BENCH)
OUT = os.path.join(HERE, "out")
LANE = os.path.join(ROOT, "bin", "lane.exe")
CC = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "LLVM", "bin", "clang-cl.exe")

KERNELS = [
    ("matmul_npot", "500x500 runtime-stride matmul (`grid(1)` + `foreach`, non-power-of-two stride)"),
    ("gauss_5x5",   "1024x1024 5x5 Gaussian stencil (`grid(1)` + `foreach`, 25 taps, clamped edges)"),
    ("bvh_walk",    "131K rays over 63-node binary BVH (divergent multi-block `while`, `[8]u32` local stack)"),
    ("fbm_noise",   "512x512 6-octave 2-D value-noise FBM (`grid(2)`, nested `spmd fn`, `floor`, integer hash)"),
    ("skinning",    "524K 48-byte AoS vertices, 2-bone 4x4 matrix skinning + normal normalization"),
    ("rk4_f64",     "65K nonlinear Duffing oscillators x 64 RK4 steps (pure `f64` AVX2, MXCSR)"),
    ("histogram",   "4M u32 inputs into 256 bins (`atomic_add` scatter)"),
]
IMPLS = ["c-scalar", "c-autovec", "ispc", "lane-scalar", "lane-simd-1t", "lane-simd-mt"]


def find_ispc():
    if os.environ.get("ISPC"):
        return os.environ["ISPC"]
    for base in (os.path.join(BENCH, "out", "ispc"), r"C:\Development\Lane\bench\out\ispc"):
        if os.path.isdir(base):
            for r, _, files in os.walk(base):
                if "ispc.exe" in files:
                    return os.path.join(r, "ispc.exe")
    return None


ISPC = find_ispc()


def sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        sys.exit("failed: %s\n%s%s" % (" ".join(cmd), r.stdout, r.stderr))
    return r.stdout


def build():
    os.makedirs(OUT, exist_ok=True)
    common = ["/nologo", "/std:c11", "/O2", "/arch:AVX2", "/clang:-ffp-contract=on", "/clang:-mfma", "/c"]
    c = os.path.join(HERE, "c")
    sh([CC] + common + ["/clang:-fno-vectorize", "/clang:-fno-slp-vectorize", "/DPREFIX=scalar_",
                        os.path.join(c, "plain.c"), "/Fo" + os.path.join(OUT, "scalar.obj")])
    sh([CC] + common + ["/DPREFIX=autovec_", os.path.join(c, "plain.c"), "/Fo" + os.path.join(OUT, "autovec.obj")])
    objs = ["main.obj", "scalar.obj", "autovec.obj"]
    have = []
    if ISPC:
        sh([ISPC, os.path.join(HERE, "ispc", "holdout.ispc"), "-O2", "--target=avx2-i32x8", "--opt=disable-assertions",
            "-o", os.path.join(OUT, "ispc.obj")])
        objs.append("ispc.obj")
        have = ["/DHAVE_ISPC"]
    sh([CC] + common + have + [os.path.join(c, "main.c"), "/Fo" + os.path.join(OUT, "main.obj")])
    sh([CC, "/nologo"] + [os.path.join(OUT, o) for o in objs] + ["/Fe" + os.path.join(OUT, "holdout_c.exe")])
    env = dict(os.environ, LANE_STD=os.path.join(ROOT, "std"))
    sh([LANE, "build", "--rebuild", os.path.join(HERE, "lane")], env=env)


def collect(cmd, results):
    out = sh(cmd)
    for line in out.splitlines():
        f = line.split()
        if len(f) < 5 or f[0] != "R":
            continue
        impl, k, chk = f[1], f[2], float(f[3])
        ms = [float(x) for x in f[4:]]
        e = results.setdefault((impl, k), {"ms": [], "checks": []})
        e["ms"] += ms
        e["checks"].append(chk)


def pct(s, p):
    idx = int(round(p * (len(s) - 1)))
    return s[max(0, min(len(s) - 1, idx))]


def stats(ms):
    s = sorted(ms)
    return s[0], statistics.median(s), pct(s, 0.90), pct(s, 0.99)


def fmt(v):
    return "%.3f" % v if v < 1 else "%.2f" % v if v < 10 else "%.1f" % v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()
    print("building holdout suite...", flush=True)
    build()
    c_exe = os.path.join(OUT, "holdout_c.exe")
    l_exe = os.path.join(HERE, "lane", "lane-out", "holdout", "holdout.exe")
    results = {}
    for r in range(args.rounds):
        print("round %d of %d: C/ISPC" % (r + 1, args.rounds), flush=True)
        collect([c_exe], results)
        print("round %d of %d: Lane" % (r + 1, args.rounds), flush=True)
        collect([l_exe], results)

    cpu_name = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                              capture_output=True, text=True).stdout.strip()
    lane_ver = sh([LANE, "version"]).strip()

    md = ["# Holdout benchmark matrix (untested territory)", "",
          "Generated by `python bench/holdout/run.py` (%d rounds, %d samples/cell): %s; %s; %s." % (
              args.rounds, args.rounds * 10, cpu_name or platform.processor(), lane_ver, platform.platform()), "",
          "Workloads intentionally held out from backend tuning to test generalization and guard against overfitting.", "",
          "## Kernels", ""]
    md += ["- **%s**: %s" % (n, d) for n, d in KERNELS]

    md += ["", "## Speed (`p50 / p99`, ms)", "",
           "| kernel | C scalar | C auto-vec | ISPC | Lane `fn` | Lane 1T | Lane MT | p50 L/C | p99 L/C | p50 L/ISPC | p99 L/ISPC |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, _ in KERNELS:
        row = [name]
        p50s, p99s = {}, {}
        for im in IMPLS:
            e = results.get((im, name))
            if not e:
                row.append("-")
                continue
            _, p50, _, p99 = stats(e["ms"])
            p50s[im], p99s[im] = p50, p99
            row.append("%s / %s" % (fmt(p50), fmt(p99)))
        c50 = min((p50s[i] for i in ("c-scalar", "c-autovec") if i in p50s), default=None)
        c99 = min((p99s[i] for i in ("c-scalar", "c-autovec") if i in p99s), default=None)
        l50, l99 = p50s.get("lane-simd-1t"), p99s.get("lane-simd-1t")
        i50, i99 = p50s.get("ispc"), p99s.get("ispc")
        row.append("**%.2fx**" % (l50 / c50) if l50 and c50 else "-")
        row.append("%.2fx" % (l99 / c99) if l99 and c99 else "-")
        row.append("**%.2fx**" % (l50 / i50) if l50 and i50 else "-")
        row.append("%.2fx" % (l99 / i99) if l99 and i99 else "-")
        md.append("| " + " | ".join(row) + " |")

    md += ["", "## Distribution detail (`min / p50 / p90 / p99`, ms)", "",
           "| kernel | Lane 1T | Best C | ISPC | Scalar Lane / C (`p50`) |",
           "|---|---|---|---|---|"]
    for name, _ in KERNELS:
        def fmt4(im):
            e = results.get((im, name))
            if not e:
                return "-"
            mn, p50, p90, p99 = stats(e["ms"])
            return "%s / %s / %s / %s" % (fmt(mn), fmt(p50), fmt(p90), fmt(p99))
        c_im = min((i for i in ("c-scalar", "c-autovec") if (i, name) in results),
                   key=lambda i: stats(results[(i, name)]["ms"])[1], default=None)
        bc = "%s (%s)" % (fmt4(c_im), c_im[2:]) if c_im else "-"
        ls, cs = results.get(("lane-scalar", name)), results.get(("c-scalar", name))
        sr = "%.2fx" % (stats(ls["ms"])[1] / stats(cs["ms"])[1]) if ls and cs else "-"
        md.append("| %s | %s | %s | %s | %s |" % (name, fmt4("lane-simd-1t"), bc, fmt4("ispc"), sr))

    md += ["", "## Same results", "",
           "| kernel | reference (C scalar) | " + " | ".join(IMPLS[1:]) + " |",
           "|---" * (1 + len(IMPLS)) + "|"]
    bad = []
    for name, _ in KERNELS:
        ref = results.get(("c-scalar", name), {"checks": [None]})["checks"][-1]
        row = [name, "%.9g" % ref if ref is not None else "-"]
        for im in IMPLS[1:]:
            e = results.get((im, name))
            if not e or ref is None:
                row.append("")
                continue
            c = e["checks"][-1]
            if c == ref:
                row.append("=")
            else:
                rel = abs(c - ref) / abs(ref) if ref else abs(c - ref)
                row.append("%.1e" % rel)
                tol = 1e-4 if im == "ispc" else 0.0
                if rel > tol:
                    bad.append("%s %s (got %.9g, ref %.9g, rel %.2e)" % (im, name, c, ref, rel))
        md.append("| " + " | ".join(row) + " |")

    text = "\n".join(md) + "\n"
    with open(os.path.join(HERE, "results.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(text)
    if bad:
        sys.exit("results differ: " + ", ".join(bad))


if __name__ == "__main__":
    main()
