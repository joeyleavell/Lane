"""Where a Lane benchmark kernel spends its time, by Lane line and by instruction.

    python bench/tools/profile.py <kernel> [top]

Runs bench/lane's executable as `bench.exe profile <kernel>` under
bench/tools/sample.exe (built here if missing), then names each sampled
address with llvm-symbolizer (the PDB has Lane's lines).
"""
import collections, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LLVM = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "LLVM", "bin")
EXE = os.path.join(ROOT, "bench", "lane", "lane-out", "bench", "bench.exe")
OUT = os.path.join(ROOT, "bench", "out")
SAMPLE = os.path.join(OUT, "sample.exe")

def main():
    kernel = sys.argv[1]
    top = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(SAMPLE):
        subprocess.run([os.path.join(LLVM, "clang-cl.exe"), "/nologo", "/O2", os.path.join(ROOT, "bench", "tools", "sample.c"),
                        "/Fo" + os.path.join(OUT, "sample.obj"), "/Fe" + SAMPLE], check=True)
    r = subprocess.run([SAMPLE, EXE, "profile", kernel], capture_output=True, text=True, check=True)
    hits = [(int(a, 16), int(c)) for a, c in (l.split() for l in r.stdout.splitlines() if l.strip())]
    total = sum(c for _, c in hits)
    base = 0x140000000
    sym = subprocess.run([os.path.join(LLVM, "llvm-symbolizer.exe"), "--obj=" + EXE, "--no-inlines"],
                         input="\n".join(hex(base + a) for a, _ in hits), capture_output=True, text=True).stdout
    blocks = [b.splitlines() for b in sym.strip().split("\n\n")]
    by_line = collections.Counter()
    by_fn = collections.Counter()
    for (a, c), b in zip(hits, blocks):
        fn = b[0] if b else "?"
        loc = b[1] if len(b) > 1 else "?"
        loc = loc.replace(ROOT + "\\", "")
        by_line[(fn, loc)] += c
        by_fn[fn] += c
    print("%d samples (%s)" % (total, r.stderr.strip()))
    print("\nby function:")
    for fn, c in by_fn.most_common(10):
        print("  %5.1f%%  %s" % (100.0 * c / total, fn))
    print("\nby line:")
    for (fn, loc), c in by_line.most_common(top):
        print("  %5.1f%%  %-28s %s" % (100.0 * c / total, fn, loc))
    print("\nby address:")
    for a, c in hits[:top]:
        print("  %5.1f%%  0x%x" % (100.0 * c / total, base + a))

if __name__ == "__main__":
    main()
