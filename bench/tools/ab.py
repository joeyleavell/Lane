"""A/B timing of two bench.exe builds: runs them alternately and reports, per
kernel and implementation, each build's fastest run (the minimum is the least
disturbed by other work on the machine) and the ratio new / old.

    python bench/tools/ab.py OLD_EXE NEW_EXE [rounds] [filter]
    python bench/tools/ab.py --vs-c LANE_EXE C_EXE [rounds]

filter: only lines whose implementation or kernel contains it (e.g. scalar).
--vs-c: Lane against C, run alternately: lane-scalar / c-scalar, and the
Lane kernel (one thread) / the fastest C.
"""
import os
import subprocess
import sys


def runs(exe):
    out = subprocess.run([os.path.abspath(exe)], capture_output=True, text=True).stdout
    res = {}
    for line in out.splitlines():
        p = line.split()
        if len(p) < 5 or p[0] != "R":
            continue
        res[(p[1].replace("lane-", ""), p[2])] = min(float(x) for x in p[4:])
    return res


def vs_c():
    lane, c = sys.argv[2], sys.argv[3]
    rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    best = {}
    for _ in range(rounds):
        for exe in (lane, c):
            for k, v in runs(exe).items():
                best[k] = min(v, best.get(k, v))
    kernels = sorted({k[1] for k in best})
    print(f"{'kernel':<11} {'lane-scalar':>11} {'c-scalar':>9} {'ratio':>6}   {'lane-simd':>9} {'best C':>8} {'ratio':>6}")
    for k in kernels:
        ls, cs = best.get(("scalar", k)), best.get(("c-scalar", k))
        lv = best.get(("simd-1t", k))
        cb = min(v for (impl, kk), v in best.items() if kk == k and impl.startswith("c-"))
        a = f"{ls:11.2f} {cs:9.2f} {ls / cs:5.2f}x" if ls and cs else f"{'-':>11} {'-':>9} {'':>6}"
        b = f"{lv:9.2f} {cb:8.2f} {lv / cb:5.2f}x" if lv else ""
        print(f"{k:<11} {a}   {b}")


def main():
    if sys.argv[1] == "--vs-c":
        return vs_c()
    old, new = sys.argv[1], sys.argv[2]
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    flt = sys.argv[4] if len(sys.argv) > 4 else ""
    best = {"old": {}, "new": {}}
    for _ in range(rounds):
        for tag, exe in (("old", old), ("new", new)):
            for k, v in runs(exe).items():
                best[tag][k] = min(v, best[tag].get(k, v))
    for k in sorted(best["new"]):
        if flt and flt not in k[0] and flt not in k[1]:
            continue
        o, n = best["old"].get(k), best["new"][k]
        if o:
            print(f"{k[1]:<11} {k[0]:<10} old {o:8.2f}  new {n:8.2f}  {n / o:5.2f}x")


if __name__ == "__main__":
    main()
