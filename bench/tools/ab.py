"""A/B timing of two bench.exe builds: runs them alternately and reports, per
kernel and implementation, each build's fastest run (the minimum is the least
disturbed by other work on the machine) and the ratio new / old.

    python bench/tools/ab.py OLD_EXE NEW_EXE [rounds] [filter]

filter: only lines whose implementation or kernel contains it (e.g. scalar).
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


def main():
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
