"""Builds executables through the LLVM backend (lane build --backend llvm) and checks
that each prints exactly what `lane run` prints and exits with the same code, as
test.bat's exe_check does for the x86 backend. The projects are rebuilt with the x86
backend afterwards, so their lane-out holds what test.bat expects.

    python tests/llvm_exe.py [project dir ...]
"""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANE = os.path.join(ROOT, "bin", "lane.exe")
DEFAULT = ["tests/exe/features", "tests/exe/bounds", "tests/exe/many_failures", "tests/exe/strings", "tests/exe/ffi",
           "tests/exe/lang", "tests/exe/calls", "examples/stats"]


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, **kw)


def check(project):
    p = os.path.join(ROOT, project)
    name = os.path.basename(os.path.normpath(p))
    b = run([LANE, "build", "--backend", "llvm", p])
    if b.returncode != 0:
        return False, "lane build --backend llvm failed:\n" + (b.stdout + b.stderr).decode(errors="replace")[-3000:]
    exe = os.path.join(p, "lane-out", name, name + ".exe")
    try:
        native = run([exe], stdin=subprocess.DEVNULL, timeout=60)
    except subprocess.TimeoutExpired:
        run([LANE, "build", "--rebuild", p])
        return False, "the executable did not finish in 60 s"
    interp = run([LANE, "run", p], stdin=subprocess.DEVNULL)
    run([LANE, "build", "--rebuild", p])   # back to the x86 backend's executable
    a = native.stdout + native.stderr
    i = interp.stdout + interp.stderr
    if a != i:
        al, il = a.decode(errors="replace").splitlines(), i.decode(errors="replace").splitlines()
        for k in range(max(len(al), len(il))):
            x = al[k] if k < len(al) else "<end>"
            y = il[k] if k < len(il) else "<end>"
            if x != y:
                return False, "output differs at line %d:\n  llvm: %s\n  lane run: %s" % (k + 1, x, y)
    if native.returncode != interp.returncode:
        return False, "exit code %d, lane run %d" % (native.returncode, interp.returncode)
    return True, "exit code %d" % native.returncode


def main():
    projects = sys.argv[1:] or DEFAULT
    failed = 0
    for pr in projects:
        ok, msg = check(pr)
        print("%s %s: %s" % ("ok  " if ok else "FAIL", pr, msg), flush=True)
        failed += not ok
    print("%d of %d match lane run" % (len(projects) - failed, len(projects)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
