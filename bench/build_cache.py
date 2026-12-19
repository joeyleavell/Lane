"""Measure full and unchanged lane builds, including process startup and shutdown."""
import argparse
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
LANE = ROOT / "bin/lane.exe"


def measure(compiler, project, hits):
    env = dict(os.environ, LANE_TIME="1", LANE_STD=str(ROOT / "std"))
    start = perf_counter()
    run = subprocess.run([compiler, "build", project], capture_output=True, text=True, env=env)
    ms = (perf_counter() - start) * 1000
    if run.returncode or run.stdout.count("(up to date)") != hits:
        raise RuntimeError(run.stdout + run.stderr)
    if hits:
        fields = next(line.split() for line in run.stderr.splitlines() if line.startswith("T "))
        for phase in ("codegen", "object", "link", "spirv"):
            if float(fields[fields.index(phase) + 1]):
                raise RuntimeError(run.stderr)
    return ms


def benchmark(project, hits, args):
    results = {"cold": [], "warm": []}
    if args.baseline:
        results["baseline"] = []
    for i in range(args.runs + 1):
        # Discard one warmup round. Cold refers to Lane's outputs, not the OS file cache.
        times = {}
        out = project / "lane-out"
        if args.baseline:
            times["baseline"] = measure(args.baseline, project, 0)
        if out.exists():
            shutil.rmtree(out)
        times["cold"] = measure(LANE, project, 0)
        times["warm"] = measure(LANE, project, hits)
        if i:
            for key in results:
                results[key].append(times[key])
    values = {k: median(v) for k, v in results.items()}
    base = values.get("baseline", values["cold"])
    print(project.name, *(f"{k} {v:.1f} ms" for k, v in values.items()),
          f"speedup {base / values['warm']:.2f}x", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--baseline", type=Path, help="pre-cache lane.exe with adjacent lane_cpu.obj")
    args = parser.parse_args()
    print(f"Median wall time over {args.runs} runs")
    with tempfile.TemporaryDirectory() as temp:
        for name, hits in [("stats", 1), ("particles", 2), ("raytracer", 2)]:
            project = Path(temp) / name
            shutil.copytree(ROOT / "examples" / name, project, ignore=shutil.ignore_patterns("lane-out"))
            benchmark(project, hits, args)
