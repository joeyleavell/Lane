"""Compare incremental builds with a saved stage-one release compiler."""
import argparse
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import tempfile
from time import perf_counter
import os

ROOT = Path(__file__).resolve().parents[1]


def run(cc, project, hits, stage):
    env = dict(os.environ, LANE_STD=str(ROOT / "std"), LANE_TIME="1")
    start = perf_counter()
    r = subprocess.run([cc, "build", project], capture_output=True, text=True, env=env)
    ms = (perf_counter() - start) * 1000
    if r.returncode or r.stdout.count("(up to date)") != hits:
        raise RuntimeError(r.stdout + r.stderr)
    checked = re.search(r"modules: (\d+) reused, (\d+) checked", r.stderr)
    if stage and (not checked or (hits and int(checked[2]))):
        raise RuntimeError(r.stderr)
    return ms, float(re.search(r" front ([\d.]+)", r.stderr)[1]), checked[0] if checked else ""


def write_leaf(p, value, public):
    (p / "leaf" / "leaf.lane").write_text(
        f"fn helper() -> i32 {{ return {value}; }}\npub fn value() -> i32 {{ return helper(); }}\n"
        + ("pub fn extra() -> i32 { return 1; }\n" if public else ""))


def fixture(p):
    # Twelve independent clients of a leaf, all reachable from the executable.
    for folder in ("leaf", "app"):
        (p / folder).mkdir(parents=True)
    (p / "project.lane").write_text("""import std.build;
pub const project = build.Project{
    name = "modules", outputs = [build.exe("app", "app")],
    cpu_targets = [build.avx2], gpu_lane_count = 32,
};
""")
    write_leaf(p, 1, False)
    names = [f"client{i}" for i in range(12)]
    for name in names:
        (p / name).mkdir()
        (p / name / "client.lane").write_text(
            "import leaf;\npub fn value() -> i32 { return leaf.value(); }\n" +
            "".join(f"fn f{i}(x: i32) -> i32 {{\n    var y = x;\n"
                    + "    y = (y + 1) * 2 - x;\n" * 12 + "    return y;\n}\n" for i in range(100)))
    (p / "app/main.lane").write_text("".join(f"import {name};\n" for name in names)
                                     + "pub fn main() -> i32 { return "
                                     + " + ".join(f"{name}.value()" for name in names) + "; }\n")


def compare(name, hits, args):
    with tempfile.TemporaryDirectory() as tmp:
        projects = [Path(tmp) / str(stage) / name for stage in range(2)]
        compilers = [args.baseline, ROOT / "bin/lane.exe"]
        for stage, p in enumerate(projects):
            if name == "modules":
                fixture(p)
            else:
                shutil.copytree(ROOT / "examples" / name, p, ignore=shutil.ignore_patterns("lane-out"))
            run(compilers[stage], p, 0, stage)
        for scenario in (["warm", "private", "public"] if name == "modules" else ["warm"]):
            times = [[], []]
            for i in range(args.runs + 1):
                for stage in (i % 2, 1 - i % 2):
                    p = projects[stage]
                    if scenario == "private":
                        write_leaf(p, 2 + i % 2, False)
                    elif scenario == "public":
                        write_leaf(p, 2 + args.runs % 2, i % 2 == 0)
                    result = run(compilers[stage], p, hits if scenario == "warm" else 0, stage)
                    if i:
                        times[stage].append(result)
            a, b = [median(x[0] for x in t) for t in times]
            fa, fb = [median(x[1] for x in t) for t in times]
            print(f"{name} {scenario}: {a:.2f} -> {b:.2f} ms ({a/b:.2f}x), "
                  f"front {fa:.2f} -> {fb:.2f} ms, {times[1][-1][2]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "bin/lane-stage-one.exe")
    parser.add_argument("--runs", type=int, default=9)
    args = parser.parse_args()
    for name, hits in [("stats", 1), ("particles", 2), ("raytracer", 2), ("modules", 1)]:
        compare(name, hits, args)
