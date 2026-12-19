"""Run with python tests/build_cache.py after build.bat."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def test_cache(p):
    def source(name, text):
        path = p / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def build(*hits, flags=(), fail=False, **env):
        result = subprocess.run([compiler, "build", p, *flags], text=True, capture_output=True,
                                env=dict(os.environ, LANE_STD=str(ROOT / "std"), **env))
        assert (result.returncode != 0) == fail, result.stdout + result.stderr
        actual = {line.split()[0] for line in result.stdout.splitlines() if line.endswith("(up to date)")}
        assert actual == set(hits), (hits, result.stdout, result.stderr)
        if "app" in hits:
            assert f"app -> {exe}  (up to date)" in result.stdout, result.stdout
        if "gpu" in hits:
            assert f"gpu -> {out / 'gpu'}  (up to date)" in result.stdout, result.stdout

    compiler = p / "lane.exe"
    runtime = p / "lane_cpu.obj"
    for f in (compiler, runtime):
        shutil.copyfile(ROOT / "bin" / f.name, f)
    source("project.lane", """import std.build;
pub const project = build.Project{
    name = "cache",
    outputs = [build.exe("app", "app"), build.spirv("gpu", "shader")],
    cpu_targets = [build.avx2],
    gpu_lane_count = 32,
};
""")
    source("app/main.lane", "import middle;\npub fn main() -> i32 { return middle.value(); }\n")
    source("middle/m.lane", "import leaf;\npub fn value() -> i32 { return leaf.value(); }\n")
    leaf = source("leaf/l.lane", "pub fn value() -> i32 { return 1; }\n")
    source("shader/k.lane", "pub kernel k() grid(1) group(64) {}\n")
    out = p / "lane-out"
    exe = out / "app/app.exe"
    listed = subprocess.check_output([compiler, "build", "--list-targets", p], text=True,
                                     env=dict(os.environ, LANE_STD=str(ROOT / "std")))
    assert listed.splitlines() == ["exe\tapp", "spirv\tgpu"]
    assert not exe.exists() and not (out / "gpu").exists()
    build(flags=["--target", "missing"], fail=True)
    build(flags=["--target"], fail=True)
    build(flags=["--startup", "--target", "gpu"], fail=True)
    build(flags=["--target", "gpu"])
    assert (out / "gpu/k.spv").exists() and not exe.exists()
    build(flags=["--startup"])
    build("app", flags=["--target", "app"])
    build("app", "gpu")
    files = {f: f.stat().st_mtime_ns for f in out.rglob("*") if f.is_file()}
    leaf.touch()
    build("app", "gpu")
    assert all(f.stat().st_mtime_ns == t for f, t in files.items())
    old = leaf.stat()
    leaf.write_text(leaf.read_text().replace("1;", "2;"))
    os.utime(leaf, ns=(old.st_atime_ns, old.st_mtime_ns))
    build("gpu")
    assert subprocess.run([exe]).returncode == 2
    extra = source("leaf/new.lane", "pub const extra = 7;\n")
    build("gpu")
    extra.unlink()
    build("gpu")
    with compiler.open("ab") as f:
        f.write(b"changed compiler")
    build()
    build("app", "gpu")
    build("gpu", flags=["--debug"])
    build("app", "gpu", flags=["--debug"])
    build("gpu")
    build("app", LANE_GPU_MASKED="1")
    build("app")
    (out / "gpu/k.json").unlink()
    build("app")
    (out / "gpu/k.spv").write_bytes(b"bad")
    build("app")
    exe.with_suffix(".pdb").unlink()
    build("gpu")
    (out / "app/.lane-cache").write_bytes(b"bad")
    build("gpu")
    build(flags=["--rebuild"])
    build("app", "gpu")
    runtime.rename(p / "missing.obj")
    build("gpu", fail=True)
    (p / "missing.obj").rename(runtime)
    build("gpu")
    build("app", "gpu")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        test_cache(Path(temp))
    print("build cache tests passed")
