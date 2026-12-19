"""Run with python tests/module_cache.py after build.bat."""
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def test_modules(p):
    def source(name, text):
        path = p / name / "code.lane"
        path.parent.mkdir(exist_ok=True)
        path.write_text(text + "\n")

    def build(*checked, error=None, rebuild=False):
        command = [ROOT / "bin/lane.exe", "build", p]
        if rebuild:
            command.append("--rebuild")
        r = subprocess.run(command, capture_output=True, text=True,
                           env=dict(os.environ, LANE_STD=str(ROOT / "std"), LANE_CACHE_TRACE="1"))
        if error:
            assert r.returncode and error in r.stderr, r.stdout + r.stderr
            return
        assert not r.returncode, r.stdout + r.stderr
        states = {Path(path).name: state for line in r.stderr.splitlines() if line.startswith("module ")
                  for _, state, path in [line.split(" ", 2)]}
        assert states.keys() >= clients, r.stderr
        assert {name for name in clients if states[name] == "check"} == set(checked), r.stderr
        return r.stdout

    # Only app is emitted. Other clients exercise the manifest checker in
    # isolation; a second check during lowering cannot hide an invalid hit.
    clients = {"leaf", "middle", "app", "observer", "independent"}
    (p / "project.lane").write_text("""import std.build;
pub const project = build.Project{
    name = "modules", outputs = [build.exe("app", "app")],
    cpu_targets = [build.avx2], gpu_lane_count = 32,
};
""")
    leaf = "fn private_value() -> i32 { return 1; }\npub fn value() -> i32 { return private_value(); }"
    source("leaf", leaf)
    source("middle", "import leaf;\npub fn read() -> i32 { return leaf.value(); }")
    source("app", "import middle;\npub fn main() -> i32 { return middle.read(); }")
    source("observer", "import middle;\nfn observe() -> i32 { return middle.read(); }")
    source("independent", "import std.io;\nfn unrelated() { io.print(\"ok\"); }")
    build(*clients)
    assert "(up to date)" in build()
    index = p / "lane-out/.lane-modules"
    stamp = index.stat().st_mtime_ns
    build()
    assert index.stat().st_mtime_ns == stamp
    leaf = leaf.replace("1;", "2;")
    source("leaf", leaf)
    assert "(up to date)" not in build("leaf")
    assert subprocess.run([p / "lane-out/app/app.exe"]).returncode == 2
    source("leaf", leaf + "\npub fn more() -> i32 { return 4; }")
    build("leaf", "middle")
    source("leaf", leaf.replace("value() -> i32", "value() -> bool").replace("2;", "true;"))
    build(error="i32")
    source("leaf", leaf)
    build("leaf", "middle")
    source("observer", "import middle;\nfn observe() { static_assert(middle.read() == 2); }")
    build("observer")
    build()
    source("leaf", leaf.replace("2;", "3;"))
    build(error="L0228")
    build(error="L0228")
    source("leaf", leaf)
    build()
    source("observer", "fn broken() -> i32 { return false; }")
    build(error="i32")
    source("observer", "fn fixed() -> i32 { return 0; }")
    build("observer")
    source("middle", "pub fn get(comptime n: i32) -> i32 { return n; }\npub fn read() -> i32 { return 2; }")
    source("observer", "import middle;\nfn observe() -> i32 { return middle.get(1); }")
    build("middle", "app", "observer")
    build()
    source("middle", "pub fn get(comptime n: i32) -> i32 { return false; }\npub fn read() -> i32 { return 2; }")
    build(error="i32")
    source("middle", "pub fn read() -> i32 { return 3; }")
    source("observer", "fn fixed() {}")
    build("middle", "app", "observer")
    source("leaf", "pub struct Point { x: i32, }")
    source("middle", "import leaf;\npub struct Box { point: leaf.Point, }\npub fn read() -> i32 { return 3; }")
    source("observer", "import middle;\nfn read(b: middle.Box) -> i32 { return b.point.x; }")
    build("leaf", "middle", "app", "observer")
    build()
    source("leaf", "pub struct Point { x: bool, }")
    build(error="i32")
    source("leaf", "pub struct Point { x: i32, }")
    build()
    index.write_bytes(index.read_bytes()[:-1])
    assert "(up to date)" in build(*clients)
    build()
    build(*clients, rebuild=True)
    build()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        test_modules(Path(temp))
    print("module cache tests passed")
