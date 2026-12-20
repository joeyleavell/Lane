"""Verify mapped imports from another cwd and transitive build invalidation."""
import subprocess
import tempfile
from pathlib import Path

lane = Path(__file__).resolve().parents[1] / "bin/lane.exe"
with tempfile.TemporaryDirectory(prefix="Lane imports ") as d:
    root = Path(d)
    p = root / "client"
    (p / "app").mkdir(parents=True)
    (p / "project.lane").write_text('import std.build;\npub const project = build.Project{ name = "test", outputs = [build.exe("app","app")], cpu_targets = [build.avx2], gpu_lane_count = 32, };\n')
    (p / "app/main.lane").write_text("import dep.sub;\npub fn main() -> i32 { return sub.value(); }\n")
    for index in (1, 2):
        other = root / f"external {index}"
        (other / "lib/sub").mkdir(parents=True)
        (other / "project.lane").write_text("// dependency root\n")
        (other / "lib/sub/f.lane").write_text("import lib;\npub fn value() -> i32 { return lib.get(); }\n")
        (p / "project.imports").write_text(f"dep=../external {index}/lib\n")
        for value in (index, index + 4):
            (other / "lib/f.lane").write_text(f"pub fn get() -> i32 {{ return {value}; }}\n")
            subprocess.run([lane, "build", p], cwd=root, check=True)
            assert subprocess.run([p / "lane-out/app/app.exe"]).returncode == value
            assert (p / "lane-out/app/.compiler").stat().st_size == 32
    (p / "project.imports").write_text("dep=../absent\n")
    assert subprocess.run([lane, "build", p], cwd=root, capture_output=True).returncode != 0
print("project imports passed")
