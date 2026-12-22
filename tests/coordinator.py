"""Run with python tests/coordinator.py after build.bat: lane serve and lane request."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]


def test_coordinator(p):
    compiler = p / "lane.exe"
    for name in ("lane.exe", "lane_cpu.obj"):
        shutil.copyfile(ROOT / "bin" / name, p / name)
    env = dict(os.environ, LANE_STD=str(ROOT / "std"), LANE_SERVE_IDLE="30")
    (p / "project.lane").write_text("""import std.build;
pub const project = build.Project{
    name = "coord",
    outputs = [build.exe("app", "app")],
    cpu_targets = [build.avx2],
    gpu_lane_count = 32,
};
""")
    (p / "app").mkdir()
    main = p / "app/main.lane"
    main.write_text("pub fn main() -> i32 { return 3; }\n")

    def request(*args, check=True):
        r = subprocess.run([compiler, "request", "--json", p, *args], text=True, capture_output=True, env=env)
        if check:
            assert r.returncode == 0 or args[0] in ("build", "wait"), r.stdout + r.stderr
        return json.loads(r.stdout) if r.stdout.strip().startswith("{") else r

    try:
        # A first request starts the server; nothing is built yet.
        s = request("status")
        assert s["latest"] == 0 and s["state"] == "none" and s["working"] == 0, s
        # build: the result once done, the outputs copied to the working build's folder.
        r = request("build")
        assert r["state"] == "ok" and r["latest"] == 1 and r["working"] == 1, r
        working = Path(r["working_dir"])
        assert (working / "app" / "app.exe").exists()
        assert json.loads((p / "lane-out/builds/current.json").read_text())["id"] == 1
        assert subprocess.run([working / "app" / "app.exe"]).returncode == 3
        # The text form prints the build like lane build does, and its exit code.
        t = subprocess.run([compiler, "request", p, "build"], text=True, capture_output=True, env=env)
        assert t.returncode == 0 and "working build:" in t.stdout, t.stdout + t.stderr
        # The builds folder may be deleted while the server runs, and .lane files under
        # lane-out are not sources.
        shutil.rmtree(p / "lane-out/builds")
        (p / "lane-out/stray").mkdir()
        (p / "lane-out/stray/bad.lane").write_text("not lane\n")
        r = request("build")
        assert r["state"] == "ok" and r["working"] == 3, r
        # A failed build reports diagnostics as data and keeps the working build.
        main.write_text("pub fn main() -> i32 { return missing; }\n")
        r = request("build")
        assert r["state"] == "failed" and r["errors"] == 1 and r["working"] == 3, r
        d = r["diagnostics"][0]
        assert d["code"] == "L0020" and d["line"] == 1 and Path(d["file"]).name == "main.lane", d
        # Changes in a burst make one build.
        main.write_text("pub fn main() -> i32 { return 4; }\n")
        before = r["latest"]
        for _ in range(5):
            request("changed", str(main))
        r = request("wait")
        assert r["state"] == "ok" and r["latest"] == before + 1 and r["stale"] == 0, r
        # A change during a build makes it stale: dropped, and a newer build follows.
        started = threading.Event()

        def slow_change():
            while not request("status")["building"]:
                time.sleep(0.01)
            started.set()
            request("changed", str(main))

        request("build")  # (waits) a clean baseline
        watcher = threading.Thread(target=slow_change)
        watcher.start()
        request("changed", str(main))
        watcher.join(30)
        r = request("wait")
        assert started.is_set() and r["stale"] >= 1 and r["state"] == "ok", r
        assert r["working"] == r["latest"], r
        # Builds record which compiler made them; a request from another compiler replaces the server.
        assert (Path(r["working_dir"]) / ".compiler-path").read_text().lower() == str(compiler).lower(), r
        assert request("status")["compiler"].lower() == str(compiler).lower()
        other = p / "other-lane.exe"
        shutil.copyfile(compiler, other)
        o = subprocess.run([other, "request", "--json", p, "build"], text=True, capture_output=True, env=env)
        built = json.loads(o.stdout)
        assert built["state"] == "ok" and built["compiler"].lower() == str(other).lower(), o.stdout + o.stderr
        assert (Path(built["working_dir"]) / ".compiler-path").read_text().lower() == str(other).lower()
        r = request("build")   # and back: the first compiler's request replaces it again
        assert r["state"] == "ok" and r["compiler"].lower() == str(compiler).lower(), r
        # The working build's program runs from its own folder, so a build can replace lane-out's.
        app = subprocess.Popen([Path(r["working_dir"]) / "app" / "app.exe"])
        app.wait()
        assert app.returncode == 4

        # Deny writes to the ordinary exe as a running editor would. A working
        # snapshot still links, and releasing the lock must not hit a stale cache.
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.windll.kernel32
        kernel.CreateFileW.restype = wintypes.HANDLE
        normal = p / "lane-out/app/app.exe"
        locked = kernel.CreateFileW(str(normal), 0x80000000, 1, None, 3, 0, None)
        assert locked != wintypes.HANDLE(-1).value
        try:
            main.write_text("pub fn main() -> i32 { return 5; }\n")
            r = request("build")
            assert r["state"] == "ok", r
            assert subprocess.run([Path(r["working_dir"]) / "app/app.exe"]).returncode == 5
            assert subprocess.run([normal]).returncode == 4
        finally:
            kernel.CloseHandle(wintypes.HANDLE(locked))
        assert request("build")["state"] == "ok"
        assert subprocess.run([normal]).returncode == 5

        # Mixed cached and parallel targets, then a removal and rename. The old
        # DLL must remain usable from its own snapshot only.
        manifest = p / "project.lane"
        original = manifest.read_text()
        (p / "game").mkdir()
        (p / "game/game.lane").write_text("@export pub fn version() -> u32 { return 7; }\n")
        manifest.write_text(original.replace('build.exe("app", "app")',
            'build.exe("app", "app"), build.dll("old", "game"), build.exe("retired", "app")'))
        r = request("build")
        assert r["state"] == "ok", r
        old = Path(r["working_dir"])
        assert (old / "old/old.dll").exists() and (old / "retired/retired.exe").exists()
        manifest.write_text(original.replace('build.exe("app", "app")', 'build.dll("new", "game")'))
        for _ in range(2):  # fresh, then cached
            r = request("build")
            assert r["state"] == "ok", r
            new = Path(r["working_dir"])
            assert {x.name for x in new.iterdir()} == {"new", ".compiler", ".compiler-path"}
            assert len((new / ".compiler").read_bytes()) == 32
            assert (new / ".compiler").read_bytes() == (old / ".compiler").read_bytes()
            assert {x.name for x in (new / "new").iterdir()} == {"new.dll", "new.pdb"}
            assert (new / "new/new.pdb").read_bytes() == (p / "lane-out/new/new.pdb").read_bytes()

        (p / "shader").mkdir()
        manifest.write_text(original.replace('build.exe("app", "app")', 'build.spirv("gpu", "shader")'))
        for name in ("first", "second"):
            (p / "shader/k.lane").write_text(f"pub kernel {name}() grid(1) group(64) {{}}\n")
            r = request("build")
            assert r["state"] == "ok", r
            files = Path(r["working_dir"]) / "gpu"
            assert {x.name for x in files.iterdir()} == {name + ".spv", name + ".json"}
    finally:
        request("stop", check=False)


with tempfile.TemporaryDirectory() as d:
    test_coordinator(Path(d))
    time.sleep(0.5)  # the server's copy lets go of the folder
print("coordinator: ok")
