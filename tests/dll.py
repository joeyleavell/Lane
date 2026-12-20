"""Run with python tests/dll.py after build.bat: build.dll outputs, std.lib and @export."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]

FILES = {'project.lane': 'import std.build;\npub const project = build.Project{\n    name = "dlltest",\n    outputs = [build.dll("game", "game"), build.exe("host", "host")],\n    cpu_targets = [build.avx2],\n    gpu_lane_count = 32,\n};\n', 'shared/shared.lane': 'pub struct State\n{\n    pos: f32x2,\n    ticks: u32,\n    name: []const u8,\n}\n', 'game/game.lane': 'import std.mem;\nimport shared;\n\n@export pub fn add(a: u32, b: u32) -> u32 { return a + b; }\n\n@export pub fn scale(v: f32x2, s: f32) -> f32x2 { return v * s; }\n\n// Works on host-owned state.\n@export pub fn step(s: *shared.State, by: f32x2)\n{\n    s.pos += by;\n    s.ticks += 1;\n}\n\n@export pub fn sum(xs: []const f32) -> f32\n{\n    var t: f32 = 0.0;\n    for (i in 0..len(xs)) { t += xs[i]; }\n    return t;\n}\n\n@export pub fn label() -> []const u8 { return "from the dll"; }\n\n// An arena made inside the library, used by the host.\n@export pub fn make(arena: *mem.Arena, n: u64) -> []u32\n{\n    let xs = mem.alloc(arena, u32, n);\n    for (i in 0..n) { xs[i] = trunc(u32, i * i); }\n    return xs;\n}\n\nfn not_exported() -> u32 { return 7; }\n\nimport std.cpu;\n\nvar calls: u32 = 100;   // a module variable with an initial value, per loaded copy\n\n@export pub fn bump() -> u32\n{\n    calls += 1;\n    return calls;\n}\n\nspmd fn double_all(xs: uniform []f32)\n{\n    foreach (i in 0..len(xs)) { xs[i] = xs[i] * 2.0; }\n}\n\n@export pub fn double_them(xs: []f32) { double_all(xs); }\n\nkernel square(xs: []f32) grid(1) group(64)\n{\n    let i = global_id.x;\n    xs[i] = xs[i] * xs[i];\n}\n\n@export pub fn square_them(pool: *cpu.Pool, xs: []f32) { cpu.dispatch(pool, square, trunc(u32, len(xs)), xs); }\n\n@export pub fn index(xs: []const u32, i: u64) -> u32 { return xs[i]; }\n\n@export pub fn version() -> u32 { return VERSION; }\n', 'host/main.lane': 'import std.io;\nimport std.mem;\nimport std.lib;\nimport std.str;\nimport shared;\nimport std.cpu;\n\ntype StepFn = fn (*shared.State, f32x2);\ntype SumFn = fn ([]const f32) -> f32;\ntype MakeFn = fn (*mem.Arena, u64) -> []u32;\n\npub fn main() -> i32\n{\n    let (l, ok) = lib.open("lane-out/game/game.dll");\n    if (!ok) { io.print("cannot load\\n"); return 1; }\n    var lb = l;\n    let (add, a_ok) = lib.symbol(fn (u32, u32) -> u32, &lb, "add");\n    let (scale, s_ok) = lib.symbol(fn (f32x2, f32) -> f32x2, &lb, "scale");\n    let (step, t_ok) = lib.symbol(StepFn, &lb, "step");\n    let (sum, u_ok) = lib.symbol(SumFn, &lb, "sum");\n    let (label, l_ok) = lib.symbol(fn () -> []const u8, &lb, "label");\n    let (make, m_ok) = lib.symbol(MakeFn, &lb, "make");\n    let (_, missing) = lib.symbol(fn () -> u32, &lb, "not_exported");\n    if (!a_ok || !s_ok || !t_ok || !u_ok || !l_ok || !m_ok || missing) { io.print("missing exports\\n"); return 2; }\n    io.print(f"add {add(40, 2)}\\n");\n    let v = scale(f32x2(1.5, -2.0), 2.0);\n    io.print(f"scale {v.x} {v.y}\\n");\n    var s = shared.State{ pos = f32x2(0.0, 0.0), ticks = 0, name = "host" };\n    for (i in 0..u32(3)) { step(&s, f32x2(1.0, 0.5)); }\n    io.print(f"step {s.pos.x} {s.pos.y} {s.ticks} {s.name}\\n");\n    let xs: [4]f32 = [1.0, 2.0, 3.0, 4.5];\n    io.print(f"sum {sum(xs[..])}\\n");\n    io.print(f"label {label()}\\n");\n    var arena = mem.arena_reserve(1 << 20);\n    let made = make(&arena, 5);\n    io.print(f"make {len(made)} {made[4]}\\n");\n    // Module variables, SPMD code and a kernel on the host\'s pool.\n    let (bump, b_ok) = lib.symbol(fn () -> u32, &lb, "bump");\n    let (dbl, d_ok) = lib.symbol(fn ([]f32), &lb, "double_them");\n    let (sq, q_ok) = lib.symbol(fn (*cpu.Pool, []f32), &lb, "square_them");\n    if (!b_ok || !d_ok || !q_ok) { return 3; }\n    io.print(f"bump {bump()} {bump()}\\n");\n    let xs2 = mem.alloc(&arena, f32, 256);\n    for (i in 0..u64(256)) { xs2[i] = f32(i); }\n    dbl(xs2);\n    var pool = cpu.create_pool(&arena, { threads = 0 });\n    sq(&pool, xs2);\n    io.print(f"spmd {xs2[3]} {xs2[255]}\\n");\n    lib.close(&lb);\n    // Two copies side by side: each has its own module variables.\n    let (c1, ok1) = lib.open("lane-out/game/copy1.dll");\n    let (c2, ok2) = lib.open("lane-out/game/copy2.dll");\n    if (!ok1 || !ok2) { io.print("no copies\\n"); return 4; }\n    var k1 = c1;\n    var k2 = c2;\n    let (b1, _) = lib.symbol(fn () -> u32, &k1, "bump");\n    let (b2, _) = lib.symbol(fn () -> u32, &k2, "bump");\n    let (v2, _) = lib.symbol(fn () -> u32, &k2, "version");\n    io.print(f"copies {b1()} {b1()} {b2()} version {v2()}\\n");\n    lib.close(&k1);\n    // A failure inside the library is reported like one in the program.\n    let (index, i_ok) = lib.symbol(fn ([]const u32, u64) -> u32, &k2, "index");\n    let small: [2]u32 = [5, 6];\n    io.print(f"index {index(small[..], 1)}\\n");\n    io.print(f"index {index(small[..], 7)}\\n");\n    lib.close(&k2);\n    return 0;\n}\n'}

EXPECTED = """add 42
scale 3 -4
step 3 1.5 3 host
sum 10.5
label from the dll
make 5 16
bump 101 102
spmd 36 260100
copies 101 102 101 version 2
index 6
index """  # (the f-string's text before the failing call)


def test_dll(p):
    compiler = p / "lane.exe"
    for name in ("lane.exe", "lane_cpu.obj"):
        shutil.copyfile(ROOT / "bin" / name, p / name)
    env = dict(os.environ, LANE_STD=str(ROOT / "std"))
    for name, text in FILES.items():
        (p / name).parent.mkdir(parents=True, exist_ok=True)
        (p / name).write_text(text.replace("VERSION", "1"))

    def build():
        r = subprocess.run([compiler, "build", p], text=True, capture_output=True, env=env, cwd=p)
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    out = build()
    dll = p / "lane-out/game/game.dll"
    assert dll.exists() and (p / "lane-out/game/game.pdb").exists(), out
    assert "game -> " in out and "game.dll" in out, out
    # Two copies of two versions: the program loads both side by side.
    shutil.copyfile(dll, p / "lane-out/game/copy1.dll")
    (p / "game/game.lane").write_text(FILES["game/game.lane"].replace("VERSION", "2"))
    build()
    shutil.copyfile(dll, p / "lane-out/game/copy2.dll")
    # Unchanged, both outputs are up to date.
    again = build()
    assert again.count("(up to date)") == 2 and "game.dll  (up to date)" in again, again
    r = subprocess.run([p / "lane-out/host/host.exe"], text=True, capture_output=True, cwd=p)
    assert r.stdout.replace("\r\n", "\n") == EXPECTED, r.stdout + r.stderr
    # A failure in the library is reported as in the program: its source line, exit code 101.
    assert r.returncode == 101 and "game.lane" in r.stderr and "out of range for length 2" in r.stderr, r.stderr
    # Only @export pub fn: anything else is refused.
    (p / "bad").mkdir()
    (p / "bad/bad.lane").write_text("@export fn hidden() -> u32 { return 1; }\n")
    c = subprocess.run([compiler, "check", p / "bad"], text=True, capture_output=True, env=env)
    assert c.returncode != 0 and "@export is for pub fn" in c.stderr, c.stdout + c.stderr
    # The interpreter loads the library but does not call into it.
    i = subprocess.run([compiler, "run", p / "host"], text=True, capture_output=True, env=env, cwd=p)
    assert i.returncode != 0 and "runs only in a native build" in i.stderr, i.stdout + i.stderr


with tempfile.TemporaryDirectory() as d:
    test_dll(Path(d))
print("dll: ok")
